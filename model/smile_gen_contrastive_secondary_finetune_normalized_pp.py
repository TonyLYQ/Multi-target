#!/usr/bin/env python3
"""Controlled SPRi-TF ablation with train-only, normalized global PP weights.

Run with no arguments, or with --overwrite to archive an old experiment.
All existing hyperparameters come from the original secondary YAML; only the
output directory and SPRi-TF weighting differ. MTD-TF and preference are unchanged.
Raw NLL and ranking metrics remain available for comparisons with the baseline.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import get_cosine_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import smile_gen_contrastive_secondary_finetune as base
from model.smile_gen_contrastive_secondary_finetune import (
    SmilesTokenizer, EarlyStopping, load_yaml, project_path,
    validate_training_config, init_distributed, cleanup_distributed, set_seed,
    print_main, load_local, prepare_data, build_joint_model, archive_existing_output,
    save_data_audit, barrier, build_optimizer, MixedBatchSampler, make_grad_scaler,
    precision_context, contrastive_weight, add_metrics, average_metrics,
    save_training_checkpoint, log_learning_rates, load_unique_protein_encodings,
    sequence_scores, preference_loss,
)

DEFAULT_OUTPUT_DIR = "outputs/smiles_gen_contrastive_secondary_finetune_spri_tf_weight_0.05_normalized_pp"
PP_WEIGHT_SETTINGS = {"exponent": 0.5, "clip_min": 0.5, "clip_max": 2.0,
                      "normalization": "training_record_mean_one",
                      "scope": "spri_tf_only", "unseen_eval_pp_weight": 1.0}


def pp_key(targets):
    return ",".join(sorted(targets))


def build_pp_weights(records, train_indices):
    """Count retained TRAIN records only; clipping precedes global normalization.

    u(T)=clip(sqrt(mean_pair_count / count(T)), .5, 2)
    w(T)=u(T) / mean_over_training_records(u)
    Each rank uses the same full training split, not its distributed shard.
    """
    counts = Counter(pp_key(records[int(i)].pp) for i in train_indices)
    if not counts:
        raise ValueError("Cannot normalize PP weights with an empty training split")
    total = sum(counts.values())
    mean_count = total / len(counts)
    raw = {key: float(np.clip((mean_count/count)**PP_WEIGHT_SETTINGS["exponent"],
                             PP_WEIGHT_SETTINGS["clip_min"], PP_WEIGHT_SETTINGS["clip_max"]))
           for key, count in sorted(counts.items())}
    normalizer = sum(counts[key]*value for key, value in raw.items()) / total
    weights = {key: value/normalizer for key, value in raw.items()}
    record_mean = sum(counts[key]*value for key, value in weights.items()) / total
    if not math.isclose(record_mean, 1.0, abs_tol=1e-12):
        raise ValueError("PP training-record mean weight must be one")
    payload = {"settings": copy.deepcopy(PP_WEIGHT_SETTINGS), "train_counts": dict(sorted(counts.items())),
               "weights": weights}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {**payload, "raw_weights": raw, "normalizer": normalizer,
            "train_records": total, "pair_count": len(counts),
            "train_record_mean_weight": record_mean, "sha256": digest}


def save_pp_weight_audit(output, info):
    directory = output / "splits"
    (directory/"pp_weights.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    with (directory/"pp_weights.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pp", "train_record_count", "clipped_raw_weight", "normalized_weight"])
        for key, count in info["train_counts"].items():
            writer.writerow([key, count, info["raw_weights"][key], info["weights"][key]])


class MixedCollator(base.MixedCollator):
    def __call__(self, rows):
        result = super().__call__(rows)
        result["pp_keys"] = [pp_key(row[2][0]) for row in rows if row[0] == "spri"]
        return result


def compute_losses(model, batch, protein_dir, device, tc, pp_weights, pair_totals=None):
    logits = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device), labels=None,
        unique_protein_encodings=load_unique_protein_encodings(batch["unique_target_ids"], protein_dir),
        sample_target_indices=batch["sample_target_indices"],
    ).logits
    scores = sequence_scores(logits, batch["labels"].to(device))
    c, m = batch["contrastive_count"], batch["mtd_count"]
    zero = scores.sum()*0
    values = {"mtd_tf_loss": -scores[3*c:].mean() if m else zero}
    if c:
        pp, pn, nn = scores[:3*c].split(c)
        keys = batch["pp_keys"]
        if len(keys) != c:
            raise ValueError("PP key count does not match the contrastive batch")
        weights = pp.new_tensor([pp_weights.get(key, 1.0) for key in keys])
        # Fixed TRAIN-derived weights, no batch/validation renormalization.
        values.update(
            spri_tf_loss=-pp.mean(), weighted_spri_tf_loss=-(pp*weights).mean(),
            pp_weight_mean=weights.mean(),
            unseen_pp_fraction=pp.new_tensor(sum(key not in pp_weights for key in keys)/c),
            contrastive_loss=preference_loss(pp, pn, nn, tc["contrastive_beta"],
                                            tc["contrastive_margin"], tc["enforce_pn_gt_nn"]),
            pp_score=pp.mean(), pn_score=pn.mean(), nn_score=nn.mean(),
            pp_pn_accuracy=(pp>pn).float().mean(), pp_nn_accuracy=(pp>nn).float().mean(),
            pn_nn_accuracy=(pn>nn).float().mean(),
            pp_pn_gap=(pp-pn).mean(), pp_nn_gap=(pp-nn).mean(),
        )
        if pair_totals is not None:
            for key, nll in zip(keys, (-pp).detach().double().cpu().tolist()):
                pair_totals[key][0] += nll
                pair_totals[key][1] += 1
    return values


def total_loss(values, tc, weight):
    return (values["mtd_tf_loss"] + tc["spri_tf_loss_weight"]*values["weighted_spri_tf_loss"]
            + weight*values["contrastive_loss"])


METRIC_NAMES = (*base.METRIC_NAMES, "weighted_spri_tf_loss", "pp_weight_mean", "unseen_pp_fraction")


@torch.no_grad()
def evaluate(model, dataset, splits, tc, protein_dir, device, rank, world, pp_weights):
    model = model.module if isinstance(model, DDP) else model
    model.eval()
    totals = defaultdict(lambda: [0.0, 0.0])
    pair_totals = defaultdict(lambda: [0.0, 0.0])
    for name, offset in (("spri", 0), ("mtd", len(dataset.contrastive))):
        indices = [int(i)+offset for i in splits[name]["valid"][rank::world]]
        loader = DataLoader(dataset, batch_size=tc["per_device_eval_batch_size"], sampler=indices,
                            collate_fn=MixedCollator(tc["pad_token_id"]), num_workers=tc["num_workers"])
        for batch in loader:
            with precision_context(tc["mixed_precision"], device):
                values = compute_losses(model, batch, protein_dir, device, tc, pp_weights, pair_totals)
            add_metrics(totals, values, batch["contrastive_count"], batch["mtd_count"])
    for key in METRIC_NAMES:
        totals[key]
    metrics = average_metrics(totals, device, world>1)
    # Known validation keys provide the reduction layout only. Their frequencies
    # never enter the training weight calculation; unseen pairs use neutral weight.
    pair_keys = sorted({pp_key(dataset.contrastive[int(i)].pp) for i in splits["spri"]["valid"]})
    tensor = torch.tensor([pair_totals[key] for key in pair_keys], dtype=torch.float64, device=device)
    if world>1:
        dist.all_reduce(tensor)
    if not len(pair_keys) or (tensor[:, 1]<=0).any():
        raise ValueError("Missing validation PP observations")
    metrics["spri_tf_loss_macro_pp"] = float((tensor[:, 0]/tensor[:, 1]).mean())
    metrics["pp_pair_count"] = len(pair_keys)
    # Fixed full contrast weight for early stopping, as in the original script.
    metrics["loss"] = (metrics["mtd_tf_loss"] + tc["spri_tf_loss_weight"]*metrics["weighted_spri_tf_loss"]
                       + tc["contrastive_loss_weight"]*metrics["contrastive_loss"])
    metrics["loss_unweighted"] = (metrics["mtd_tf_loss"] + tc["spri_tf_loss_weight"]*metrics["spri_tf_loss"]
                                  + tc["contrastive_loss_weight"]*metrics["contrastive_loss"])
    return metrics

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/smiles_gen_contrastive_secondary_finetune_config.yaml"))
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument("--resume", type=Path, help="Resume a full SECONDARY latest.pt or best.pt")
    run_mode.add_argument("--overwrite", action="store_true",
                          help="Start fresh from first-stage weights; archive the entire old output directory to a timestamped sibling")
    parser.add_argument("--check-data", action="store_true", help="Read-only data/config/protein checks; do not load model weights")
    args = parser.parse_args(argv)
    if args.check_data and args.overwrite:
        parser.error("--check-data is read-only and cannot be combined with --overwrite")
    config = load_yaml(project_path(args.config))
    config["training"]["output_dir"] = DEFAULT_OUTPUT_DIR
    tc, dc = config["training"], config["data"]
    validate_training_config(tc)
    distributed, rank, local_rank, world = init_distributed()
    writer = None
    try:
        set_seed(config["seed"] + rank)
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        section = config["pretrained"]
        source = project_path(section["output_dir"])
        output = project_path(tc["output_dir"])
        if output.resolve() == source.resolve():
            raise ValueError("Secondary output_dir must differ from first-stage model directory")
        protected_paths = [source, project_path(args.config)] + [
            project_path(dc[key]) for key in (
                "contrastive_csv_path", "mtd_csv_path", "mtd_split_index_path",
                "mtd_protein_manifest_path", "protein_dir", "vocab_path",
            ) if dc.get(key)
        ]
        if args.overwrite:
            for protected in protected_paths:
                if protected.resolve().is_relative_to(output.resolve()):
                    raise ValueError(f"Cannot overwrite output containing a training input: {protected}")
        first = load_yaml(source / section["resolved_config"])
        model_config = copy.deepcopy(first["resolved_pretrained"]["model"])
        # Legacy first-stage config has no count: it used cross-attention in ALL layers.
        count = first.get("model", {}).get("num_cross_attention_layers", model_config.get("num_cross_attention_layers", model_config["n_layer"]))
        if count == 0:
            raise ValueError("Sequence condition ranking requires protein cross-attention")
        tokenizer = SmilesTokenizer(project_path(dc["vocab_path"]))
        vocab_source = Path(first["resolved_pretrained"]["vocab_path"])
        # Cluster paths are not portable; the first-stage pretraining config is a local fallback.
        if not vocab_source.is_file():
            preconfig = load_yaml(project_path(first["pretrained"]["output_dir"]) / first["pretrained"].get("resolved_config", "resolved_config.yaml"))
            vocab_source = project_path(preconfig["data"]["vocab_path"])
        if tokenizer.token_to_id != SmilesTokenizer(vocab_source).token_to_id:
            raise ValueError("Vocabulary token IDs must match the first-stage model exactly")
        if not 2 <= dc["max_length"] <= model_config["max_position_embeddings"]:
            raise ValueError("max_length exceeds checkpoint positional capacity or is too small")
        tc["pad_token_id"] = tokenizer.pad_token_id
        dataset, splits, metadata, audit_bundle = prepare_data(config, first, tokenizer, rank)
        pp_info = build_pp_weights(dataset.contrastive, splits["spri"]["train"])
        pp_weights = pp_info["weights"]
        metadata["normalized_pp_weight_sha256"] = pp_info["sha256"]
        audit_bundle[0]["metadata"] = metadata
        print_main(f"PP weighting: {pp_info['pair_count']} training pairs; "
                   f"train-record mean={pp_info['train_record_mean_weight']:.8f}; "
                   f"range=[{min(pp_weights.values()):.6f}, {max(pp_weights.values()):.6f}]", rank)
        if args.check_data:
            return 0
        if tc["mixed_precision"] == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
            tc["mixed_precision"] = "fp16"
            print_main("bf16 unsupported; using fp16 with gradient scaling.", rank)
        checkpoint_path = project_path(args.resume) if args.resume else source / section["checkpoint"]
        checkpoint = load_local(checkpoint_path)
        if args.resume and ("rng_states" not in checkpoint or checkpoint.get("world_size") != world):
            raise ValueError("Resume requires a secondary full checkpoint and the same world size")
        if args.resume and checkpoint["config"]["resolved_secondary_data"] != metadata:
            raise ValueError("Resume data differs from checkpoint")
        if args.resume and checkpoint["config"]["training"] != tc:
            raise ValueError("Resume training settings differ from checkpoint")
        if not args.resume and not args.overwrite and (output / "checkpoints/latest.pt").exists():
            raise ValueError("Output already has checkpoints; use --resume, --overwrite, or a fresh output_dir")
        model = build_joint_model(tokenizer, {"model": model_config}, first["target_encoder"], count)
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
        model.smiles_model.gpt2.config.use_cache = False
        model.to(device)
        # Archive only after data and model loading have succeeded. All ranks wait
        # before reading/writing any files belonging to the new secondary run.
        if rank == 0:
            if args.overwrite:
                backup = archive_existing_output(output, protected_paths)
                if backup is not None:
                    print_main(f"Archived previous output to {backup}; starting a fresh secondary run.", rank)
            save_data_audit(output, *audit_bundle)
            save_pp_weight_audit(output, pp_info)
        del audit_bundle
        barrier(distributed)
        optimizer = build_optimizer(model, tc)
        sampler = MixedBatchSampler(splits["spri"]["train"].tolist(), splits["mtd"]["train"].tolist(),
                                    len(dataset.contrastive), tc["contrastive_batch_size"], tc["mtd_batch_size"],
                                    config["seed"], rank, world)
        updates_per_epoch = math.ceil(sampler.full_length / tc["gradient_accumulation_steps"])
        total_steps = updates_per_epoch * tc["max_epochs"]
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps*tc["warmup_ratio"]), total_steps)
        scaler = make_grad_scaler(tc["mixed_precision"])
        stopper = EarlyStopping(**config["early_stopping"], mode="min")
        start_epoch = start_batch = global_step = 0
        if args.resume:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            stopper.load_state_dict(checkpoint["early_stopping_state_dict"])
            if scaler and checkpoint["scaler_state_dict"]:
                scaler.load_state_dict(checkpoint["scaler_state_dict"])
            start_epoch, start_batch, global_step = checkpoint["epoch"], checkpoint["next_batch"], checkpoint["global_step"]
        resolved = copy.deepcopy(config)
        resolved["target_encoder"] = copy.deepcopy(first["target_encoder"])
        resolved["pp_weighting"] = copy.deepcopy(pp_info)
        resolved["model"] = {"num_cross_attention_layers": count}
        resolved["resolved_pretrained"] = copy.deepcopy(first["resolved_pretrained"])
        resolved["resolved_pretrained"]["model"] = {**model_config, "num_cross_attention_layers": count}
        resolved["resolved_pretrained"]["vocab_path"] = str(tokenizer.vocab_path)
        resolved["resolved_secondary_data"] = metadata
        resolved["resolved_first_stage"] = {"config_path": str(source / section["resolved_config"]), "checkpoint_path": str(source / section["checkpoint"])}
        if distributed:
            model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)
        if args.resume:
            rng = checkpoint["rng_states"][rank]
            random.setstate(rng["python"]); np.random.set_state(rng["numpy"]); torch.set_rng_state(rng["torch"])
            if rng["cuda"] is not None:
                torch.cuda.set_rng_state_all(rng["cuda"])
        del checkpoint
        if rank == 0:
            (output / "checkpoints").mkdir(parents=True, exist_ok=True)
            with (output / "resolved_config.yaml").open("w", encoding="utf-8") as f:
                yaml.safe_dump(resolved, f, sort_keys=False)
            writer = SummaryWriter(str(output / "tensorboard"), purge_step=global_step if args.resume else None)
        protein_dir = project_path(dc["protein_dir"])
        loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=MixedCollator(tokenizer.pad_token_id),
                            num_workers=tc["num_workers"], pin_memory=device.type == "cuda",
                            generator=torch.Generator().manual_seed(config["seed"]+rank))
        checkpoint_dir = output / "checkpoints"
        for epoch in range(start_epoch, tc["max_epochs"]):
            if stopper.should_stop:
                break
            sampler.epoch, sampler.start_batch = epoch, start_batch if epoch == start_epoch else 0
            if sampler.start_batch >= sampler.full_length:
                raise ValueError("Invalid resume batch offset")
            model.train(); optimizer.zero_grad(set_to_none=True)
            epoch_totals = defaultdict(lambda: [0.0, 0.0])
            running = defaultdict(lambda: [0.0, 0.0])
            accumulation = tc["gradient_accumulation_steps"]
            for batch_index, batch in enumerate(loader, sampler.start_batch):
                group_start = (batch_index // accumulation) * accumulation
                group_size = min(accumulation, sampler.full_length-group_start)
                weight = contrastive_weight(tc, global_step, total_steps)
                with precision_context(tc["mixed_precision"], device):
                    values = compute_losses(model, batch, protein_dir, device, tc, pp_weights)
                    loss = total_loss(values, tc, weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at epoch={epoch}, batch={batch_index}")
                (scaler.scale(loss/group_size) if scaler else loss/group_size).backward()
                for totals in (epoch_totals, running):
                    add_metrics(totals, values, batch["contrastive_count"], batch["mtd_count"])
                    totals["loss"][0] += float(loss.detach()); totals["loss"][1] += 1
                    raw_loss = (values["mtd_tf_loss"] + tc["spri_tf_loss_weight"] * values["spri_tf_loss"]
                                + weight * values["contrastive_loss"])
                    totals["loss_unweighted"][0] += float(raw_loss.detach())
                    totals["loss_unweighted"][1] += 1
                update = (batch_index+1) % accumulation == 0 or batch_index+1 == sampler.full_length
                if not update:
                    continue
                if scaler:
                    scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["max_grad_norm"])
                old_scale = scaler.get_scale() if scaler else None
                if scaler:
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
                stepped = scaler is None or scaler.get_scale() >= old_scale
                if stepped:
                    scheduler.step(); global_step += 1
                optimizer.zero_grad(set_to_none=True)
                if tc["logging_steps"] and global_step % tc["logging_steps"] == 0:
                    metrics = average_metrics(running, device, distributed)
                    if writer:
                        for key, value in metrics.items(): writer.add_scalar("train/"+key, value, global_step)
                        writer.add_scalar("train/gradient_norm", float(norm), global_step)
                        writer.add_scalar("train/contrastive_loss_weight", weight, global_step)
                        writer.add_scalar("train/perplexity", math.exp(min(metrics["mtd_tf_loss"],20)), global_step)
                        log_learning_rates(writer, optimizer, global_step)
                    print_main(f"epoch={epoch+1} step={global_step} loss={metrics['loss']:.6f} PP>PN={metrics['pp_pn_accuracy']:.3f} PP>NN={metrics['pp_nn_accuracy']:.3f}", rank)
                    running.clear()
                if tc["checkpoint_steps"] and global_step % tc["checkpoint_steps"] == 0 and batch_index+1 < sampler.full_length:
                    save_training_checkpoint(checkpoint_dir/"latest.pt", model, optimizer, scheduler, scaler, stopper,
                                             epoch, batch_index+1, global_step, resolved, float(loss.detach()), None, rank, world)
            start_batch = 0
            train_metrics = average_metrics(epoch_totals, device, distributed)
            valid = evaluate(model, dataset, splits, tc, protein_dir, device, rank, world, pp_weights)
            improved = stopper.is_improvement(valid["loss"])
            stopper.step(valid["loss"], epoch)
            print_main(f"epoch={epoch+1} train_loss={train_metrics['loss']:.6f} valid_loss={valid['loss']:.6f}", rank)
            if writer:
                writer.add_scalar("train/epoch_loss", train_metrics["loss"], epoch)
                for key,value in valid.items(): writer.add_scalar("valid/"+key, value, epoch)
                writer.add_scalar("valid/perplexity", math.exp(min(valid["mtd_tf_loss"],20)), epoch)
                writer.flush()
            for name in (["latest", "best"] if improved else ["latest"]):
                save_training_checkpoint(checkpoint_dir/(name+".pt"), model, optimizer, scheduler, scaler, stopper,
                                         epoch+1, 0, global_step, resolved, train_metrics["loss"], valid["loss"], rank, world)
            if stopper.should_stop:
                print_main("Early stopping triggered.", rank)
                break
        return 0
    finally:
        if writer: writer.close()
        cleanup_distributed()


if __name__ == "__main__":
    raise SystemExit(main())
