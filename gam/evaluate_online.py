#!/usr/bin/env python3
"""Evaluation without a feature cache, on 1/2/4/8 GPUs.

The first evaluator (which read cached vision features) sorted each dataset
by ``T``, dealt it into four logical shards (``ordering[s::4]``) and let two ranks share each
shard's logical batches of 16, so every query kept the padding / RoPE positions of the
four-rank evaluator.  The same eight (shard, half) units are dealt to the available ranks
here; a rank that owns several units runs them one after another.  Visual features come from
the frozen vision tower on the fly (``vtg.online_video``).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoProcessor, AutoTokenizer

from train import make_loader
from train_ddp import write_json
from train_online import rank_units
from paired_batches import PairedLogicalCollator
from vtg.config import load_config
from vtg.model import Qwen35MomentGrounder
from vtg import flash_backend
from vtg.loss import HungarianIntervalCriterion
from vtg.online_video import (
    OnlineVideoCollator, OnlineVideoDataset, OnlineVisionEncoder, slice_online_batch,
)
from vtg.evaluation import collect_predictions, save_frame_predictions, save_raw_predictions
from vtg.frame_eval import score_frame_file, DEFAULT_TIOU
from vtg.utils import seed_everything


REFERENCE_SHARDS = 4  # logical shards of the historical four-rank evaluator


def merge_loss_metrics(items):
    """Combine the per-unit loss dictionaries of ``collect_predictions`` into one."""
    items = [m for m in items if m and m.get("examples")]
    if not items:
        return None
    total = sum(m["examples"] for m in items)
    slots = sum(m["positive_slots"] for m in items)
    merged = {}
    for key in items[0]:
        if key in ("examples", "positive_slots", "negative_slots_supervised"):
            merged[key] = sum(m[key] for m in items)
        elif key == "mean_matched_frame_iou":
            merged[key] = sum(m[key] * m["positive_slots"] for m in items) / max(slots, 1)
        else:
            merged[key] = sum(m[key] * m["examples"] for m in items) / total
    return merged


class Adaptive:
    """Physical microbatches of one rank-half, with online visual features attached."""

    def __init__(self, base, k, max_batch, token_budget, encoder):
        self.base = base
        self.k = k
        self.max_batch = max_batch
        self.token_budget = token_budget
        self.encoder = encoder
        self.peak_sequence = 0
        self.wait_seconds = 0.0  # wall time this rank's GPU loop waited for the next decoded batch

    def _timed(self):
        source = iter(self.base)
        while True:
            started = time.monotonic()
            try:
                batch = next(source)
            except StopIteration:
                return
            self.wait_seconds += time.monotonic() - started
            yield batch

    def __iter__(self):
        for batch in self._timed():
            real_n = batch.pop("_rank_examples")
            batch.pop("_logical_samples")
            batch.pop("_logical_positives")
            if not real_n:
                continue
            seq = (int(batch["spatial_pad_tokens"]) if self.k is None
                   else int(batch["spatial_pad_steps"]) * self.k) + batch["input_ids"].shape[1]
            self.peak_sequence = max(self.peak_sequence, seq)
            capacity = max(1, min(self.max_batch, self.token_budget // seq))
            micro = 2 ** int(math.log2(capacity))
            total = len(batch["targets"])
            slots = batch["spatial_video_index"].tolist()
            features = {}
            for start in range(0, total, micro):
                end = min(start + micro, total)
                chunk = self.encoder.attach(slice_online_batch(batch, start, end), features)
                later = {batch["spatial_object_ids"][slot] for slot in slots[end:]}
                for oid in [oid for oid in features if oid not in later]:
                    del features[oid]
                yield chunk
                del chunk


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--output", required=True)
    p.add_argument("--data-manifest", required=True,
                   help="JSON: dataset -> {annotations, mapping, online_objects}")
    p.add_argument("--cuda-memory-fraction", type=float, default=.95)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--microbatch", type=int, default=16)
    p.add_argument("--token-budget", type=int, default=640000)
    p.add_argument("--smoke-limit", type=int)
    p.add_argument("--vision-chunk-frames", type=int, default=64)
    p.add_argument("--decode-threads", type=int, default=8)
    p.add_argument("--prefetch-gib", type=float, default=8.0)
    p.add_argument("--prefetch-batches", type=int, default=2)
    p.add_argument("--attention", default="sdpa", choices=["sdpa", "auto", "fa3", "fa2"])
    a = p.parse_args()
    if not a.checkpoint and not a.smoke_limit:
        raise ValueError("A completed epoch checkpoint is required for real evaluation")
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world not in (1, 2, 4, 8):
        raise ValueError("world size must be 1, 2, 4 or 8")
    units = rank_units(rank, world)
    if not 0 < a.cuda_memory_fraction <= 1:
        raise ValueError("Invalid CUDA memory fraction")
    torch.cuda.set_device(local)
    torch.cuda.set_per_process_memory_fraction(a.cuda_memory_fraction)
    torch.set_num_threads(1)
    # CPU barriers avoid spinning CUDA kernels while rank 0 scores merged output.
    dist.init_process_group("gloo", timeout=timedelta(minutes=40))
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING,
                        format=f"%(asctime)s rank={rank} %(message)s")
    c = load_config(a.config)
    seed_everything(c.training.seed)
    device = torch.device("cuda", local)
    model = Qwen35MomentGrounder(c.model).to(device).eval()
    step = 0
    if a.checkpoint:
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False, mmap=True)
        stored = dict(ck["config"]["model"])
        requested = dict(c.to_dict()["model"])
        stored.pop("pretrained_path")
        requested.pop("pretrained_path")
        if stored != requested:
            raise ValueError("Checkpoint model config does not match evaluation config")
        model.load_state_dict(ck["model"])
        step = ck["step"]
        del ck
        gc.collect()
    attention_report = flash_backend.install(a.attention, device, model, logging.getLogger())
    criterion = HungarianIntervalCriterion(c.loss).to(device)
    tok = AutoTokenizer.from_pretrained(c.model.pretrained_path, local_files_only=True)
    video_processor = AutoProcessor.from_pretrained(c.model.pretrained_path, local_files_only=True).video_processor
    encoder = OnlineVisionEncoder(model.backbone.model.visual, video_processor, device, a.vision_chunk_frames)
    post = c.model.spatial_pooler_position == "post_backbone"
    root = Path(a.output)
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(a.data_manifest).read_text())
    for ds in a.datasets:
        started = time.monotonic()
        dest = root / ds
        parts = dest / "parts"
        parts.mkdir(parents=True, exist_ok=True)
        spec = manifest[ds]
        side = json.loads(Path(spec["mapping"] + ".json").read_text())
        c.data.val_annotations = spec["annotations"]
        c.data.spatial_cache_mapping_val = spec["mapping"]
        c.data.val_limit = None
        # Evaluation is forward-only: no resolution cap, every video at its original plan.
        full = OnlineVideoDataset(c.data.val_annotations, c.data, c.model.pretrained_path, len(tok),
                                  c.model.num_slots, False, online_objects=spec["online_objects"],
                                  max_visual_tokens=None)
        if a.smoke_limit:
            full.records = full.records[:a.smoke_limit]
            full._rows = full._rows[:a.smoke_limit]
        all_ids = [str(r["sample_id"]) for r in full.records]
        full_n = len(all_ids)
        if not a.smoke_limit and full_n != side["num_records"]:
            raise RuntimeError(f"{ds}: annotation/mapping count mismatch")
        ordering = np.argsort(full.temporal_lengths(), kind="stable").tolist()
        collator = OnlineVideoCollator(tok.pad_token_id, c.model.num_slots, full.plans, video_processor,
                                       decode_threads=a.decode_threads, chunk_frames=a.vision_chunk_frames)
        predictions, losses, expected_count, peak_sequence = [], [], 0, 0
        loader_wait, vision_before = 0.0, dict(encoder.stats)
        for shard, part in units:
            indices = ordering[shard::REFERENCE_SHARDS]
            if not indices:
                continue
            dataset = copy.copy(full)
            dataset.records = [full.records[i] for i in indices]
            dataset._rows = full._rows[indices]
            dataset._tokenizer = tok
            loader = make_loader(dataset, PairedLogicalCollator(collator, part), a.microbatch, shuffle=False,
                                 drop_last=False, num_workers=0, prefetch_factor=1, seed=c.training.seed + 2,
                                 lengths=dataset.temporal_lengths(), group_by_length=True, batch_dispatch=True,
                                 pin_memory=False, max_inflight_bytes=int(a.prefetch_gib * 2**30), max_inflight_batches=a.prefetch_batches)
            for batch_indices in loader.batch_sampler:
                split = (len(batch_indices) + 1) // 2
                expected_count += len(batch_indices[part * split:(part + 1) * split])
            adaptive = Adaptive(loader, None if post else c.model.spatial_pooler_num_queries,
                                a.microbatch, a.token_budget, encoder)
            unit_predictions, unit_loss = collect_predictions(model, adaptive, criterion, device)
            predictions.extend(unit_predictions)
            losses.append((unit_loss, len(unit_predictions)))
            peak_sequence = max(peak_sequence, adaptive.peak_sequence)
            loader_wait += adaptive.wait_seconds
            del loader, dataset, adaptive
        if len(predictions) != expected_count:
            raise RuntimeError("Shard coverage mismatch")
        save_frame_predictions(parts / f"frame_rank{rank}.jsonl", predictions)
        save_raw_predictions(parts / f"seconds_rank{rank}.jsonl", predictions)
        write_json(parts / f"rank{rank}.json", {
            "rank": rank, "units": units, "n_queries": len(predictions),
            "loss": merge_loss_metrics([metrics for metrics, _ in losses]),
            "decode": collator.reader_stats(), "vision": dict(encoder.stats), "peak_sequence": peak_sequence,
            "loader_wait_seconds": loader_wait,
            "vision_this_dataset": {k: encoder.stats[k] - vision_before[k] for k in encoder.stats},
            "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "elapsed_seconds": time.monotonic() - started})
        del predictions, collator, full
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
        if rank == 0:
            for prefix, filename in [("frame", "frame_predictions.jsonl"), ("seconds", "raw_seconds_predictions.jsonl")]:
                records = {}
                for r in range(world):
                    for line in (parts / f"{prefix}_rank{r}.jsonl").open():
                        record = json.loads(line)
                        sid = str(record["sample_id"])
                        if sid in records:
                            raise RuntimeError(f"{ds}: duplicate prediction {sid}")
                        records[sid] = line
                if set(records) != set(all_ids) or len(records) != full_n:
                    raise RuntimeError(f"{ds}: merged coverage mismatch")
                with (dest / filename).open("w") as f:
                    for sid in all_ids:
                        f.write(records[sid])
            score_frame_file(dest / "frame_predictions.jsonl", dest / "frame_metrics.json", dataset=ds,
                             tiou_thresholds=DEFAULT_TIOU, presence_threshold=.2, nms_threshold=.5, max_candidates=10)
            write_json(dest / "eval_summary.json", {
                "dataset": ds, "n_queries": full_n, "checkpoint": a.checkpoint, "step": step,
                "K": c.model.spatial_pooler_num_queries, "world_size": world, "reference_logical_shards": REFERENCE_SHARDS,
                "preserve_four_rank_padding": True, "smoke": bool(a.smoke_limit), "presence_threshold": .2,
                "nms_threshold": .5, "max_candidates": 10, "visual_features": "online frozen vision tower (no cache)", "attention": attention_report,
                "token_budget": a.token_budget, "elapsed_seconds": time.monotonic() - started,
                "shards": [json.loads((parts / f"rank{r}.json").read_text()) for r in range(world)]})
            # Merged files retain all raw predictions; duplicate shard copies are unnecessary.
            for file in parts.glob("*.jsonl"):
                file.unlink()
            write_json(root / "status.json", {"completed_dataset": ds, "datasets": a.datasets, "updated_at": time.time()})
            logging.info("%s: evaluated and scored all %d queries", ds, full_n)
        dist.barrier()
    if rank == 0:
        write_json(root / "complete.json", {"datasets": a.datasets, "smoke": bool(a.smoke_limit), "checkpoint": a.checkpoint})
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
