#!/usr/bin/env python3
"""Training without a feature cache, on 1/2/4/8 GPUs of H100/A100 class.

Adapted from ``train_ddp.py`` (kept untouched next to this file).  What is the same:

* the update plan: global batch 64 = four logical batches of 16, the same grouped sampler,
  seed, order, LR schedule, loss normalisation, logical-batch padding and RoPE positions;
* the model, heads, loss, optimizer, checkpoint contents.

What changed, and why:

1. Visual features are computed online.  The collator decodes + resizes the frames named by
   the original sampling plan; the frozen vision tower already inside the model encodes them
   on the training GPU under ``no_grad`` (``vtg.online_video``).  Nothing is read from or
   written to a feature cache.
2. Any world size in {1, 2, 4, 8}.  The original pinned 8 ranks: logical batch ``p`` was
   split in two halves owned by ranks ``2p`` and ``2p + 1``.  Here those eight (pair, half)
   units are dealt to the available ranks in the same order, and a rank that owns several
   units accumulates their gradients before the one synchronised backward.  With 8 ranks the
   assignment is identical to the original; with fewer the summed gradient is the same
   mathematical objective (same per-logical-batch denominators, same ``world / active``
   scale under DDP's mean), executed sequentially.
3. Token budget for 80 GiB cards.  The original ran up to 640,000 tokens per physical
   microbatch on 143 GiB cards (peak 101.5 GiB allocated).  ``--token-budget`` bounds
   ``B * (visual + text)`` per forward/backward; videos whose own ``T * S`` exceeds the budget
   get a lower per-frame resolution (``T`` unchanged), see ``vtg.online_video``.
4. Preemption: ``--auto-resume`` continues from this run's ``checkpoint_last.pt``.
5. Non-finite guard: a non-finite loss is logged with its samples and still goes through
   the synchronised backward; if the all-reduced gradient norm is non-finite the optimizer
   step is skipped on every rank (the original raised and ended the run).
6. A video that cannot be decoded after retries is logged to ``decode_failures.jsonl`` and its
   queries are left out of that update instead of ending the run.  The manifest is validated
   at build time (``scripts/prepare_data.py``), so this is a guard for filesystem trouble.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import signal
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoProcessor, AutoTokenizer

from train import EpochBatchSampler, make_optimizer, make_scheduler
from train_ddp import TrainingObjective, local_rng, restore_rng, write_json
from pooler_diagnostics import record_initial_state, record_gradients
from vtg.config import load_config
from vtg.loss import HungarianIntervalCriterion
from vtg.model import Qwen35MomentGrounder
from vtg import flash_backend
from vtg.online_video import (
    OnlineVideoCollator, OnlineVideoDataset, OnlineVisionEncoder, manifest_digest,
    slice_online_batch,
)
from vtg.prefetch import BoundedBytePrefetcher
from vtg.utils import seed_everything, atomic_torch_save, _tensors_to_cpu
from vtg.membudget import CgroupMemory
from resume_contract import training_contract, state_digest
from epoch_tail_sync import wait_for_last_microbatch
from run_ownership import Ownership

UNITS = 8            # four logical batches x two halves: the original eight-rank layout
REFERENCE_WORLD = 4  # logical batches per update


def rank_units(rank: int, world: int) -> list[tuple[int, int]]:
    """(logical batch, half) units owned by ``rank``; world 8 -> [(rank // 2, rank % 2)]."""
    per_rank = UNITS // world
    return [divmod(unit, 2) for unit in range(rank * per_rank, (rank + 1) * per_rank)]


def half(logical: list, part: int) -> list:
    """The half of a logical batch that ``PairedLogicalCollator(part)`` selects."""
    if not logical:
        return []
    split = math.ceil(len(logical) / 2)
    return logical[part * split:(part + 1) * split]


class RankTasks:
    """One task per update: this rank's units with their full logical batches."""

    def __init__(self, global_batches, units, logical_size):
        self.global_batches = global_batches
        self.units = units
        self.logical_size = logical_size

    def __iter__(self):
        size = self.logical_size
        for indices in self.global_batches:
            yield ([(pair, part, indices[pair * size:(pair + 1) * size]) for pair, part in self.units],
                   indices[0])

    def __len__(self):
        return len(self.global_batches)


class TaskBuilder:
    """Tokenise, decode and collate one update's units for this rank (prefetch thread)."""

    def __init__(self, dataset, collator, failure_log: Path, rank: int, max_failures: int):
        self.dataset = dataset
        self.collator = collator
        self.failure_log = failure_log
        self.rank = rank
        self.max_failures = max_failures
        self.failures = 0
        self.dropped_examples = 0

    def cost(self, task) -> int:
        units, dummy = task
        indices = [index for _, part, logical in units for index in half(logical, part)]
        return self.dataset.batch_cost_bytes(indices or [dummy])

    def _collate(self, examples, selected, frames, real_n):
        """Mirror of ``paired_batches.PairedLogicalCollator``: text is padded to the width of
        the whole logical batch and the video padding / denominators come from all of it."""
        width = max(x["input_ids"].numel() for x in examples)
        padded = []
        for item in selected:
            item = dict(item)
            missing = width - item["input_ids"].numel()
            for key, value in (("input_ids", self.collator.pad_token_id),
                               ("attention_mask", 0), ("moment_mask", False)):
                item[key] = F.pad(item[key], (missing, 0), value=value)
            padded.append(item)
        batch = self.collator(padded, frames_by_object=frames)
        batch["spatial_pad_steps"] = max(x["cache_locator"]["T"] for x in examples)
        batch["spatial_pad_tokens"] = max(
            x["cache_locator"]["T"] * x["cache_locator"]["S"] for x in examples)
        batch["_logical_samples"] = len(examples)
        batch["_logical_positives"] = sum(x["targets"].numel() > 0 for x in examples)
        batch["_rank_examples"] = real_n
        return batch

    def _report(self, oid, error, examples):
        self.failures += 1
        self.dropped_examples += len(examples)
        row = {"time": time.time(), "rank": self.rank, "object_id": oid,
               "path": self.collator.plans[oid].path, "error": repr(error),
               "dropped_sample_ids": [str(e["sample_id"]) for e in examples]}
        with self.failure_log.open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        logging.warning("rank %d: cannot decode %s (%r); %d queries left out of this update",
                        self.rank, row["path"], error, len(examples))
        if self.failures > self.max_failures:
            raise RuntimeError(
                f"{self.failures} videos failed to decode on rank {self.rank}; this is a "
                f"storage/manifest problem, not isolated bad files. See {self.failure_log}")

    def build(self, task):
        units, dummy = task
        logical_examples, planned = {}, []
        for pair, part, logical in units:
            if not logical:
                continue
            if pair not in logical_examples:
                logical_examples[pair] = [self.dataset[index] for index in logical]
            examples = logical_examples[pair]
            selected = half(examples, part)
            if selected:
                planned.append((examples, selected))
        object_ids = list(dict.fromkeys(
            e["cache_locator"]["object_id"] for _, selected in planned for e in selected))
        frames = self.collator.decode_many(object_ids)
        failed = {oid for oid, value in frames.items() if isinstance(value, BaseException)}
        for oid in failed:
            self._report(oid, frames[oid], [e for _, selected in planned for e in selected
                                             if e["cache_locator"]["object_id"] == oid])
        built = []
        for examples, selected in planned:
            usable = [e for e in selected if e["cache_locator"]["object_id"] not in failed]
            if usable:
                built.append(self._collate(examples, usable, frames, len(usable)))
        if not built:
            # Inactive rank for this update: one zero-weight example keeps it in the
            # synchronised backward, exactly like the original dummy.
            example = self.dataset[dummy]
            oid = example["cache_locator"]["object_id"]
            value = self.collator.decode_many([oid])[oid]
            if isinstance(value, BaseException):
                raise RuntimeError(f"cannot decode the zero-weight dummy {oid}") from value
            built.append(self._collate([example], [example], {oid: value}, 0))
        return built


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--online-objects", required=True, help="train.objects.jsonl from scripts/prepare_data.py")
    p.add_argument("--microbatch", type=int, default=16)
    p.add_argument("--cuda-memory-fraction", type=float, default=.95)
    p.add_argument("--host-guard-gib", type=float, default=512)
    p.add_argument("--token-budget", type=int, required=True, help="maximum B*(T*S+text) per physical microbatch")
    p.add_argument("--max-sequence", type=int, help="default: --token-budget")
    p.add_argument("--no-token-cap", action="store_true",
                   help="do not lower the resolution of videos longer than the budget (they will OOM on 80 GiB)")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--resume")
    p.add_argument("--auto-resume", action="store_true", help="resume from <output>/checkpoint_last.pt if present")
    p.add_argument("--stress", action="store_true")
    p.add_argument("--stress-activation", action="store_true")
    p.add_argument("--schedule-epochs", type=int)
    p.add_argument("--output")
    p.add_argument("--group-by-object", action="store_true")
    p.add_argument("--vision-chunk-frames", type=int, default=64)
    p.add_argument("--decode-threads", type=int, default=8)
    p.add_argument("--prefetch-gib", type=float, default=16.0)
    p.add_argument("--prefetch-batches", type=int, default=3)
    p.add_argument("--max-decode-failures", type=int, default=200)
    p.add_argument("--log-every", type=int)
    p.add_argument("--owner-id", help="set by scripts/train.py: enables heartbeat and hand-over (run_ownership.py)")
    p.add_argument("--attention", choices=["sdpa", "auto", "fa3", "fa2"],
                   help="default: cached FA3 on Hopper, SDPA otherwise; auto: FA3 on H100, FA2 on A100")
    a = p.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world not in (1, 2, 4, 8):
        raise ValueError("world size must be 1, 2, 4 or 8 (eight units are dealt to the ranks)")
    units = rank_units(rank, world)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if not 0 < a.cuda_memory_fraction <= 1 or a.host_guard_gib <= 0:
        raise ValueError("Invalid resource limit")
    torch.cuda.set_per_process_memory_fraction(a.cuda_memory_fraction, device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    # A partial update can leave some ranks with many long microbatches and others with one
    # dummy. Keep that compute wait off the NCCL stream.
    tail_control_group = dist.new_group(backend="gloo", timeout=timedelta(hours=2))
    c = load_config(a.config)
    if a.token_budget < 1 or a.microbatch < 1:
        raise ValueError("Physical microbatch and token budget must be positive")
    if c.training.max_batch_tokens is not None:
        a.token_budget = min(a.token_budget, c.training.max_batch_tokens)
    a.max_sequence = a.max_sequence or a.token_budget
    epochs = int(c.training.epochs)
    if epochs < 1 or epochs != c.training.epochs:
        raise ValueError("Whole epochs only")
    if c.training.gradient_accumulation_steps != 1 or c.data.num_workers != 0:
        raise ValueError("Use logical batch_size with automatic physical splitting, and num_workers=0")
    if c.training.initialize_from is not None:
        raise ValueError("Use --resume; weights-only initialization is not enabled")
    if not c.model.freeze_vision:
        raise ValueError("The online path encodes with a frozen vision tower (model.freeze_vision)")
    logical = int(c.training.batch_size)
    global_batch = logical * REFERENCE_WORLD
    if logical != 16:
        raise ValueError("Preserve four logical batches of 16")
    if c.loss.assignment_strategy != "fixed_anchor_one_to_many" or not c.loss.anchor_force_match:
        raise ValueError("Loss reweighting requires the forced fixed-anchor matching recipe")
    seed_everything(c.training.seed)
    out = Path(a.output or c.training.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING,
                        format=f"%(asctime)s rank={rank} %(message)s",
                        handlers=[logging.FileHandler(out / f"rank{rank}.log"), logging.StreamHandler()])
    if a.auto_resume and not a.resume and (out / "checkpoint_last.pt").exists():
        a.resume = str((out / "checkpoint_last.pt").resolve())
        logging.info("auto-resume from %s", a.resume)

    post = c.model.spatial_pooler_position == "post_backbone"
    text_tokens = c.data.max_query_tokens + c.model.num_slots
    max_visual_tokens = None
    if not a.no_token_cap:
        if not post:
            raise ValueError("The token cap is defined for post_backbone pooling")
        max_visual_tokens = a.token_budget - text_tokens
    tok = AutoTokenizer.from_pretrained(c.model.pretrained_path, local_files_only=True)
    video_processor = AutoProcessor.from_pretrained(c.model.pretrained_path, local_files_only=True).video_processor
    dataset = OnlineVideoDataset(c.data.train_annotations, c.data, c.model.pretrained_path, len(tok),
                                 c.model.num_slots, True, online_objects=a.online_objects,
                                 max_visual_tokens=max_visual_tokens)
    dataset._tokenizer = tok
    lengths = dataset.temporal_lengths()
    visual_costs = ([int(dataset._map_T[row]) * int(dataset._map_S[row]) for row in dataset._rows] if post
                    else [t * c.model.spatial_pooler_num_queries for t in lengths])
    sampling_lengths = lengths
    if a.group_by_object:
        keys = [(lengths[i], bytes(dataset._map_object_id[int(row)])) for i, row in enumerate(dataset._rows)]
        codes = {key: i for i, key in enumerate(sorted(set(keys)))}
        sampling_lengths = [codes[key] for key in keys]
        del keys, codes
    sampler = EpochBatchSampler(len(dataset), global_batch, True, False, c.training.seed,
                                lengths=sampling_lengths, group_by_length=True)
    batches, epoch_ends = [], []
    for epoch_index in range(epochs):
        sampler.set_epoch(epoch_index)
        epoch_batches = list(sampler)
        if c.training.incomplete_batch_last:
            epoch_batches.sort(key=lambda batch: len(batch) < global_batch)
        assert sorted(i for batch in epoch_batches for _, i in batch) == list(range(len(dataset)))
        batches.extend(epoch_batches)
        epoch_ends.append(len(batches))
    if a.stress:
        batches = sorted(batches, key=lambda b: max(visual_costs[i] for _, i in b), reverse=True)
    if a.stress_activation:
        def activation_cost(batch):
            seq = max(visual_costs[i] for _, i in batch) + text_tokens
            capacity = max(1, min(logical, a.microbatch, a.token_budget // seq))
            return (2 ** int(math.log2(capacity))) * seq
        batches = sorted(batches, key=activation_cost, reverse=True)
    planned = len(batches)
    stop = min(planned, a.max_steps or planned)

    model = Qwen35MomentGrounder(c.model)
    if c.training.spatial_query_init_seed is not None:
        from screening_initialization import initialize_queries, initialization_fingerprint
        bank_hash = initialize_queries(model, c.training.spatial_query_init_seed)
        if rank == 0:
            write_json(out / "initialization.json", initialization_fingerprint(model, bank_hash))
    if rank == 0:
        record_initial_state(model, out)
    model = model.to(device).train()
    attention = a.attention or flash_backend.default_training_attention([device])
    attention_report = flash_backend.install(attention, device, model, logging.getLogger())
    encoder = OnlineVisionEncoder(model.backbone.model.visual, video_processor, device, a.vision_chunk_frames)

    schedule_epochs = a.schedule_epochs or epochs
    if schedule_epochs < epochs:
        raise ValueError("LR horizon must cover requested epochs")
    schedule_steps = (planned // epochs) * schedule_epochs
    order_sha = hashlib.sha256("\n".join(str(dataset.records[i]["sample_id"]) for b in batches for _, i in b).encode()).hexdigest()
    # The update plan does not depend on the number of ranks, so neither does the contract:
    # a run may resume on a different GPU count (e.g. after a preemption on another cluster).
    contract = training_contract(c.to_dict(), c.data.train_annotations, order_sha, "any", schedule_steps)
    execution = {"token_budget": a.token_budget, "max_visual_tokens": max_visual_tokens,
                 "online_objects_sha256": manifest_digest(a.online_objects) if rank == 0 else None}
    if rank == 0:
        write_json(out / "training_contract.json", contract)
        write_json(out / "resolved_config.json", c.to_dict())
        write_json(out / "execution.json", vars(a) | execution | {
            "world_size": world, "units_of_rank0": units, "global_batch_size": global_batch,
            "reference_world_size": REFERENCE_WORLD, "preserve_logical_padding": True, "seed": c.training.seed,
            "visual_features": "online frozen vision tower (no cache)", "online": dataset.online_summary,
            "attention": attention_report,
            "broadcast_mask": os.environ.get("VTG_BROADCAST_MASK", "0"), "efficient_sdpa": os.environ.get("VTG_EFFICIENT_SDPA", "0"),
            "gpu": torch.cuda.get_device_name(device),
            "gpu_total_gib": torch.cuda.get_device_properties(device).total_memory / 2**30})
        logging.info("online data: %s", dataset.online_summary)
    opt = make_optimizer(model, c)
    scheduler = make_scheduler(opt, schedule_steps, c.training)
    first = 0
    elapsed_before = 0.
    previous_peaks = [0.] * world
    skipped_updates = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False, mmap=True)
        if Path(a.resume).resolve().parent != out.resolve():
            raise ValueError("Recovery checkpoint must belong to this exact output run")
        if ck.get("training_contract", {}).get("sha256") != contract["sha256"]:
            raise ValueError("Recovery data/model/loss/optimizer/order/schedule contract differs")
        if not 0 < ck["step"] <= schedule_steps:
            raise ValueError("Recovery step is outside the original plan")
        if ck["config"]["model"] != c.to_dict()["model"]:
            raise ValueError("Resume model mismatch")
        if (ck["sampler_stress"] != a.stress or ck.get("sampler_group_by_object", False) != a.group_by_object
                or ck.get("sampler_stress_activation", False) != a.stress_activation
                or ck.get("schedule_steps") != schedule_steps
                or ck.get("token_budget") != a.token_budget or ck.get("max_visual_tokens") != max_visual_tokens):
            raise ValueError("Resume training plan mismatch (order, schedule or token budget)")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        first = int(ck["step"])
        elapsed_before = float(ck.get("training_elapsed_seconds", 0.))
        skipped_updates = int(ck.get("skipped_updates", 0))
        states = ck.get("rank_rng_states") or []
        if len(states) == world:
            restore_rng(states[rank], device)
            previous_peaks = ck.get("gpu_peak_allocated_gib", [0.] * world)
        if rank == 0:
            restored = {}
            for name, current in [("model", model.state_dict()), ("optimizer", opt.state_dict()), ("scheduler", scheduler.state_dict())]:
                before = state_digest(ck[name])
                after = state_digest(current)
                assert before == after, f"Restored {name} state differs"
                restored[name] = after
            write_json(out / f"recovery_verified_step{first}.json", {
                "status": "PASSED", "step": first, "states_identical": restored, "contract_sha256": contract["sha256"],
                "checkpoint_world_size": ck.get("world_size"), "world_size": world})
            logging.info("resumed step %d (checkpoint world %s, now %d)", first, ck.get("world_size"), world)
        del ck

    objective = TrainingObjective(model, HungarianIntervalCriterion(c.loss).to(device))
    ddp = DDP(objective, device_ids=[local], output_device=local, broadcast_buffers=False,
              find_unused_parameters=True, gradient_as_bucket_view=True, bucket_cap_mb=32)
    collator = OnlineVideoCollator(tok.pad_token_id, c.model.num_slots, dataset.plans, video_processor,
                                   decode_threads=a.decode_threads, chunk_frames=a.vision_chunk_frames)
    builder = TaskBuilder(dataset, collator, out / "decode_failures.jsonl", rank, a.max_decode_failures)
    prefetcher = BoundedBytePrefetcher(
        batch_source=RankTasks(batches[first:stop], units, logical), build_batch=builder.build, cost_of=builder.cost,
        max_inflight_bytes=int(a.prefetch_gib * 2**30), max_inflight_batches=a.prefetch_batches,
        build_threads=a.prefetch_batches, name="online-prefetch")
    memory = CgroupMemory()
    base_events = memory.sample().get("events", {})
    interrupted = [False]
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: interrupted.__setitem__(0, True))
    ownership = Ownership(out, a.owner_id) if (a.owner_id and rank == 0) else None
    if ownership is not None:
        ownership.start()
    start = time.monotonic()
    last_log = start
    window_examples = 0
    window_loss = 0.
    window_steps = 0
    observed_peak = list(previous_peaks)
    last_checkpoint = [start]
    log_every = a.log_every or c.training.log_every

    # Save all ranks' RNG state, but write model and optimizer only once, atomically.
    def checkpoint(step, name):
        states = [None] * world if rank == 0 else None
        dist.gather_object(local_rng(device), states, dst=0)
        if rank == 0:
            data = {"model": _tensors_to_cpu(model.state_dict()), "optimizer": _tensors_to_cpu(opt.state_dict()),
                    "scheduler": scheduler.state_dict(), "step": step,
                    "epoch": sum(len(b) for b in batches[:step]) / len(dataset), "config": c.to_dict(),
                    "world_size": world, "reference_world_size": REFERENCE_WORLD, "rank_rng_states": states,
                    "schedule_steps": schedule_steps, "sampler_stress": a.stress,
                    "sampler_stress_activation": a.stress_activation, "sampler_group_by_object": a.group_by_object,
                    "examples_seen": sum(len(b) for b in batches[:step]),
                    "spatial_pooler_num_queries": c.model.spatial_pooler_num_queries,
                    "spatial_pooler_config": model.spatial_pooler.config_dict(),
                    "token_budget": a.token_budget, "max_visual_tokens": max_visual_tokens,
                    "skipped_updates": skipped_updates, "visual_features": "online"}
            data["training_contract"] = contract
            data["training_elapsed_seconds"] = elapsed_before + time.monotonic() - start
            data["gpu_peak_allocated_gib"] = observed_peak
            path = out / name
            atomic_torch_save(data, path)
            temp = out / ".checkpoint_last.tmp"
            temp.unlink(missing_ok=True)
            temp.symlink_to(path.name)
            temp.replace(out / "checkpoint_last.pt")
        dist.barrier()
        last_checkpoint[0] = time.monotonic()

    if rank == 0:
        write_json(out / "data_audit.json", {
            "records": len(dataset), "planned_steps": planned, "sum_epoch_samples": sum(map(len, batches)),
            "sample_id_sha256": order_sha,
            "sampler": f"global{global_batch}; four logical{logical} groups in eight (group, half) units dealt to {world} rank(s); inactive ranks use zero-weight dummy",
            "group_by_object": a.group_by_object, "resumed_from_step": first,
            "executed_examples": sum(map(len, batches[first:stop])), "T_max": max(lengths),
            "K": c.model.spatial_pooler_num_queries, "max_sequence_upper_bound": max(visual_costs) + text_tokens,
            "pooling_position": c.model.spatial_pooler_position, "visual_tokens_max": max(visual_costs),
            "visual_tokens_per_epoch": sum(visual_costs), "online": dataset.online_summary})

    def verify_rank_weights(step):
        digest = hashlib.sha256()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                digest.update(name.encode())
                digest.update(parameter.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        hashes = [None] * world
        dist.all_gather_object(hashes, digest.hexdigest())
        if len(set(hashes)) != 1:
            raise RuntimeError(f"Rank parameter divergence: {hashes}")
        if rank == 0:
            with (out / "rank_sync_checks.jsonl").open("a") as f:
                f.write(json.dumps({"step": step, "sha256_by_rank": hashes, "all_identical": True}) + "\n")

    verify_rank_weights(first)
    previous_end = time.monotonic()
    step = first
    try:
        for step, unit_batches in enumerate(prefetcher, first + 1):
            tick = time.monotonic()
            data_wait = tick - previous_end
            global_indices = batches[step - 1]
            active = math.ceil(len(global_indices) / logical)
            partial_update = len(global_indices) < global_batch
            # ---- physical chunks of every unit this rank owns -------------------------
            chunks = []
            for unit in unit_batches:
                logical_n = unit.pop("_logical_samples")
                positives = unit.pop("_logical_positives")
                local_n = unit.pop("_rank_examples")
                seq = (int(unit["spatial_pad_tokens"]) if post
                       else int(unit["spatial_pad_steps"]) * c.model.spatial_pooler_num_queries) + unit["input_ids"].shape[1]
                if seq > a.max_sequence:
                    raise RuntimeError(f"Sequence {seq} exceeds declared limit {a.max_sequence}")
                capacity = max(1, min(a.microbatch, a.token_budget // seq, logical))
                # Reuse a small set of FLA/Triton batch shapes.
                micro = 2 ** int(math.log2(capacity))
                n = len(unit["targets"])
                slots = unit["spatial_video_index"].tolist()
                for j in range(0, n, micro):
                    end = min(j + micro, n)
                    objects = {unit["spatial_object_ids"][slot] for slot in slots[j:end]}
                    chunks.append((unit, j, end, logical_n, positives, (world / active) if local_n else 0., objects, micro, seq))
            micro, seq = max(ch[7] for ch in chunks), max(ch[8] for ch in chunks)
            local_examples = sum(ch[2] - ch[1] for ch in chunks if ch[5] > 0)
            # Captured by value: ``chunks`` is deleted before the last tail_event of the update.
            chunk_count = len(chunks)

            def tail_event(stage, **fields):
                if partial_update:
                    with (out / f"epoch_tail_rank{rank}.jsonl").open("a") as handle:
                        handle.write(json.dumps({"step": step, "rank": rank, "stage": stage, "unix_time": time.time(),
                                                 "local_samples": local_examples, "chunks": chunk_count,
                                                 "microbatch": micro, "sequence": seq, **fields}) + "\n")
            tail_event("update_start")
            opt.zero_grad(set_to_none=True)
            loss_value = 0.
            component_values = torch.zeros(8, device=device, dtype=torch.float64)
            vision_before = encoder.stats["seconds"]
            features = {}
            nonfinite_loss = False
            for k, (unit, j, end, logical_n, positives, scale, objects, _, _) in enumerate(chunks):
                last = k == len(chunks) - 1
                chunk = encoder.attach(slice_online_batch(unit, j, end), features)
                if partial_update and last:
                    tail_event("waiting_before_last_microbatch", chunk=k)
                    wait_for_last_microbatch(tail_control_group, device)
                    tail_event("last_microbatch_ready", chunk=k)
                with contextlib.nullcontext() if last else ddp.no_sync():
                    loss, components = ddp(chunk, logical_n, positives, scale)
                    if not torch.isfinite(loss):
                        nonfinite_loss = True
                        logging.warning("rank %d step %d: non-finite loss on samples %s (seq %d)", rank, step,
                                        chunk["sample_id"], seq)
                    # Always backward: the synchronised reduction must fire on every rank.
                    loss.backward()
                    loss_value += float(loss.detach()) / world
                    component_values += components / world
                tail_event("microbatch_complete", chunk=k, synchronized=last)
                del chunk, loss, components
                later = set().union(*[ch[6] for ch in chunks[k + 1:]]) if not last else set()
                for oid in [oid for oid in features if oid not in later]:
                    del features[oid]
            del features, unit_batches, chunks
            vision_seconds = encoder.stats["seconds"] - vision_before
            if rank == 0 and (step <= 3 or step % log_every == 0 or step == stop):
                record_gradients(model.spatial_pooler, out, step)
            # The clipped norm is computed on all-reduced gradients: identical on every rank,
            # so skipping on a non-finite value is a rank-consistent decision.
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), c.training.max_grad_norm)
            skipped = not bool(torch.isfinite(grad))
            if skipped:
                skipped_updates += 1
                opt.zero_grad(set_to_none=True)
                logging.warning("rank %d step %d: non-finite gradient norm; optimizer step skipped (%d so far)",
                                rank, step, skipped_updates)
            else:
                opt.step()
            scheduler.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            tail_event("optimizer_update_complete")
            update_seconds = time.monotonic() - tick
            sample = memory.sample()
            current = sample.get("current_bytes") or 0
            inactive = sample.get("inactive_file_bytes") or 0
            limit = memory.limit_bytes or 768 * 2**30
            working = current - inactive
            unsafe = working > min(a.host_guard_gib * 2**30, limit * .95) or sample.get("events", {}).get("oom_kill", 0) > base_events.get("oom_kill", 0)
            save_due = rank == 0 and bool(c.training.checkpoint_max_seconds) and time.monotonic() - last_checkpoint[0] >= c.training.checkpoint_max_seconds
            taken_over_by = ownership.new_owner() if ownership is not None else None
            stats = torch.tensor([loss_value, float(interrupted[0] or unsafe or taken_over_by is not None),
                                  float(save_due), float(nonfinite_loss)], device=device, dtype=torch.float64)
            dist.all_reduce(stats)
            dist.all_reduce(component_values)
            finite = bool(torch.isfinite(stats[0])) and stats[3] == 0
            if finite and not torch.isclose(component_values[4:].sum(), stats[0], rtol=1e-5, atol=1e-6):
                raise RuntimeError("Logged loss contributions do not reconstruct the training objective")
            peak = torch.tensor([torch.cuda.max_memory_allocated(device) / 2**30, data_wait, update_seconds,
                                 float(micro), float(seq), vision_seconds], device=device)
            peaks = [torch.empty_like(peak) for _ in range(world)]
            dist.all_gather(peaks, peak)
            observed_peak = [max(x, float(p[0].item())) for x, p in zip(observed_peak, peaks)]
            window_examples += len(global_indices)
            window_loss += float(stats[0]) if finite else 0.
            window_steps += 1
            if rank == 0:
                now = time.monotonic()
                status = {"status": "training", "step": step, "planned_steps": planned,
                          "epoch": sum(len(b) for b in batches[:step]) / len(dataset),
                          "elapsed_seconds": elapsed_before + now - start, "loss": float(stats[0]), "grad_norm": float(grad),
                          "gpu_peak_allocated_gib": observed_peak, "cgroup_current_gib": current / 2**30,
                          "cgroup_working_gib": working / 2**30, "skipped_updates": skipped_updates,
                          "rank_timing_and_shape": [p.tolist() for p in peaks],
                          "rank_columns": ["gpu_peak_gib", "data_wait_s", "update_s", "microbatch", "sequence", "vision_s"],
                          "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                status["loss_components"] = {name: dict(zip(("start", "end", "membership", "presence"), component_values[offset:offset + 4].tolist()))
                                             for name, offset in [("raw", 0), ("weighted", 4)]}
                write_json(out / "status.json", status)
                if step <= 3 or step % log_every == 0 or step == stop:
                    row = status | {"window_loss": window_loss / window_steps, "examples_per_second": window_examples / (now - last_log),
                                    "seconds_per_step": (now - last_log) / window_steps, "rank0_microbatch": micro, "rank0_sequence": seq,
                                    "lr": {g["group_name"]: g["lr"] for g in opt.param_groups},
                                    "decode": collator.reader_stats(), "vision": dict(encoder.stats), "prefetch": prefetcher.stats()}
                    with (out / "train_log.jsonl").open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    logging.info("step %d/%d epoch %.4f loss %.5f grad %.3f %.2f ex/s %.1f s/step (data wait %.1f, vision %.1f) seq %d micro %d peaks %s",
                                 step, planned, status["epoch"], row["window_loss"], float(grad), row["examples_per_second"],
                                 row["seconds_per_step"], max(float(p[1]) for p in peaks), max(float(p[5]) for p in peaks),
                                 int(max(float(p[4]) for p in peaks)), micro, [round(x, 1) for x in observed_peak])
                    window_examples = 0
                    window_loss = 0.
                    window_steps = 0
                    last_log = now
            if step == first + 1:
                verify_rank_weights(step)
            if step in epoch_ends:
                verify_rank_weights(step)
                epoch_number = epoch_ends.index(step) + 1
                checkpoint(step, f"checkpoint_epoch{epoch_number}.pt")
                if rank == 0:
                    write_json(out / f"epoch{epoch_number}_summary.json", status | {"status": "epoch_complete", "epoch_number": epoch_number})
            elif (step == first + 1 or (c.training.checkpoint_every and step % c.training.checkpoint_every == 0)
                  or stats[2] > 0 or stats[1] > 0):
                checkpoint(step, "checkpoint_recovery.pt")
            if stats[1] > 0:
                if rank == 0:
                    reason = (f"handed over to {taken_over_by}" if taken_over_by is not None
                              else "signal or host working memory guard")
                    write_json(out / "status.json", status | {"status": "stopped_safely", "reason": reason})
                    logging.info("stopping after step %d: %s", step, reason)
                    if taken_over_by is not None:
                        # The checkpoint of this step is on disk (written just above).
                        ownership.release(step, taken_over_by)
                return
            previous_end = time.monotonic()
        verify_rank_weights(step)
        if step < planned:
            checkpoint(step, "checkpoint_smoke.pt")
        if rank == 0:
            final = "complete" if step == planned else "smoke_complete"
            write_json(out / "training_summary.json", {
                "status": final, "step": step, "planned_steps": planned,
                "epoch": sum(len(b) for b in batches[:step]) / len(dataset), "examples_seen": sum(len(b) for b in batches[:step]),
                "elapsed_seconds": elapsed_before + time.monotonic() - start, "executed_examples": sum(map(len, batches[first:step])),
                "resumed_from_step": first, "gpu_peak_allocated_gib": observed_peak, "world_size": world,
                "token_budget": a.token_budget, "max_visual_tokens": max_visual_tokens, "skipped_updates": skipped_updates,
                "decode_failures": builder.failures, "dropped_examples_rank0": builder.dropped_examples,
                "loader": {"prefetch": prefetcher.stats(), "decode": collator.reader_stats(), "vision": dict(encoder.stats)},
                "cgroup_final": memory.sample(), "online": dataset.online_summary})
            write_json(out / "status.json", {"status": final, "step": step, "planned_steps": planned})
    finally:
        prefetcher.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
