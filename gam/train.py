from __future__ import annotations

import argparse
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from vtg.config import load_config, validate_config
from vtg.data import (
    OMTGVideoGroundingDataset,
    VideoGroundingCollator,
    seed_worker,
)
from vtg.evaluation import collect_predictions, move_model_inputs, save_raw_predictions
from vtg.loss import HungarianIntervalCriterion
from vtg.metrics import evaluate_predictions, sweep_presence_threshold
from vtg.model import INTERVAL_VIDEO_PARAMETER_NAMES, Qwen35MomentGrounder
from vtg.soccer_cached import (
    SoccerCachedFeatureCollator,
    SoccerCachedFeatureDataset,
)
from vtg.unpooled_cached import (
    UnpooledSpatialCacheCollator,
    UnpooledSpatialCacheDataset,
)
from vtg.membudget import (
    GIB,
    HostMemoryBudget,
    MemorySampler,
    classify_exception,
)
from vtg.prefetch import BoundedBytePrefetcher
from vtg.utils import (
    JsonlLogger,
    capture_environment,
    load_checkpoint,
    load_checkpoint_with_moment_expansion,
    save_checkpoint,
    seed_everything,
    write_json,
)


LOGGER = logging.getLogger("vtg.train")


class EpochBatchSampler(Sampler[list[tuple[int, int]]]):
    """Deterministic epoch-aware batches with an O(1)-decode resume cursor."""

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
        seed: int,
        lengths: list[float] | None = None,
        group_by_length: bool = False,
    ) -> None:
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.lengths = [float(x) for x in lengths] if lengths is not None else None
        self.group_by_length = bool(group_by_length) and self.lengths is not None
        if self.group_by_length and len(self.lengths) != self.dataset_size:
            raise ValueError("lengths must match dataset_size for group_by_length")
        self.epoch = 0
        self.start_batch = 0
        if self.drop_last:
            self.batches_per_epoch = self.dataset_size // self.batch_size
        else:
            self.batches_per_epoch = math.ceil(self.dataset_size / self.batch_size)

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        if start_batch < 0 or start_batch > self.batches_per_epoch:
            raise ValueError(
                f"start_batch must be in [0, {self.batches_per_epoch}], got {start_batch}"
            )
        self.epoch = int(epoch)
        self.start_batch = int(start_batch)

    def _iter_grouped(self):
        # Bucket by length: samples of similar length share a batch where possible to reduce padding; batch order is shuffled so steps see
        # different lengths. Deterministic (seed+epoch); every epoch covers all samples exactly once.
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        perm = torch.randperm(self.dataset_size, generator=generator).tolist()
        order = sorted(perm, key=lambda i: self.lengths[i])  # stable: keeps the perm shuffle within equal lengths
        if self.drop_last:
            order = order[: self.batches_per_epoch * self.batch_size]
        batches = [order[o : o + self.batch_size] for o in range(0, len(order), self.batch_size)]
        batch_gen = torch.Generator().manual_seed(self.seed + self.epoch + 1000003)
        batch_order = torch.randperm(len(batches), generator=batch_gen).tolist()
        batches = [batches[i] for i in batch_order]
        for b in range(self.start_batch, len(batches)):
            yield [(self.epoch, index) for index in batches[b]]

    def __iter__(self):
        if self.group_by_length:
            yield from self._iter_grouped()
            return
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            indices = torch.randperm(self.dataset_size, generator=generator).tolist()
        else:
            indices = list(range(self.dataset_size))
        if self.drop_last:
            indices = indices[: self.batches_per_epoch * self.batch_size]
        first_index = self.start_batch * self.batch_size
        for offset in range(first_index, len(indices), self.batch_size):
            batch = indices[offset : offset + self.batch_size]
            if len(batch) < self.batch_size and self.drop_last:
                continue
            yield [(self.epoch, index) for index in batch]

    def __len__(self) -> int:
        return max(self.batches_per_epoch - self.start_batch, 0)


class EpochSampleSampler(Sampler[tuple[int, int]]):
    """Flatten logical batches into individual DataLoader index tasks.

    PyTorch executes an automatically-batched map-style request inside one
    worker, so a batch of 64 videos would otherwise be decoded serially by a
    single worker.  Keeping the batch sampler as the source of truth preserves
    its deterministic ordering and resume cursor while each yielded tuple can
    be dispatched to a different worker.
    """

    def __init__(self, batch_sampler: EpochBatchSampler) -> None:
        self.batch_sampler = batch_sampler

    def __iter__(self):
        for batch in self.batch_sampler:
            yield from batch

    def __len__(self) -> int:
        sampler = self.batch_sampler
        retained_examples = (
            sampler.batches_per_epoch * sampler.batch_size
            if sampler.drop_last
            else sampler.dataset_size
        )
        first_example = min(
            sampler.start_batch * sampler.batch_size,
            retained_examples,
        )
        return retained_examples - first_example


def _identity_sample_collate(example):
    """DataLoader no-auto-batching collate function (runs in a worker)."""

    return example


def _pin_memory_tree(value):
    """Pin tensors produced by the main-process batch collator."""

    if isinstance(value, torch.Tensor):
        return value.pin_memory()
    if isinstance(value, dict):
        return {key: _pin_memory_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_pin_memory_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_pin_memory_tree(item) for item in value)
    return value


class MainProcessBatchLoader:
    """Per-sample worker dispatch followed by ordered main-process batching.

    The public surface intentionally mirrors the subset of ``DataLoader`` used
    by training and evaluation: ``dataset``, ``batch_sampler``, ``__len__`` and
    iteration.  Samples are still returned in sampler order, so grouping every
    ``batch_size`` results exactly reconstructs ``EpochBatchSampler`` batches.
    """

    def __init__(
        self,
        dataset,
        collator,
        batch_sampler: EpochBatchSampler,
        num_workers: int,
        prefetch_factor: int,
        seed: int,
        pin_memory: bool = True,
    ) -> None:
        self.dataset = dataset
        self.batch_sampler = batch_sampler
        self.collator = collator
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self.sample_sampler = EpochSampleSampler(batch_sampler)

        # ``prefetch_factor`` in the configuration is expressed in logical
        # batches.  DataLoader now receives individual samples, so scale it to
        # keep roughly the same number of complete batches in flight.
        sample_prefetch_factor = None
        if num_workers > 0:
            samples_per_worker = math.ceil(batch_sampler.batch_size / num_workers)
            sample_prefetch_factor = max(1, samples_per_worker * prefetch_factor)

        kwargs = {
            "dataset": dataset,
            "batch_size": None,
            "sampler": self.sample_sampler,
            "collate_fn": _identity_sample_collate,
            "num_workers": num_workers,
            # Final tensors are created by ``collator`` in the main process and
            # pinned there, avoiding a pointless pin-then-copy of each sample.
            "pin_memory": False,
            "worker_init_fn": seed_worker,
            "persistent_workers": num_workers > 0,
            "generator": torch.Generator().manual_seed(seed),
        }
        if sample_prefetch_factor is not None:
            kwargs["prefetch_factor"] = sample_prefetch_factor
        self._sample_loader = DataLoader(**kwargs)

    def __len__(self) -> int:
        return len(self.batch_sampler)

    def __iter__(self):
        examples = []
        yielded_batches = 0
        for example in self._sample_loader:
            examples.append(example)
            if len(examples) < self.batch_sampler.batch_size:
                continue
            batch = self.collator(examples)
            if self.pin_memory:
                batch = _pin_memory_tree(batch)
            yield batch
            yielded_batches += 1
            examples = []

        if examples:
            if self.batch_sampler.drop_last:
                raise RuntimeError(
                    "Sample loader returned a partial batch despite drop_last=True"
                )
            batch = self.collator(examples)
            if self.pin_memory:
                batch = _pin_memory_tree(batch)
            yield batch
            yielded_batches += 1

        expected_batches = len(self.batch_sampler)
        if yielded_batches != expected_batches:
            raise RuntimeError(
                "Main-process batching reconstructed "
                f"{yielded_batches} batches, expected {expected_batches}"
            )


class BatchDispatchLoader:
    """Whole-microbatch worker dispatch, for the raw ``[T, S, 1024]`` spatial cache path.

    ``MainProcessBatchLoader`` dispatches one *sample* per worker task, which is right when the
    per-sample cost is a video decode.  Here the per-sample cost is a ~122 MiB read of a frozen
    visual object, and 395,689 records reference only 179,651 distinct objects, grouped into the
    same microbatch by the ``video_duration`` sort key.  Handing a worker the whole microbatch
    lets its collator read each distinct object exactly once (measured: 46.19 -> 25.7 TiB per
    epoch at microbatch 8) and pool it once.  Read parallelism inside the microbatch is restored
    by the collator's thread pool rather than by splitting the batch across workers.

    Mirrors the subset of the ``DataLoader`` surface training and evaluation use: ``dataset``,
    ``batch_sampler``, ``__len__``, iteration.  Batch *composition* and *order* are produced by
    the same ``EpochBatchSampler``, so this changes nothing about which samples are seen
    together -- only which process reads them.

    In this single-node build the default is ``num_workers=0`` plus an in-process
    :class:`~vtg.prefetch.BoundedBytePrefetcher`, because the tensors are mmap-backed: handing
    one to a DataLoader worker forces PyTorch to copy it into ``/dev/shm``, so every prefetched
    byte would be charged twice against the same 256 GiB cgroup (once reclaimable as file cache,
    once *un*reclaimable as shmem).  ``num_workers > 0`` remains available and then uses the
    stock ``DataLoader``, with ``prefetch_factor``/``persistent_workers`` passed only in that
    branch -- they are multiprocess-only options and PyTorch rejects them at ``num_workers=0``.
    """

    def __init__(
        self,
        dataset,
        collator,
        batch_sampler: EpochBatchSampler,
        num_workers: int,
        prefetch_factor: int,
        seed: int,
        pin_memory: bool = False,
        max_inflight_bytes: int | None = None,
        max_inflight_batches: int = 3,
    ) -> None:
        self.dataset = dataset
        self.collator = collator
        self.batch_sampler = batch_sampler
        self.num_workers = int(num_workers)
        self.prefetcher: BoundedBytePrefetcher | None = None
        self._loader: DataLoader | None = None

        if self.num_workers == 0 and max_inflight_bytes:
            if not hasattr(dataset, "batch_cost_bytes"):
                raise TypeError(
                    f"{type(dataset).__name__} has no batch_cost_bytes(); the bounded prefetch "
                    "queue cannot admit batches without their exact byte cost"
                )
            self.prefetcher = BoundedBytePrefetcher(
                batch_source=batch_sampler,
                build_batch=lambda indices: dataset.build_batch(indices, collator),
                cost_of=dataset.batch_cost_bytes,
                max_inflight_bytes=int(max_inflight_bytes),
                max_inflight_batches=int(max_inflight_batches),
                build_threads=int(max_inflight_batches),
                expected_batches=None,   # set per-epoch in __iter__
                name="spatial-prefetch",
            )
        else:
            kwargs = {
                "dataset": dataset,
                "batch_sampler": batch_sampler,
                "collate_fn": collator,
                "num_workers": self.num_workers,
                # Pinning is off by default here: the batch holds ragged multi-hundred-MiB
                # bfloat16 tensors, and pinning them costs a full extra host copy per batch
                # into memory that cannot be reclaimed under pressure.
                "pin_memory": bool(pin_memory),
                "worker_init_fn": seed_worker,
                "generator": torch.Generator().manual_seed(seed),
            }
            if self.num_workers > 0:
                kwargs["prefetch_factor"] = max(1, int(prefetch_factor))
                kwargs["persistent_workers"] = True
            self._loader = DataLoader(**kwargs)

    def __len__(self) -> int:
        return len(self.batch_sampler)

    def loader_stats(self) -> dict:
        stats: dict = {"num_workers": self.num_workers}
        if self.prefetcher is not None:
            stats["prefetch"] = self.prefetcher.stats()
        reader_stats = getattr(self.collator, "reader_stats", None)
        if callable(reader_stats):
            stats["reader"] = reader_stats()
        return stats

    def __iter__(self):
        expected = len(self.batch_sampler)
        yielded = 0
        source = self.prefetcher if self.prefetcher is not None else self._loader
        if self.prefetcher is not None:
            self.prefetcher.expected_batches = None
        for batch in source:
            yield batch
            yielded += 1
        if yielded != expected:
            raise RuntimeError(
                f"Batch dispatch produced {yielded} batches, expected {expected}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Qwen3.5 multi-interval VTG")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--initialize-from")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--fusion-only-steps", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--prefetch-factor", type=int)
    parser.add_argument("--read-threads", type=int,
                        help="data.spatial_cache_read_threads (per DataLoader worker)")
    parser.add_argument("--pin-memory", dest="pin_memory", action="store_true", default=None)
    parser.add_argument("--no-pin-memory", dest="pin_memory", action="store_false", default=None)
    parser.add_argument("--host-lru-gib", type=float,
                        help="data.spatial_cache_host_lru_gib")
    parser.add_argument("--log-every", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-checkpoint", action="store_true")
    return parser.parse_args()


def apply_overrides(config, args: argparse.Namespace) -> None:
    if args.max_steps is not None:
        config.training.max_steps = args.max_steps
    if args.train_limit is not None:
        config.data.train_limit = args.train_limit
    if args.val_limit is not None:
        config.data.val_limit = args.val_limit
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    if args.gradient_accumulation_steps is not None:
        config.training.gradient_accumulation_steps = (
            args.gradient_accumulation_steps
        )
    if args.fusion_only_steps is not None:
        config.training.fusion_only_steps = args.fusion_only_steps
    if args.num_workers is not None:
        config.data.num_workers = args.num_workers
    if args.prefetch_factor is not None:
        config.data.prefetch_factor = args.prefetch_factor
    if args.pin_memory is not None:
        config.data.spatial_cache_pin_memory = args.pin_memory
    if args.read_threads is not None:
        config.data.spatial_cache_read_threads = args.read_threads
    if args.host_lru_gib is not None:
        config.data.spatial_cache_host_lru_gib = args.host_lru_gib
    if args.log_every is not None:
        config.training.log_every = args.log_every
    if args.output_dir is not None:
        config.training.output_dir = args.output_dir
    if args.initialize_from is not None:
        config.training.initialize_from = args.initialize_from
    validate_config(config)


def make_loader(
    dataset,
    collator,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    prefetch_factor: int,
    seed: int,
    drop_last: bool | None = None,
    lengths: list | None = None,
    group_by_length: bool = False,
    batch_dispatch: bool = False,
    pin_memory: bool | None = None,
    max_inflight_bytes: int | None = None,
    max_inflight_batches: int = 3,
):
    if drop_last is None:
        drop_last = shuffle
    batch_sampler = EpochBatchSampler(
        dataset_size=len(dataset),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        seed=seed,
        lengths=lengths,
        group_by_length=group_by_length,
    )
    if batch_dispatch:
        return BatchDispatchLoader(
            dataset=dataset,
            collator=collator,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            seed=seed,
            pin_memory=False if pin_memory is None else pin_memory,
            max_inflight_bytes=max_inflight_bytes,
            max_inflight_batches=max_inflight_batches,
        )
    return MainProcessBatchLoader(
        dataset=dataset,
        collator=collator,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        seed=seed,
        pin_memory=True if pin_memory is None else pin_memory,
    )


def make_optimizer(model, config):
    groups: dict[tuple[str, bool], list[torch.nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("backbone."):
            family = "backbone"
        elif name.startswith("spatial_pooler."):
            # Third family so the pooler gets its own configured rate (training.pooler_lr)
            # instead of silently inheriting head_lr, and so the rate is visible in the logs.
            family = "pooler"
        else:
            family = "head"
        no_decay = (
            parameter.ndim < 2
            or name.endswith(".bias")
            or "norm" in name.lower()
            # The learned spatial queries are token-like parameters, exactly like
            # moment_tokens, which the reference recipe also excludes from weight decay.
            or name == "moment_tokens"
            or name == "spatial_pooler.queries"
        )
        groups.setdefault((family, no_decay), []).append(parameter)

    family_lr = {
        "backbone": config.training.backbone_lr,
        "head": config.training.head_lr,
        "pooler": getattr(config.training, "pooler_lr", config.training.head_lr),
    }
    optimizer_groups = []
    for (family, no_decay), parameters in groups.items():
        optimizer_groups.append(
            {
                "params": parameters,
                "lr": family_lr[family],
                "weight_decay": 0.0 if no_decay else config.training.weight_decay,
                "group_name": f"{family}_{'no_decay' if no_decay else 'decay'}",
            }
        )
    fused = torch.cuda.is_available()
    return torch.optim.AdamW(
        optimizer_groups,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=fused,
    )


def make_scheduler(optimizer, total_steps: int, training_config):
    default_warmup_steps = int(round(total_steps * training_config.warmup_ratio))

    def learning_rate_multiplier(step: int, warmup_steps: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    lambdas = []
    configured_by_family = {
        "backbone": training_config.backbone_warmup_steps,
        "head": training_config.head_warmup_steps,
        "pooler": getattr(training_config, "pooler_warmup_steps", None),
    }
    for group in optimizer.param_groups:
        family = str(group["group_name"]).split("_", 1)[0]
        configured = configured_by_family.get(family, training_config.head_warmup_steps)
        warmup_steps = default_warmup_steps if configured is None else configured
        lambdas.append(
            lambda step, warmup_steps=warmup_steps: learning_rate_multiplier(
                step, warmup_steps
            )
        )
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)


def apply_training_phase_gradient_mask(
    model: torch.nn.Module,
    global_step: int,
    fusion_only_steps: int,
    head_only_warmup_steps: int,
) -> str:
    """Mask gradients for the current optimizer-update phase.

    ``global_step`` is the number of already completed updates, so a value of
    ``N`` for ``fusion_only_steps`` selects updates 0 through N-1. The explicit
    video projections take precedence over the legacy backbone warmup.
    """

    if global_step < fusion_only_steps:
        parameter_names = dict(model.named_parameters())
        missing = INTERVAL_VIDEO_PARAMETER_NAMES - set(parameter_names)
        if missing:
            raise ValueError(
                "fusion-only training requires interval video parameters: "
                f"missing={sorted(missing)}"
            )
        for name, parameter in parameter_names.items():
            if name not in INTERVAL_VIDEO_PARAMETER_NAMES:
                parameter.grad = None
        return "fusion_only"

    if global_step < head_only_warmup_steps:
        for name, parameter in model.named_parameters():
            if name.startswith("backbone."):
                parameter.grad = None
        return "head_only"
    return "joint"


def selected_gradient_norm(
    model: torch.nn.Module,
    parameter_names: frozenset[str],
) -> float:
    """Return an fp32 aggregate L2 norm before gradient clipping."""

    squared_norm = 0.0
    for name, parameter in model.named_parameters():
        if name in parameter_names and parameter.grad is not None:
            norm = parameter.grad.detach().float().norm(2)
            squared_norm += float(norm.square())
    return math.sqrt(squared_norm)


def train_loop(
    model,
    criterion,
    train_loader,
    optimizer,
    scheduler,
    config,
    device,
    output_dir: Path,
    start_step: int = 0,
    start_micro_batches: int = 0,
    save_periodic_checkpoints: bool = True,
    progress_state: dict | None = None,
    mem_sampler=None,
    extra_checkpoint_state=None,
) -> tuple[int, float, dict[str, float]]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logger = JsonlLogger(
        output_dir / "train_log.jsonl", truncate=start_step == 0
    )
    accumulation = config.training.gradient_accumulation_steps

    # ---- resumable-checkpoint machinery (shared by step / water-mark / epoch paths) ----
    # extra_checkpoint_state carries K and the full pooler geometry (spatial_pool_queries,
    # spatial_pooler_config) so the eval driver can rebuild and hard-verify the model without
    # guessing; it travels in every checkpoint alongside micro_batches_seen.
    extra_checkpoint_state = dict(extra_checkpoint_state or {})
    checkpoint_first_step = int(getattr(config.training, "checkpoint_first_step", 20))
    checkpoint_max_seconds = float(getattr(config.training, "checkpoint_max_seconds", 600.0))
    keep_last = int(getattr(config.training, "keep_last_step_checkpoints", 0) or 0)

    def _prune_step_checkpoints() -> None:
        if keep_last <= 0:
            return
        step_checkpoints = sorted(
            output_dir.glob("checkpoint_step*.pt"),
            key=lambda p: int(p.stem[len("checkpoint_step"):]),
        )
        for stale in step_checkpoints[:-keep_last]:
            try:
                stale.unlink()
                LOGGER.info("Pruned stale step checkpoint %s", stale.name)
            except OSError as error:
                LOGGER.warning("Could not prune %s: %s", stale.name, error)

    def save_resumable(path: Path, step: int, epoch_frac: float, micro_seen: int,
                       link_last: bool = True) -> None:
        """Write one atomic, fully-resumable checkpoint (model incl. pooler + opt + sched + RNG).

        save_checkpoint itself writes to a temp file and os.replace()s into place, and it makes
        a CPU copy of the model+optimizer state -- that transient host copy is profiled and
        budgeted for; we never stack two concurrent async saves.
        """
        extra = dict(extra_checkpoint_state)
        extra["micro_batches_seen"] = int(micro_seen)
        save_checkpoint(
            path,
            model,
            step,
            epoch_frac,
            config.to_dict(),
            optimizer if config.training.save_optimizer else None,
            scheduler if config.training.save_optimizer else None,
            extra_state=extra,
        )
        if link_last:
            latest_link = output_dir / "checkpoint_last.pt"
            temporary_link = output_dir / ".checkpoint_last.pt.tmp"
            temporary_link.unlink(missing_ok=True)
            temporary_link.symlink_to(path.name)
            os.replace(temporary_link, latest_link)

    maximum_steps = config.training.max_steps
    global_step = start_step
    # Checkpoint cadence state.  On a fresh run no checkpoint exists yet, so the FIRST save is
    # forced at checkpoint_first_step (default 20) -- the whole reason the prior K=4 attempt lost
    # 540 updates was checkpoint_every=2000 with no earlier save.  On resume a resumable state
    # already exists, so we seed the cadence from the resumed step/now.
    last_checkpoint_step = start_step
    last_checkpoint_time = time.time()
    first_checkpoint_done = start_step > 0
    batch_sampler = train_loader.batch_sampler
    if not isinstance(batch_sampler, EpochBatchSampler):
        raise TypeError("train_loader must use EpochBatchSampler")
    batches_per_epoch = batch_sampler.batches_per_epoch
    if batches_per_epoch < 1:
        raise ValueError(
            "Training loader has zero batches; increase train_limit or reduce batch_size"
        )
    last_epoch_fraction = start_micro_batches / batches_per_epoch
    start_time = time.time()
    window_start = start_time
    window_loss = window_presence = 0.0
    window_start_loss = window_end_loss = window_membership_loss = 0.0
    window_boundary_loss = window_relevance_loss = 0.0
    window_presence_positive = window_presence_negative = 0.0
    window_matched_frame_iou = 0.0
    window_positive_probability = window_negative_probability = 0.0
    window_positive_slots = window_negative_slots = 0
    log_window_micro_steps = 0
    optimizer_updates_window = 0
    accumulation_count = 0
    micro_batches_seen = 0
    completed_examples = 0
    total_samples_seen = 0
    total_tokens_seen = 0
    total_lm_visual_tokens_seen = 0
    total_spatial_tokens_read = 0
    total_distinct_objects = 0
    spatial_queries = int(getattr(model, "num_spatial_queries", 1))
    micro_batch_size_hist: dict[int, int] = {}
    stop = False

    if progress_state is None:
        progress_state = {}
    progress_state.update(
        {
            "step": global_step,
            "epoch": last_epoch_fraction,
            "micro_batches_seen": start_micro_batches,
        }
    )

    if maximum_steps is not None and global_step >= maximum_steps:
        summary = {
            "steps": global_step,
            "examples_seen": 0,
            "micro_batches_seen": start_micro_batches,
            "elapsed_seconds": time.time() - start_time,
            "epoch": last_epoch_fraction,
        }
        return global_step, last_epoch_fraction, summary

    total_micro_batches = int(
        math.ceil(batches_per_epoch * config.training.epochs)
    )
    if start_micro_batches > total_micro_batches:
        raise ValueError(
            f"Resume cursor {start_micro_batches} exceeds planned {total_micro_batches} batches"
        )
    first_epoch = start_micro_batches // batches_per_epoch
    full_epochs = int(math.ceil(total_micro_batches / batches_per_epoch))
    micro_batches_seen = start_micro_batches
    for epoch_index in range(first_epoch, full_epochs):
        start_batch = (
            start_micro_batches % batches_per_epoch
            if epoch_index == first_epoch
            else 0
        )
        batch_sampler.set_epoch(epoch_index, start_batch=start_batch)
        for batch in train_loader:
            if micro_batches_seen >= total_micro_batches:
                stop = True
                break
            micro_batches_seen += 1
            epoch_fraction = micro_batches_seen / batches_per_epoch

            _bs = len(batch["targets"])
            total_samples_seen += _bs
            micro_batch_size_hist[_bs] = micro_batch_size_hist.get(_bs, 0) + 1
            _vm = batch.get("precomputed_video_mask")
            if _vm is not None:
                total_tokens_seen += int(_vm.sum().item())
                total_lm_visual_tokens_seen += int(_vm.sum().item())
            _steps = batch.get("spatial_video_steps")
            if _steps is not None:
                # T is per DISTINCT object; expand through the index map so the count is per
                # record.  temporal tokens = sum T (what the head sees); LM visual tokens =
                # sum T*K (what the language model sees).  For K=1 they coincide, but they are
                # different quantities and are reported separately.
                _per_record_T = _steps[batch["spatial_video_index"]]
                _t = int(_per_record_T.sum().item())
                total_tokens_seen += _t
                total_lm_visual_tokens_seen += _t * spatial_queries
                total_spatial_tokens_read += int(
                    (batch["spatial_video_steps"] * batch["spatial_video_lengths"]).sum().item()
                )
                total_distinct_objects += int(len(batch["spatial_video_tokens"]))

            model_inputs = move_model_inputs(batch, device)
            targets = [target.to(device, non_blocking=True) for target in batch["targets"]]
            output = model(**model_inputs)
            loss_output = criterion(
                output.intervals,
                output.presence_logits,
                targets,
                annotation_scopes=batch["annotation_scope"],
                membership_logits=output.membership_logits,
                start_logits=output.start_logits,
                end_logits=output.end_logits,
                pred_start_idx=output.pred_start_idx,
                pred_end_idx=output.pred_end_idx,
                temporal_valid_lengths=output.temporal_valid_lengths,
                temporal_mask=output.temporal_mask,
            )
            (loss_output.loss / accumulation).backward()
            accumulation_count += 1

            window_loss += float(loss_output.loss.detach())
            window_start_loss += float(loss_output.start_loss.detach())
            window_end_loss += float(loss_output.end_loss.detach())
            window_membership_loss += float(loss_output.membership_loss.detach())
            window_presence += float(loss_output.presence_loss.detach())
            window_boundary_loss += float(loss_output.boundary_loss.detach())
            window_relevance_loss += float(loss_output.relevance_loss.detach())
            window_presence_positive += float(
                loss_output.presence_positive_loss.detach()
            )
            window_presence_negative += float(
                loss_output.presence_negative_loss.detach()
            )
            window_matched_frame_iou += float(loss_output.mean_matched_frame_iou.detach())
            window_positive_probability += float(
                loss_output.mean_positive_probability.detach()
            )
            window_negative_probability += float(
                loss_output.mean_negative_probability.detach()
            )
            window_positive_slots += loss_output.positive_slots
            window_negative_slots += loss_output.negative_slots_supervised
            log_window_micro_steps += 1
            completed_examples += len(targets)
            last_epoch_fraction = epoch_fraction

            is_final_micro_batch = micro_batches_seen >= total_micro_batches
            is_update = accumulation_count == accumulation or is_final_micro_batch
            if not is_update:
                continue

            # The loss is normally divided by the configured accumulation
            # factor. Correct the scale when a fractional epoch leaves a short
            # final accumulation window.
            if accumulation_count < accumulation:
                correction = accumulation / accumulation_count
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(correction)

            training_phase = apply_training_phase_gradient_mask(
                model,
                global_step,
                config.training.fusion_only_steps,
                config.training.head_only_warmup_steps,
            )
            fusion_only = training_phase == "fusion_only"
            head_only_warmup = training_phase == "head_only"

            fusion_gradient_norm = selected_gradient_norm(
                model,
                INTERVAL_VIDEO_PARAMETER_NAMES,
            )
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.training.max_grad_norm
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            accumulation_count = 0
            optimizer_updates_window += 1
            progress_state.update(
                {
                    "step": global_step,
                    "epoch": epoch_fraction,
                    "micro_batches_seen": micro_batches_seen,
                }
            )

            reached_step_limit = (
                maximum_steps is not None and global_step >= maximum_steps
            )
            if (
                global_step % config.training.log_every == 0
                or global_step == 1
                or is_final_micro_batch
                or reached_step_limit
            ):
                now = time.time()
                denominator = max(log_window_micro_steps, 1)
                learning_rates = {
                    group["group_name"]: group["lr"]
                    for group in optimizer.param_groups
                }
                values = {
                    "step": global_step,
                    "epoch": epoch_fraction,
                    "loss": window_loss / denominator,
                    # The four raw losses and the two group sub-totals.
                    "start_loss": window_start_loss / denominator,
                    "end_loss": window_end_loss / denominator,
                    "membership_loss": window_membership_loss / denominator,
                    "presence_loss": window_presence / denominator,
                    "boundary_loss": window_boundary_loss / denominator,
                    "relevance_loss": window_relevance_loss / denominator,
                    "presence_positive_loss": (
                        window_presence_positive / denominator
                    ),
                    "presence_negative_loss": (
                        window_presence_negative / denominator
                    ),
                    "mean_matched_frame_iou": window_matched_frame_iou / denominator,
                    "mean_positive_probability": (
                        window_positive_probability / denominator
                    ),
                    "mean_negative_probability": (
                        window_negative_probability / denominator
                    ),
                    "presence_probability_gap": (
                        window_positive_probability - window_negative_probability
                    ) / denominator,
                    "positive_slots": window_positive_slots,
                    "negative_slots_supervised": window_negative_slots,
                    "training_phase": training_phase,
                    "fusion_only": fusion_only,
                    "head_only_warmup": head_only_warmup,
                    "fusion_gradient_norm": fusion_gradient_norm,
                    "gradient_norm": float(gradient_norm),
                    # default=0.0: with freeze_backbone the optimizer has no backbone group at
                    # all (make_optimizer skips requires_grad=False params), and max() over an
                    # empty sequence would raise. Ported from the 100-epoch tree, train.py:752.
                    "backbone_lr": max(
                        (lr for name, lr in learning_rates.items() if name.startswith("backbone_")),
                        default=0.0,
                    ),
                    "head_lr": max(
                        (lr for name, lr in learning_rates.items() if name.startswith("head_")),
                        default=0.0,
                    ),
                    "pooler_lr": max(
                        (lr for name, lr in learning_rates.items()
                         if name.startswith("pooler_")),
                        default=0.0,
                    ),
                    "examples_seen": completed_examples,
                    "temporal_tokens_seen": total_tokens_seen,
                    "lm_visual_tokens_seen": total_lm_visual_tokens_seen,
                    "seconds_per_optimizer_step": (
                        (now - window_start)
                        / max(optimizer_updates_window, 1)
                    ),
                    "gpu_memory_allocated_gb": torch.cuda.memory_allocated() / 1e9,
                    "gpu_memory_peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                }
                if mem_sampler is not None:
                    row = mem_sampler.last or {}
                    cg = row.get("cgroup") or {}
                    values["host_cgroup_current_gb"] = (cg.get("current_bytes") or 0) / 1e9
                    values["host_cgroup_anon_gb"] = (cg.get("anon_bytes") or 0) / 1e9
                    values["host_cgroup_file_gb"] = (cg.get("file_bytes") or 0) / 1e9
                    values["host_pss_sum_gb"] = (
                        (row.get("proc") or {}).get("pss_sum_bytes") or 0
                    ) / 1e9
                    values["dev_shm_gb"] = (
                        (row.get("shm") or {}).get("shm_used_bytes") or 0
                    ) / 1e9
                stats = train_loader.loader_stats() if hasattr(train_loader, "loader_stats") else {}
                pf = stats.get("prefetch") or {}
                if pf:
                    values["prefetch_gib_in_flight"] = round(pf.get("gib_in_flight", 0.0), 3)
                    values["prefetch_peak_gib"] = round(pf.get("peak_gib_in_flight", 0.0), 3)
                    values["prefetch_consumer_wait_s"] = pf.get("consumer_wait_seconds")
                    values["prefetch_producer_blocked_s"] = pf.get("producer_blocked_seconds")
                    values["prefetch_oversize_admissions"] = pf.get("oversize_admissions")
                rd = stats.get("reader") or {}
                if rd.get("reads"):
                    values["reader_gib_read"] = round(rd.get("read_bytes", 0) / GIB, 2)
                    values["reader_sliced_reads"] = rd.get("sliced_reads", 0)
                logger.log(values)
                LOGGER.info(
                    "step=%d epoch=%.4f loss=%.4f start=%.4f end=%.4f mem=%.4f "
                    "pres=%.4f fiou=%.3f grad=%.3f gpu=%.1fGB",
                    global_step,
                    epoch_fraction,
                    values["loss"],
                    values["start_loss"],
                    values["end_loss"],
                    values["membership_loss"],
                    values["presence_loss"],
                    values["mean_matched_frame_iou"],
                    values["gradient_norm"],
                    values["gpu_memory_allocated_gb"],
                )
                window_loss = window_presence = 0.0
                window_start_loss = window_end_loss = window_membership_loss = 0.0
                window_boundary_loss = window_relevance_loss = 0.0
                window_presence_positive = window_presence_negative = 0.0
                window_matched_frame_iou = 0.0
                window_positive_probability = window_negative_probability = 0.0
                window_positive_slots = window_negative_slots = 0
                log_window_micro_steps = 0
                optimizer_updates_window = 0
                window_start = now

            # ---- checkpoint cadence: first save forced early, then every N updates OR M
            # seconds, whichever comes first.  This is the fix for the lost-540-updates bug:
            # a resume point exists within checkpoint_first_step updates and never more than
            # checkpoint_max_seconds of wall clock apart, regardless of checkpoint_every.
            due_first = (not first_checkpoint_done) and global_step >= checkpoint_first_step
            due_steps = (
                config.training.checkpoint_every > 0
                and (global_step - last_checkpoint_step) >= config.training.checkpoint_every
            )
            due_time = (
                checkpoint_max_seconds > 0
                and (time.time() - last_checkpoint_time) >= checkpoint_max_seconds
            )
            if save_periodic_checkpoints and (due_first or due_steps or due_time):
                checkpoint_path = output_dir / f"checkpoint_step{global_step:06d}.pt"
                save_resumable(checkpoint_path, global_step, epoch_fraction, micro_batches_seen)
                last_checkpoint_step = global_step
                last_checkpoint_time = time.time()
                first_checkpoint_done = True
                LOGGER.info(
                    "Saved resumable checkpoint %s at step %d (trigger: %s)",
                    checkpoint_path.name, global_step,
                    "first" if due_first else ("steps" if due_steps else "time"),
                )
                _prune_step_checkpoints()

            # ---- host-memory high-water guard: stop cleanly at THIS update boundary rather
            # than waiting for a hard OOM.  'high' sheds nothing on its own (an mmap reader
            # sits near the limit by design); 'hard' means anon+shmem crossed the hard mark,
            # so we checkpoint and exit for the supervisor to resume, never kill mid-window.
            if mem_sampler is not None:
                water, detail = mem_sampler.water_state()
                if water == "hard":
                    LOGGER.error(
                        "HOST MEMORY HARD WATER: anon+shmem=%.1f GiB >= %.1f GiB; "
                        "checkpointing and exiting for supervised resume. detail=%s",
                        detail["anon_plus_shmem_gib"], detail["hard_water_gib"], detail,
                    )
                    if save_periodic_checkpoints:
                        wm = output_dir / f"checkpoint_step{global_step:06d}.pt"
                        save_resumable(wm, global_step, epoch_fraction, micro_batches_seen)
                        last_checkpoint_step = global_step
                        first_checkpoint_done = True
                    write_json(output_dir / "memory_stop.json", {
                        "reason": "HOST_MEMORY_HARD_WATER", "step": global_step,
                        "micro_batches_seen": micro_batches_seen, "detail": detail,
                    })
                    stop = True
                    break

            if reached_step_limit:
                stop = True
                break

        # ---- epoch-boundary accumulation flush -----------------------------------------
        # With gradient_accumulation_steps > 1 an accumulation window would otherwise straddle
        # the epoch boundary, so the epoch checkpoint below would record micro_batches_seen for
        # microbatches whose gradients were backward()'d but never stepped -- and resume, which
        # skips to micro_batches_seen, would silently drop them.  Flushing here re-normalises the
        # short window by the samples that actually participated (never "continue dividing by the
        # fixed GA") and steps, so the epoch checkpoint lands on a true optimizer-update boundary
        # and no gradient is discarded.  planned_steps in main() accounts for one such flush per
        # epoch, so the scheduler's cosine still lands exactly at 0.
        if (
            not stop
            and accumulation_count > 0
            and getattr(config.training, "flush_accumulation_at_epoch_end", True)
        ):
            if accumulation_count < accumulation:
                correction = accumulation / accumulation_count
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(correction)
            apply_training_phase_gradient_mask(
                model, global_step,
                config.training.fusion_only_steps,
                config.training.head_only_warmup_steps,
            )
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            accumulation_count = 0
            optimizer_updates_window += 1
            progress_state.update({
                "step": global_step, "epoch": last_epoch_fraction,
                "micro_batches_seen": micro_batches_seen,
            })
            LOGGER.info(
                "Epoch %d boundary: flushed partial accumulation window -> update %d",
                epoch_index + 1, global_step,
            )

        # epoch-boundary checkpoint (full-epoch training only; used for the per-epoch full-val eval and for resume)
        # v3.1: gated by checkpoint_every_epochs so a 100-epoch run writes 10 checkpoints
        # instead of 100 (~52 GB instead of ~520 GB). The final epoch is always written --
        # checkpoint_final.pt and the reportable end-state depend on it.
        ep_num = epoch_index + 1
        every_epochs = int(getattr(config.training, "checkpoint_every_epochs", 1) or 1)
        total_epochs_planned = int(math.ceil(config.training.epochs))
        save_this_epoch = (
            every_epochs <= 1
            or ep_num % every_epochs == 0
            or ep_num >= total_epochs_planned
        )
        if save_periodic_checkpoints and config.training.max_steps is None and save_this_epoch:
            ep_path = output_dir / f"checkpoint_epoch{ep_num}.pt"
            save_resumable(
                ep_path, global_step, micro_batches_seen / batches_per_epoch,
                micro_batches_seen,
            )
            last_checkpoint_step = global_step
            last_checkpoint_time = time.time()
            first_checkpoint_done = True
            LOGGER.info("Saved epoch checkpoint %s at step %d", ep_path.name, global_step)
        if stop:
            break

    summary = {
        "steps": global_step,
        "examples_seen": completed_examples,
        "samples_seen": total_samples_seen,
        "temporal_tokens_seen": total_tokens_seen,
        "lm_visual_tokens_seen": total_lm_visual_tokens_seen,
        "spatial_queries_K": spatial_queries,
        "spatial_tokens_pooled": total_spatial_tokens_read,
        "distinct_cache_objects_read": total_distinct_objects,
        "micro_batch_size_hist": {str(k): v for k, v in sorted(micro_batch_size_hist.items())},
        "optimizer_steps": global_step - start_step,
        "batches_per_epoch": batches_per_epoch,
        "micro_batches_seen": micro_batches_seen,
        "elapsed_seconds": time.time() - start_time,
        "epoch": last_epoch_fraction,
    }
    return global_step, last_epoch_fraction, summary


def run_evaluation(model, criterion, val_loader, config, device, output_dir: Path, tag: str = "", save_preds: bool = True):
    LOGGER.info("Running validation on %d examples (tag=%s)", len(val_loader.dataset), tag or "final")
    predictions, validation_loss = collect_predictions(
        model, val_loader, criterion, device
    )
    thresholds = np.arange(
        config.evaluation.sweep_min,
        config.evaluation.sweep_max + config.evaluation.sweep_step / 2.0,
        config.evaluation.sweep_step,
    ).round(6).tolist()
    best_threshold, sweep = sweep_presence_threshold(
        predictions,
        thresholds,
        nms_threshold=None,
        tiou_thresholds=config.evaluation.tiou_thresholds,
    )
    best_count_aware_row = max(
        sweep,
        key=lambda row: (
            row["effective_temporal_f1"],
            row["count_accuracy"],
            -row["cardinality_mae"],
            -abs(row["threshold"] - 0.5),
        ),
    )
    best_count_aware_threshold = float(best_count_aware_row["threshold"])
    default_metrics = evaluate_predictions(
        predictions,
        config.evaluation.presence_threshold,
        config.evaluation.tiou_thresholds,
        nms_threshold=None,
    )
    best_metrics = evaluate_predictions(
        predictions,
        best_threshold,
        config.evaluation.tiou_thresholds,
        nms_threshold=None,
    )
    best_count_aware_metrics = evaluate_predictions(
        predictions,
        best_count_aware_threshold,
        config.evaluation.tiou_thresholds,
        nms_threshold=None,
    )
    result = {
        "validation_loss": validation_loss,
        "threshold_sweep": sweep,
        "best_presence_threshold": best_threshold,
        "best_recall_oriented_threshold": best_threshold,
        "best_count_aware_threshold": best_count_aware_threshold,
        "metrics_at_default_threshold": default_metrics,
        "metrics_at_best_threshold": best_metrics,
        "metrics_at_count_aware_threshold": best_count_aware_metrics,
    }
    if config.evaluation.temporal_nms_threshold is not None:
        result["metrics_at_best_threshold_with_nms"] = evaluate_predictions(
            predictions,
            best_threshold,
            config.evaluation.tiou_thresholds,
            nms_threshold=config.evaluation.temporal_nms_threshold,
        )
    # --- 3-way separated evaluator (oracle / top-GT-count / decoded) ---
    from vtg.eval_v4 import evaluate_v4, format_v4_report
    v4 = evaluate_v4(predictions, config.evaluation.tiou_thresholds)
    result["v4_metrics"] = v4
    suffix = f"_{tag}" if tag else ""
    write_json(output_dir / f"validation_metrics{suffix}.json", result)
    write_json(output_dir / f"validation_v4_metrics{suffix}.json", v4)
    (output_dir / f"validation_v4_report{suffix}.txt").write_text(
        format_v4_report(v4, tag or "final"), encoding="utf-8"
    )
    if config.evaluation.save_predictions and save_preds:
        save_raw_predictions(output_dir / f"validation_predictions{suffix}.jsonl", predictions)
    LOGGER.info(
        "Validation recall threshold %.3f: macro-F1@0.5=%.4f, cardinality MAE=%.4f; "
        "count-aware threshold %.3f: EtF1=%.4f, count accuracy=%.4f",
        best_threshold,
        best_metrics["tiou"]["0.50"]["macro_f1"],
        best_metrics["cardinality_mae"],
        best_count_aware_threshold,
        best_count_aware_metrics["effective_temporal_f1"],
        best_count_aware_metrics["count_accuracy"],
    )
    return result


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    config = load_config(args.config)
    apply_overrides(config, args)
    output_dir = Path(config.training.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(
        output_dir / "console.log",
        mode="a" if args.resume else "w",
        encoding="utf-8",
    )
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    )
    logging.getLogger().addHandler(file_handler)
    write_json(output_dir / "resolved_config.json", config.to_dict())
    write_json(output_dir / "environment.json", capture_environment())

    seed_everything(config.training.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if not torch.cuda.is_available():
        raise RuntimeError("This training configuration requires a CUDA GPU")
    if torch.cuda.device_count() != 1:
        # The single-node contract: exactly one visible GPU, always addressed as cuda:0.
        # CUDA_VISIBLE_DEVICES is set by the launcher; if it points at >1 device something is
        # wrong with the environment and we must not silently train on the wrong card.
        raise RuntimeError(
            f"Expected exactly 1 visible CUDA device, found {torch.cuda.device_count()} "
            "(set CUDA_VISIBLE_DEVICES to a single GPU)"
        )
    device = torch.device("cuda", 0)
    gpu_uuid = None
    try:
        import subprocess
        gpu_uuid = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader",
             "--id=" + os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
            text=True,
        ).strip()
    except Exception:
        gpu_uuid = torch.cuda.get_device_name(0)

    # ---- host-memory budget + background sampler (single-node, cgroup-bounded) ----
    host_budget = HostMemoryBudget(
        working_fraction=getattr(config.data, "host_memory_working_fraction", 0.68),
        prefetch_fraction_of_working=getattr(config.data, "host_memory_prefetch_fraction", 0.25),
        high_water_fraction=getattr(config.data, "host_memory_high_water_fraction", 0.85),
        hard_water_fraction=getattr(config.data, "host_memory_hard_water_fraction", 0.92),
    )
    resource_report = host_budget.to_dict()
    resource_report["gpu"] = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_count": torch.cuda.device_count(),
        "uuid": gpu_uuid,
        "name": torch.cuda.get_device_name(0),
        "total_memory_gib": torch.cuda.get_device_properties(0).total_memory / GIB,
    }
    write_json(output_dir / "resource_report.json", resource_report)
    LOGGER.info(
        "Resource budget: cgroup limit %.1f GiB (source %s), working target %.1f GiB, "
        "prefetch budget %.1f GiB, high/hard water %.1f/%.1f GiB, CPUs eff=%s, GPU %s %.1f GiB",
        resource_report["effective_limit_gib"], resource_report["effective_limit_source"],
        resource_report["working_target_gib"], resource_report["prefetch_budget_gib"],
        resource_report["high_water_gib"], resource_report["hard_water_gib"],
        resource_report["cpu"]["effective_cpus"], gpu_uuid,
        resource_report["gpu"]["total_memory_gib"],
    )
    mem_sampler = MemorySampler(
        output_dir / "memory_samples.jsonl",
        host_budget,
        interval=float(getattr(config.data, "host_memory_sample_seconds", 15.0)),
        torch_module=torch,
    )

    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_5 import modeling_qwen3_5

    tokenizer = AutoTokenizer.from_pretrained(
        config.model.pretrained_path, local_files_only=True
    )
    backbone_config = AutoConfig.from_pretrained(
        config.model.pretrained_path, local_files_only=True
    )
    moment_token_start = len(tokenizer)
    embedding_rows = int(backbone_config.text_config.vocab_size)
    if moment_token_start + config.model.num_slots > embedding_rows:
        raise RuntimeError(
            f"Need {config.model.num_slots} reserved token IDs after {moment_token_start}, "
            f"but embedding table has only {embedding_rows} rows"
        )
    LOGGER.info(
        "Moment IDs %d..%d; Qwen fast linear-attention path=%s",
        moment_token_start,
        moment_token_start + config.model.num_slots - 1,
        modeling_qwen3_5.is_fast_path_available,
    )

    batch_dispatch = False
    prefetch_bytes: int | None = None
    if config.data.spatial_cache_root:
        dataset_class = UnpooledSpatialCacheDataset
        # The host LRU cap is a budget for the WHOLE process tree and must be divided among the
        # readers that exist, not handed to each of them in full.  With num_workers=0 there is
        # exactly one reader in one process.
        lru_shares = max(config.data.num_workers, 1)
        collator = UnpooledSpatialCacheCollator(
            tokenizer.pad_token_id,
            config.model.num_slots,
            cache_root=config.data.spatial_cache_root,
            read_threads=config.data.spatial_cache_read_threads,
            lru_capacity_bytes=int(
                config.data.spatial_cache_host_lru_gib * (2 ** 30) / lru_shares
            ),
            materialize=bool(config.data.spatial_cache_materialize),
            slice_threshold_bytes=int(config.data.spatial_cache_slice_threshold_mib) * (2 ** 20),
        )
        batch_dispatch = True
        if config.data.spatial_cache_prefetch_gib > 0:
            prefetch_bytes = int(config.data.spatial_cache_prefetch_gib * GIB)
            prefetch_basis = "config.data.spatial_cache_prefetch_gib"
        else:
            prefetch_bytes = host_budget.prefetch_budget_bytes
            prefetch_basis = (
                f"{host_budget.working_fraction:.2f} x effective cgroup limit "
                f"({host_budget.effective_limit_bytes / GIB:.1f} GiB) x "
                f"{config.data.host_memory_prefetch_fraction:.2f}"
            )
        LOGGER.info(
            "Using RAW UNPOOLED [T,S,1024] bfloat16 vision tokens from %s "
            "(trainable spatial attention pooler, K=%d, workers=%d, read_threads=%d, "
            "host_lru=%.1f GiB, materialize=%s)",
            config.data.spatial_cache_root,
            config.model.spatial_pooler_num_queries,
            config.data.num_workers,
            config.data.spatial_cache_read_threads,
            config.data.spatial_cache_host_lru_gib,
            config.data.spatial_cache_materialize,
        )
        LOGGER.info(
            "Bounded prefetch: <= %.2f GiB raw bytes AND <= %d batches in flight (basis: %s)",
            prefetch_bytes / GIB,
            config.data.spatial_cache_prefetch_batches,
            prefetch_basis,
        )
    elif config.data.video_feature_dir:
        dataset_class = SoccerCachedFeatureDataset
        collator = SoccerCachedFeatureCollator(
            tokenizer.pad_token_id, config.model.num_slots
        )
        LOGGER.info(
            "Using frozen cached Qwen video features from %s",
            config.data.video_feature_dir,
        )
    else:
        dataset_class = OMTGVideoGroundingDataset
        collator = VideoGroundingCollator(
            tokenizer.pad_token_id, config.model.num_slots
        )

    train_dataset = dataset_class(
        config.data.train_annotations,
        config.data,
        config.model.pretrained_path,
        moment_token_start,
        config.model.num_slots,
        training=True,
        sampling_seed=config.training.seed,
    )
    val_dataset = dataset_class(
        config.data.val_annotations,
        config.data,
        config.model.pretrained_path,
        moment_token_start,
        config.model.num_slots,
        training=False,
        sampling_seed=config.training.seed + 1,
    )
    train_lengths = None
    if getattr(config.data, "group_by_length", False) and hasattr(train_dataset, "records"):
        train_lengths = [float(r.get("video_duration", 0.0)) for r in train_dataset.records]
    train_loader = make_loader(
        train_dataset,
        collator,
        config.training.batch_size,
        shuffle=True,
        drop_last=config.training.drop_last,
        num_workers=config.data.num_workers,
        prefetch_factor=config.data.prefetch_factor,
        seed=config.training.seed,
        lengths=train_lengths,
        group_by_length=getattr(config.data, "group_by_length", False),
        batch_dispatch=batch_dispatch,
        pin_memory=getattr(config.data, "spatial_cache_pin_memory", None)
        if batch_dispatch else None,
        max_inflight_bytes=prefetch_bytes,
        max_inflight_batches=int(getattr(config.data, "spatial_cache_prefetch_batches", 3)),
    )
    val_loader = make_loader(
        val_dataset,
        collator,
        config.training.eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=config.data.num_workers,
        prefetch_factor=config.data.prefetch_factor,
        seed=config.training.seed + 1,
        batch_dispatch=batch_dispatch,
        pin_memory=getattr(config.data, "spatial_cache_pin_memory", None)
        if batch_dispatch else None,
    )

    model = Qwen35MomentGrounder(config.model).to(device)
    initialization_report = None
    if args.resume:
        if config.training.initialize_from is not None:
            LOGGER.info(
                "Ignoring training.initialize_from=%s because --resume was supplied",
                config.training.initialize_from,
            )
    elif config.training.initialize_from is not None:
        initialization_report = load_checkpoint_with_moment_expansion(
            config.training.initialize_from,
            model,
            map_location="cpu",
        )
        if config.training.reset_presence_head_on_initialize:
            model.reset_presence_head_parameters()
            reset_parameter_names = sorted(
                name
                for name, _ in model.named_parameters()
                if name.startswith("presence_head.")
            )
            initialization_report["presence_head_reset"] = {
                "enabled": True,
                "parameter_names": reset_parameter_names,
                "parameter_count": len(reset_parameter_names),
                "initial_probability": float(
                    config.model.initial_presence_probability
                ),
                "timing": "after_checkpoint_load_before_optimizer_creation",
            }
            LOGGER.info(
                "Reset complete presence head after checkpoint initialization: %s",
                initialization_report["presence_head_reset"],
            )
        else:
            initialization_report["presence_head_reset"] = {"enabled": False}
        if config.training.reset_interval_output_on_initialize:
            model.reset_interval_output_parameters()
            initialization_report["interval_output_reset"] = {
                "enabled": True,
                "parameter_names": [
                    "interval_head.output.weight",
                    "interval_head.output.bias",
                ],
                "decode_mode": config.model.interval_decode_mode,
                "timing": "after_checkpoint_load_before_optimizer_creation",
            }
            LOGGER.info(
                "Reset interval output projection for decode_mode=%s",
                config.model.interval_decode_mode,
            )
        else:
            initialization_report["interval_output_reset"] = {"enabled": False}
        write_json(output_dir / "initialization_report.json", initialization_report)
        LOGGER.info(
            "Initialized model from weights-only checkpoint: %s",
            initialization_report,
        )
    criterion = HungarianIntervalCriterion(config.loss).to(device)
    parameter_summary = model.parameter_summary()
    write_json(output_dir / "parameter_summary.json", parameter_summary)
    LOGGER.info("Parameter summary: %s", parameter_summary)

    batches_per_epoch = train_loader.batch_sampler.batches_per_epoch
    if batches_per_epoch < 1:
        raise ValueError(
            "Training loader has zero batches; increase train_limit or reduce batch_size"
        )
    total_micro_batches = math.ceil(
        batches_per_epoch * config.training.epochs
    )
    accumulation = config.training.gradient_accumulation_steps
    if getattr(config.training, "flush_accumulation_at_epoch_end", True):
        # Each epoch is flushed to a clean update boundary (see train_loop), so it contributes
        # exactly ceil(batches_per_epoch / GA) updates.  Summing per-epoch keeps the scheduler
        # total equal to the number of optimizer.step() calls that will actually happen, so the
        # cosine decays to exactly 0 at the end instead of stopping short or overshooting.
        updates_per_epoch = math.ceil(batches_per_epoch / accumulation)
        planned_steps = updates_per_epoch * int(math.ceil(config.training.epochs))
    else:
        planned_steps = math.ceil(total_micro_batches / accumulation)
    if config.training.max_steps is not None:
        planned_steps = min(planned_steps, config.training.max_steps)

    # Backbone freezing, applied BEFORE make_optimizer so the frozen parameters never get an
    # AdamW state entry (make_optimizer skips requires_grad=False params). Doing it here rather
    # than in ModelConfig/model.py keeps the checkpoint's stored `model` block field-identical
    # to the frozen eval snapshots -- evaluate_soccer_gmr.py:158 compares them for exact
    # equality and raises on any extra key.
    if getattr(config.training, "freeze_backbone", False):
        frozen = trainable = 0
        for name, parameter in model.named_parameters():
            if name.startswith("backbone."):
                parameter.requires_grad = False
                frozen += parameter.numel()
            elif parameter.requires_grad:
                trainable += parameter.numel()
        model.backbone.eval()
        LOGGER.info(
            "freeze_backbone: froze %d backbone params, %d remain trainable "
            "(heads + moment_tokens + temporal_anchor_binding)", frozen, trainable,
        )

    optimizer = make_optimizer(model, config)
    scheduler = make_scheduler(
        optimizer, max(planned_steps, 1), config.training
    )
    start_step = 0
    start_micro_batches = 0
    if args.resume:
        checkpoint = load_checkpoint(
            args.resume,
            model,
            optimizer,
            scheduler,
            map_location="cpu",
            restore_random_state=True,
        )
        if "optimizer" not in checkpoint or "scheduler" not in checkpoint:
            raise ValueError(
                "--resume requires a checkpoint saved with training.save_optimizer=true; "
                "this checkpoint is weights-only."
            )
        start_step = int(checkpoint.get("step", 0))
        start_micro_batches = int(
            checkpoint.get(
                "micro_batches_seen",
                start_step * config.training.gradient_accumulation_steps,
            )
        )
        LOGGER.info("Resumed %s at step %d", args.resume, start_step)

    progress_state = {
        "step": start_step,
        "epoch": start_micro_batches / max(len(train_loader), 1),
        "micro_batches_seen": start_micro_batches,
    }
    # K and the full pooler geometry travel in EVERY checkpoint so the eval driver can rebuild
    # the model and hard-verify it (K match, pooler weights present) without guessing.
    extra_checkpoint_state: dict = {}
    if model.spatial_pooler is not None:
        extra_checkpoint_state = {
            "spatial_pooler_num_queries": int(model.spatial_pooler.num_queries),
            "spatial_pooler_config": model.spatial_pooler.config_dict(),
        }

    def _emergency_state(micro_seen: int) -> dict:
        return {**extra_checkpoint_state, "micro_batches_seen": micro_seen}

    mem_sampler.start()
    LOGGER.info("Started host-memory sampler -> %s (every %.1fs)",
                mem_sampler.path, mem_sampler.interval)
    try:
        final_step, final_epoch, train_summary = train_loop(
            model,
            criterion,
            train_loader,
            optimizer,
            scheduler,
            config,
            device,
            output_dir,
            start_step=start_step,
            start_micro_batches=start_micro_batches,
            save_periodic_checkpoints=not args.skip_checkpoint,
            progress_state=progress_state,
            mem_sampler=mem_sampler,
            extra_checkpoint_state=extra_checkpoint_state,
        )
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted; writing emergency checkpoint")
        if not args.skip_checkpoint:
            save_checkpoint(
                output_dir / "checkpoint_interrupted.pt",
                model,
                progress_state["step"],
                progress_state["epoch"],
                config.to_dict(),
                optimizer if config.training.save_optimizer else None,
                scheduler if config.training.save_optimizer else None,
                extra_state=_emergency_state(progress_state["micro_batches_seen"]),
            )
        raise
    except BaseException as error:
        classification = classify_exception(error)
        LOGGER.error("Training aborted (%s): %s", classification, error)
        write_json(output_dir / "train_error.json", {
            "classification": classification,
            "error": f"{type(error).__name__}: {error}",
            "step": progress_state.get("step"),
            "micro_batches_seen": progress_state.get("micro_batches_seen"),
            "memory": mem_sampler.summary(),
        })
        if not args.skip_checkpoint:
            try:
                save_checkpoint(
                    output_dir / "checkpoint_aborted.pt", model,
                    progress_state["step"], progress_state["epoch"], config.to_dict(),
                    optimizer if config.training.save_optimizer else None,
                    scheduler if config.training.save_optimizer else None,
                    extra_state=_emergency_state(progress_state["micro_batches_seen"]),
                )
            except Exception as save_error:
                LOGGER.error("Could not save abort checkpoint: %s", save_error)
        raise
    finally:
        mem_sampler.stop()
        write_json(output_dir / "memory_summary.json", mem_sampler.summary())

    if not args.skip_checkpoint:
        save_checkpoint(
            output_dir / "checkpoint_final.pt",
            model,
            final_step,
            final_epoch,
            config.to_dict(),
            optimizer if config.training.save_optimizer else None,
            scheduler if config.training.save_optimizer else None,
            extra_state=_emergency_state(train_summary["micro_batches_seen"]),
        )
        LOGGER.info("Saved final model checkpoint")

    evaluation_result = None
    if not args.skip_eval:
        # Full val evaluation per epoch: epoch<E loads weights from the epoch checkpoint; epoch==E uses the final model in memory.
        total_epochs = int(math.ceil(config.training.epochs))
        for ep in range(1, total_epochs + 1):
            if ep < total_epochs:
                ep_ckpt = output_dir / f"checkpoint_epoch{ep}.pt"
                if not ep_ckpt.is_file():
                    continue
                state = torch.load(str(ep_ckpt), map_location="cpu", weights_only=False)
                model.load_state_dict(state["model"], strict=True)
                model.to(device)
                run_evaluation(
                    model, criterion, val_loader, config, device, output_dir,
                    tag=f"epoch{ep}", save_preds=False,
                )
            else:
                # Explicitly load the last epoch's checkpoint -- important: the loop above has loaded the epoch1/.../E-1
                # weights into memory, so using the in-memory model here would wrongly evaluate epoch E-1 (bug).
                ep_ckpt = output_dir / f"checkpoint_epoch{ep}.pt"
                if ep_ckpt.is_file():
                    state = torch.load(str(ep_ckpt), map_location="cpu", weights_only=False)
                    model.load_state_dict(state["model"], strict=True)
                    model.to(device)
                evaluation_result = run_evaluation(
                    model, criterion, val_loader, config, device, output_dir,
                    tag=f"epoch{ep}", save_preds=True,
                )
                # canonical final metrics file (= the last epoch)
                write_json(output_dir / "validation_metrics.json", evaluation_result)
    write_json(
        output_dir / "run_summary.json",
        {
            "experiment_name": config.experiment_name,
            "training": train_summary,
            "parameter_summary": parameter_summary,
            "initialization": initialization_report,
            "evaluation_completed": evaluation_result is not None,
        },
    )


if __name__ == "__main__":
    main()
