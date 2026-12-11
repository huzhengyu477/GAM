"""Dataset/collator pairing the original annotations with raw ``[T, S, 1024]`` BF16 vision tokens.

Replaces ``SoccerCachedFeatureDataset``, which read the legacy spatially-averaged ``[T, 1024]``
npz farm.  Differences that matter:

* the tensor stays **bfloat16** end to end -- the old loader's ``astype(np.float32)`` would
  double both the shared-memory traffic and the host->device copy for a ~122 MiB/record tensor;
* ``T`` and ``S`` come from the frozen cache metadata, never recomputed from ``video_duration``,
  and ``S`` is variable per video (never assumed 84 or square);
* the collator returns the visual tensors **ragged** (a list) -- a padded
  ``[B, Tmax, Smax, 1024]`` raw-token tensor is never materialised.  Only the small pooled
  ``[T, K, 1024]`` output is padded, inside the model;
* reads happen in the *collator*, not ``__getitem__``.  That places one whole microbatch in one
  worker, which is what makes the two optimisations below possible.

Two I/O properties, both statistically neutral (they change no sample, no ordering, no batch
composition -- only how many times the same bytes are fetched):

1. **Intra-microbatch object dedup.**  395,689 records reference 179,651 distinct objects, and
   the reference sampler groups by ``video_duration``, so queries over the same video land in
   the same microbatch.  Reading each distinct object once per microbatch cuts the per-epoch
   read from 46.19 TiB to ~25.7 TiB at microbatch 8 (measured by simulation over the real
   sampler; see reports/verification.md).  A persistent cross-batch LRU was measured to add
   ~0.03% on top, because the sampler shuffles batch order -- so it is available via
   ``spatial_cache_host_lru_gib`` but defaults to 0.
2. **Threaded reads inside the microbatch.**  One worker owning a whole microbatch would
   otherwise serialise its reads at single-stream speed (~830 MB/s measured).  A small thread
   pool per worker restores parallelism; ``num_workers * read_threads`` should land near the
   measured CPFS concurrency sweet spot (16-32 readers, ~6.2 GB/s aggregate).
"""
from __future__ import annotations

import collections
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from torch.utils.data import Dataset

from .config import DataConfig
from .data import load_jsonl


class BF16UnpooledObjectReader:
    """Reads one ``[T, S, 1024]`` bfloat16 tensor out of its shard.

    Deliberately independent of the cache project's shared ``vtg.reader.BF16CacheReader``
    (which we must not modify and which parses the 157 MB ``object_index.jsonl`` per instance).
    Byte-equality against that reader is asserted by the verification suite.

    Materialisation, and why it is the default
    ------------------------------------------
    ``safe_open(...).get_tensor()`` hands back an **mmap-backed** tensor: measured, an 877 MiB
    object returns in 0.033 s and costs +0.4 MiB RSS, because nothing has been read yet.  The
    bytes arrive only when someone touches the pages.  Leaving that to the host->device copy
    measured **1.0-1.3 GB/s**, because the page faults serialise on the single copying thread.
    Faulting them in on the reader thread instead measured **2.2-3.0 GB/s with 8-16 threads**
    (4.2-5.0 GB/s in isolation) and leaves a host->device copy from resident memory that runs at
    **8.5-9.4 GB/s**.  So ``materialize=True`` moves the expensive, parallelisable half off the
    critical path -- and it also makes the byte budget in :mod:`vtg.prefetch` mean something,
    since an un-materialised mmap would be charged bytes it has not yet consumed.

    Oversized objects are filled through ``get_slice`` in time-major chunks rather than
    ``get_tensor().clone()``.  ``clone()`` transiently holds *two* copies (2.5 GiB for the
    1281 MiB maximum object); the sliced path holds one destination plus one chunk.  The two are
    byte-identical (asserted in the verification suite); slicing is ~30% slower per object, so
    it is used only above ``slice_threshold_bytes``.
    """

    def __init__(
        self,
        cache_root: str | Path,
        lru_capacity_bytes: int = 0,
        materialize: bool = True,
        slice_threshold_bytes: int = 256 * 1024 * 1024,
        slice_time_chunk: int = 256,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.lru_capacity_bytes = int(lru_capacity_bytes)
        self.materialize = bool(materialize)
        self.slice_threshold_bytes = int(slice_threshold_bytes)
        self.slice_time_chunk = max(1, int(slice_time_chunk))
        self._lru: collections.OrderedDict[str, torch.Tensor] = collections.OrderedDict()
        self._lru_bytes = 0
        # The reader is shared by every reader thread of the process, so both the LRU and the
        # counters need a lock.  Without one the LRU byte accounting drifts and can exceed its
        # cap, which is the one thing it exists to enforce.
        self._lock = threading.Lock()
        self.stats = {
            "reads": 0,
            "read_bytes": 0,
            "lru_hits": 0,
            "lru_misses": 0,
            "sliced_reads": 0,
            "read_seconds": 0.0,
        }

    def _fill_sliced(self, handle, object_id: str, expect_t: int, expect_s: int) -> torch.Tensor:
        """Read via ``get_slice`` into a preallocated destination, bounding transient bytes."""
        slice_view = handle.get_slice(object_id)
        shape = list(slice_view.get_shape())
        if len(shape) != 3 or shape[2] != 1024:
            raise RuntimeError(
                f"{object_id[:16]}: expected [T, S, 1024], got {shape}"
            )
        if int(shape[0]) != int(expect_t) or int(shape[1]) != int(expect_s):
            raise RuntimeError(
                f"{object_id[:16]}: cache metadata says [{expect_t}, {expect_s}, 1024] "
                f"but object is {shape}"
            )
        destination = torch.empty((int(shape[0]), int(shape[1]), 1024), dtype=torch.bfloat16)
        for start in range(0, int(shape[0]), self.slice_time_chunk):
            stop = min(start + self.slice_time_chunk, int(shape[0]))
            piece = slice_view[start:stop]
            if piece.dtype != torch.bfloat16:
                raise RuntimeError(
                    f"{object_id[:16]}: expected bfloat16 slice, got {piece.dtype}"
                )
            destination[start:stop] = piece
        return destination

    def read(self, object_id: str, shard_rel: str,
             expect_t: int, expect_s: int) -> torch.Tensor:
        if self.lru_capacity_bytes > 0:
            with self._lock:
                cached = self._lru.get(object_id)
                if cached is not None:
                    self._lru.move_to_end(object_id)
                    self.stats["lru_hits"] += 1
                    return cached
                self.stats["lru_misses"] += 1

        expected_bytes = int(expect_t) * int(expect_s) * 1024 * 2
        path = self.cache_root / shard_rel
        started = time.time()
        sliced = False
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if self.materialize and expected_bytes > self.slice_threshold_bytes:
                tensor = self._fill_sliced(handle, object_id, expect_t, expect_s)
                sliced = True
            else:
                tensor = handle.get_tensor(object_id)
                if tensor.dtype != torch.bfloat16:
                    raise RuntimeError(
                        f"{object_id[:16]} in {shard_rel}: expected bfloat16, "
                        f"got {tensor.dtype}"
                    )
                if tensor.ndim != 3 or tensor.shape[2] != 1024:
                    raise RuntimeError(
                        f"{object_id[:16]} in {shard_rel}: expected [T, S, 1024], "
                        f"got {tuple(tensor.shape)}"
                    )
                if (
                    int(tensor.shape[0]) != int(expect_t)
                    or int(tensor.shape[1]) != int(expect_s)
                ):
                    raise RuntimeError(
                        f"{object_id[:16]} in {shard_rel}: cache metadata says "
                        f"[{expect_t}, {expect_s}, 1024] but tensor is {tuple(tensor.shape)}"
                    )
                if self.materialize:
                    # Fault the pages in here, on this reader thread, in parallel with the
                    # other readers -- not later on the host->device path.
                    tensor = tensor.clone()
        if tensor.dtype != torch.bfloat16 or tensor.shape[2] != 1024:
            raise RuntimeError(
                f"{object_id[:16]} in {shard_rel}: bad materialised tensor "
                f"{tuple(tensor.shape)} {tensor.dtype}"
            )
        # The copied BF16 tensor owns its memory now. Keep this one-epoch scan
        # from filling the container's RAM with a second, filesystem-cache copy.
        # DONTNEED is scoped to this shard; it never changes file contents or
        # global cache settings, and mapped pages still in use remain valid.
        if self.materialize and os.environ.get("VTG_CACHE_EVICT_AFTER_READ", "0") == "1":
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        elapsed = time.time() - started

        with self._lock:
            self.stats["reads"] += 1
            self.stats["read_bytes"] += expected_bytes
            self.stats["read_seconds"] += elapsed
            if sliced:
                self.stats["sliced_reads"] += 1
            if self.lru_capacity_bytes > 0 and expected_bytes <= self.lru_capacity_bytes:
                self._lru[object_id] = tensor
                self._lru_bytes += expected_bytes
                while self._lru_bytes > self.lru_capacity_bytes and self._lru:
                    _, evicted = self._lru.popitem(last=False)
                    self._lru_bytes -= evicted.numel() * 2
        return tensor


class UnpooledSpatialCacheDataset(Dataset):
    """Original annotation records + a locator for their frozen ``[T, S, 1024]`` visual object.

    ``__getitem__`` intentionally does **no** tensor I/O; it returns the text encoding, the
    supervision targets and the cache locator.  The collator performs the reads.
    """

    def __init__(
        self,
        annotations: str | Path,
        data_config: DataConfig,
        pretrained_path: str,
        moment_token_start: int,
        num_slots: int,
        training: bool,
        sampling_seed: int = 0,
    ) -> None:
        del sampling_seed  # visual features are frozen; no per-epoch resampling exists
        self.annotations = str(annotations)
        self.data_config = data_config
        self.pretrained_path = pretrained_path
        self.moment_token_start = int(moment_token_start)
        self.num_slots = int(num_slots)
        self.training = bool(training)

        limit = data_config.train_limit if training else data_config.val_limit
        self.records = load_jsonl(annotations, limit=limit)

        mapping_path = (
            data_config.spatial_cache_mapping_train if training
            else data_config.spatial_cache_mapping_val
        )
        if not mapping_path:
            raise ValueError(
                "unpooled spatial cache dataset requires "
                f"data.spatial_cache_mapping_{'train' if training else 'val'}"
            )
        self.cache_root = str(data_config.spatial_cache_root)
        if not self.cache_root:
            raise ValueError("unpooled spatial cache dataset requires data.spatial_cache_root")

        with np.load(str(mapping_path) + ".npz", allow_pickle=False) as blob:
            map_sample_id = blob["sample_id"]
            self._map_object_id = blob["object_id"]
            self._map_shard_index = blob["shard_index"]
            self._map_shards = [str(s) for s in blob["shards"].tolist()]
            self._map_T = blob["T"]
            self._map_S = blob["S"]
            self._map_h = blob["spatial_h"]
            self._map_w = blob["spatial_w"]
        with open(str(mapping_path) + ".json", encoding="utf-8") as handle:
            self.mapping_sidecar = json.load(handle)

        # The join key is sample_id, so the mapping stays valid under --train-limit and under
        # any record ordering.  Every record must resolve: a missing one is a hard error, never
        # a silent skip and never a fall back to the old mean features.
        row_by_sample_id = {
            sid.decode(): row for row, sid in enumerate(map_sample_id.tolist())
        }
        rows: list[int] = []
        unresolved: list[str] = []
        seen: set[str] = set()
        for record in self.records:
            sid = str(record["sample_id"])
            if sid in seen:
                raise ValueError(f"Duplicate sample_id: {sid}")
            seen.add(sid)
            moments = int(record.get("num_moments", len(record["intervals_sec"])))
            if moments != len(record["intervals_sec"]) or not 0 <= moments <= self.num_slots:
                raise ValueError(f"{sid} has invalid num_moments={moments}")
            row = row_by_sample_id.get(sid)
            if row is None:
                unresolved.append(sid)
            else:
                rows.append(row)
        if unresolved:
            raise RuntimeError(
                f"{len(unresolved)} of {len(self.records)} annotation records have no entry in "
                f"{mapping_path}.npz (first 5: {unresolved[:5]}). Rebuild the mapping with "
                "tools/build_cache_mapping.py; do NOT skip records."
            )
        self._rows = np.asarray(rows, dtype=np.int64)
        if self.mapping_sidecar.get("annotation_path") and os.path.realpath(
            self.mapping_sidecar["annotation_path"]
        ) != os.path.realpath(self.annotations):
            raise RuntimeError(
                "mapping artifact was built for "
                f"{self.mapping_sidecar['annotation_path']} but this dataset loads "
                f"{self.annotations}"
            )

        self._tokenizer = None

    def __len__(self) -> int:
        return len(self.records)

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.pretrained_path, local_files_only=True
            )
        return self._tokenizer

    def locator(self, index: int) -> dict[str, Any]:
        row = int(self._rows[int(index)])
        return {
            "object_id": self._map_object_id[row].decode(),
            "shard_rel": self._map_shards[int(self._map_shard_index[row])],
            "T": int(self._map_T[row]),
            "S": int(self._map_S[row]),
            "spatial_h": int(self._map_h[row]),
            "spatial_w": int(self._map_w[row]),
        }

    def temporal_lengths(self) -> list[int]:
        """Authoritative ``T`` per record, straight from the cache metadata."""
        return [int(self._map_T[int(row)]) for row in self._rows]

    @staticmethod
    def _unwrap_index(index) -> int:
        """The EpochBatchSampler yields ``(epoch, idx)`` tuples (``__getitem__`` unwraps them);
        the byte-cost and build paths see the same raw index and must unwrap identically."""
        if isinstance(index, tuple):
            _, index = index
        return int(index)

    def object_bytes(self, index) -> int:
        """Raw bytes of one record's visual object: ``T * S * 1024 * 2`` (bfloat16)."""
        row = int(self._rows[self._unwrap_index(index)])
        return int(self._map_T[row]) * int(self._map_S[row]) * 1024 * 2

    def batch_cost_bytes(self, indices: list) -> int:
        """Raw bytes a microbatch will read, counting each DISTINCT object exactly once.

        This is the admission cost for the bounded prefetch queue.  It is exact and available
        *before* any read starts, which is the whole point: the queue must be able to refuse a
        batch in advance, because noticing the overrun once the bytes are resident is useless.
        Records sharing an object are read once (the collator dedups by ``object_id``), so
        summing per-record sizes would overstate the cost by the dedup factor.
        """
        seen: set[bytes] = set()
        total = 0
        for index in indices:
            row = int(self._rows[self._unwrap_index(index)])
            object_id = self._map_object_id[row]
            key = object_id.tobytes() if hasattr(object_id, "tobytes") else bytes(object_id)
            if key in seen:
                continue
            seen.add(key)
            total += int(self._map_T[row]) * int(self._map_S[row]) * 1024 * 2
        return total

    def build_batch(self, indices: list, collator) -> dict[str, Any]:
        """``[sample index] -> collated batch``.  Runs on a prefetch worker thread.
        Indices are passed to ``__getitem__`` verbatim (it accepts the sampler's tuples)."""
        return collator([self[index] for index in indices])

    def __getitem__(self, index: int | tuple[int, int]) -> dict[str, Any]:
        if isinstance(index, tuple):
            _, index = index
        index = int(index)
        record = self.records[index]
        tokenizer = self._get_tokenizer()
        encoded = tokenizer(
            str(record["query"]),
            add_special_tokens=True,
            truncation=True,
            max_length=self.data_config.max_query_tokens,
            return_tensors="pt",
        )
        query_ids = encoded["input_ids"].squeeze(0)
        moment_ids = torch.arange(
            self.moment_token_start,
            self.moment_token_start + self.num_slots,
            dtype=torch.long,
        )
        input_ids = torch.cat((query_ids, moment_ids), dim=0)
        attention_mask = torch.ones_like(input_ids)
        moment_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        moment_mask[-self.num_slots:] = True

        duration = float(record["video_duration"])
        targets = (
            torch.tensor(record["intervals_sec"], dtype=torch.float32).reshape(-1, 2)
            / duration
        ).clamp(0.0, 1.0)

        locator = self.locator(index)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "moment_mask": moment_mask,
            "cache_locator": locator,
            "targets": targets,
            "duration": duration,
            "sample_id": record["sample_id"],
            "qid": int(record.get("qid", index)),
            "video_id": record["video_id"],
            "video_relpath": locator["shard_rel"],
            "video_path": f"{locator['shard_rel']}#{locator['object_id']}",
            "query": record["query"],
            "source": record.get("source", "unknown"),
            "source_split": record.get("source_split", "unknown"),
            "annotation_scope": record.get("annotation_scope", "complete_set"),
            "quality_flags": record.get("quality_flags", []),
            "frame_indices": [],
            "decoder_fps": 0.0,
        }


class UnpooledSpatialCacheCollator:
    """Builds a microbatch, reading each distinct visual object exactly once.

    Runs inside a DataLoader worker (the loader uses ``batch_sampler``, so one worker owns a
    whole microbatch).  Emits the visual tensors as a ragged list of the *distinct* objects
    plus an index map, so shared objects cross the worker->main IPC boundary once and are
    pooled once.
    """

    def __init__(
        self,
        pad_token_id: int,
        num_slots: int,
        cache_root: str,
        read_threads: int = 4,
        lru_capacity_bytes: int = 0,
        materialize: bool = True,
        slice_threshold_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.num_slots = int(num_slots)
        self.cache_root = str(cache_root)
        self.read_threads = int(read_threads)
        self.lru_capacity_bytes = int(lru_capacity_bytes)
        self.materialize = bool(materialize)
        self.slice_threshold_bytes = int(slice_threshold_bytes)
        self._reader: BF16UnpooledObjectReader | None = None
        self._pool: ThreadPoolExecutor | None = None
        # One collator instance is shared by every prefetch build thread, so the lazy
        # reader/pool construction has to be serialised or two threads race to create two
        # readers (and two independent, each-full-sized LRUs).
        self._init_lock = threading.Lock()

    def _get_reader(self) -> BF16UnpooledObjectReader:
        if self._reader is None:
            with self._init_lock:
                if self._reader is None:
                    self._reader = BF16UnpooledObjectReader(
                        self.cache_root,
                        lru_capacity_bytes=self.lru_capacity_bytes,
                        materialize=self.materialize,
                        slice_threshold_bytes=self.slice_threshold_bytes,
                    )
        return self._reader

    def _get_pool(self) -> ThreadPoolExecutor | None:
        if self.read_threads <= 1:
            return None
        if self._pool is None:
            with self._init_lock:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(
                        max_workers=self.read_threads, thread_name_prefix="cache-read"
                    )
        return self._pool

    def reader_stats(self) -> dict[str, Any]:
        reader = self._reader
        if reader is None:
            return {}
        with reader._lock:  # noqa: SLF001 -- same module, deliberate
            return dict(reader.stats)

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        batch_size = len(examples)
        max_text_length = max(example["input_ids"].numel() for example in examples)

        input_ids = torch.full(
            (batch_size, max_text_length), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, max_text_length), dtype=torch.long)
        moment_mask = torch.zeros((batch_size, max_text_length), dtype=torch.bool)
        for position, example in enumerate(examples):
            length = example["input_ids"].numel()
            start = max_text_length - length
            input_ids[position, start:] = example["input_ids"]
            attention_mask[position, start:] = example["attention_mask"]
            moment_mask[position, start:] = example["moment_mask"]
        if not torch.all(moment_mask.sum(dim=1) == self.num_slots):
            raise RuntimeError("Every sample must contain exactly num_slots moment tokens")

        # ---- distinct visual objects of this microbatch, in first-appearance order
        slot_of_object: dict[str, int] = {}
        distinct: list[dict[str, Any]] = []
        index_map: list[int] = []
        for example in examples:
            locator = example["cache_locator"]
            oid = locator["object_id"]
            slot = slot_of_object.get(oid)
            if slot is None:
                slot = len(distinct)
                slot_of_object[oid] = slot
                distinct.append(locator)
            index_map.append(slot)

        reader = self._get_reader()

        def load(locator: dict[str, Any]) -> torch.Tensor:
            return reader.read(
                locator["object_id"], locator["shard_rel"],
                locator["T"], locator["S"],
            )

        pool = self._get_pool()
        if pool is None or len(distinct) == 1:
            tensors = [load(locator) for locator in distinct]
        else:
            tensors = list(pool.map(load, distinct))

        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "moment_mask": moment_mask,
            # ragged: the DISTINCT [T_u, S_u, 1024] bfloat16 objects of this microbatch
            "spatial_video_tokens": tensors,
            # [B] record -> slot in spatial_video_tokens
            "spatial_video_index": torch.tensor(index_map, dtype=torch.long),
            # real S per distinct object (row-major spatial_h * spatial_w)
            "spatial_video_lengths": torch.tensor(
                [locator["S"] for locator in distinct], dtype=torch.long
            ),
            "spatial_video_steps": torch.tensor(
                [locator["T"] for locator in distinct], dtype=torch.long
            ),
            "targets": [example["targets"] for example in examples],
            "durations": torch.tensor(
                [example["duration"] for example in examples], dtype=torch.float32
            ),
        }
        for key in (
            "sample_id", "qid", "video_id", "video_relpath", "video_path", "query",
            "source", "source_split", "annotation_scope", "quality_flags",
            "frame_indices", "decoder_fps",
        ):
            batch[key] = [example[key] for example in examples]
        batch["cache_locator"] = [example["cache_locator"] for example in examples]
        return batch
