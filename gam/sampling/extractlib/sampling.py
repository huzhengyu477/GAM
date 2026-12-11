"""Frozen adaptive512eq sampling and CPU preprocessing for cache extraction.

This module provides the source-matched frame/grid planning. It
reproduces the reference extractor's semantics exactly by *vendoring* that file
(``vendor/qwen35_adaptive512eq.py``, sha256 asserted against the
frozen original at import time) and calling its planning helpers rather than
re-deriving them:

* ``frame_count_for_duration`` / ``expected_tokens`` -- 0.5 s per temporal token,
  ``num_frames = 2 * T``.
* ``uniform_indices`` -- the ONE global sampling decision, ``np.linspace`` then
  ``round``.  Global indices are produced once for the whole row and only then
  sliced into chunks, so the sampled frames never depend on the chunk size.
* ``smart_resize_hw`` -- the byte-for-byte Qwen ``smart_resize``, giving the
  predicted ``(h_bar, w_bar)`` that every chunk's realised grid is asserted
  against.
* ``even_chunks`` -- even-sized contiguous spans, so each chunk holds a whole
  number of temporal patches.
* the ``shortest_edge`` / ``longest_edge`` processor contract of ``_forward_chunk``,
  including disabling the total-pixel minimum for partial chunks.

Two hard differences from the extractor, both deliberate:

1. ``T`` is NOT recomputed from the annotation duration.  It is taken from the
   manifest, which sources it from the authoritative cache shape / sidecar.  A
   handful of keys are off-by-one against ``ceil(duration/0.5)`` and the cache
   is what the baseline actually trained on.
2. The spatial mean of line 399 is NOT applied.  We keep the post-merger tokens
   as ``[tc, S, D]`` BF16; D is supplied by the selected native vision model.

Nothing here writes a feature tensor to disk, and nothing reads one.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import torch


# ---------------------------------------------------------------------------
# vendored reference extractor, integrity-checked
# ---------------------------------------------------------------------------
VENDORED_EXTRACTOR_SHA256 = "08f93e9e09b7dc6127b41c258d34d6d80b867ab7c21e4415fd4027e043b81c04"


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_reference_extractor():
    """Import the vendored copy after proving it matches the frozen original.

    Semantic equivalence with the historical cache is the whole point of this
    experiment, so a silently edited local copy is a correctness failure, not a
    convenience.  Only the packaged copy is read; no original-workspace dependency exists.
    """

    import importlib.util

    vendored = Path(__file__).resolve().parents[1] / "vendor" / "qwen35_adaptive512eq.py"
    if not vendored.is_file():
        raise FileNotFoundError(f"vendored reference extractor missing: {vendored}")
    local_digest = _sha256(vendored)
    if local_digest != VENDORED_EXTRACTOR_SHA256:
        raise RuntimeError(
            f"vendored extractor sha256 {local_digest} != pinned "
            f"{VENDORED_EXTRACTOR_SHA256}: refusing to run with unknown semantics"
        )
    specification = importlib.util.spec_from_file_location(
        "vtg_vendored_adaptive512eq", vendored
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


REFERENCE = _load_reference_extractor()

PIXELS_PER_FRAME = REFERENCE.PIXELS_PER_FRAME
SECONDS_PER_TOKEN = REFERENCE.SECONDS_PER_TOKEN
MIN_TOTAL_PIXELS = REFERENCE.MIN_TOTAL_PIXELS
TEMPORAL_PATCH_SIZE = REFERENCE.TEMPORAL_PATCH_SIZE
PATCH_SIZE = REFERENCE.PATCH_SIZE
SPATIAL_MERGE_SIZE = REFERENCE.SPATIAL_MERGE_SIZE
ALIGN = REFERENCE.ALIGN
CACHE_TAG = REFERENCE.CACHE_TAG

EXTRACTOR_CONTRACT = {
    "pixels_per_frame": PIXELS_PER_FRAME,
    "seconds_per_token": SECONDS_PER_TOKEN,
    "min_total_pixels": MIN_TOTAL_PIXELS,
    "temporal_patch_size": TEMPORAL_PATCH_SIZE,
    "patch_size": PATCH_SIZE,
    "spatial_merge_size": SPATIAL_MERGE_SIZE,
    "align": ALIGN,
    "cache_tag": CACHE_TAG,
    "vendored_extractor_sha256": VENDORED_EXTRACTOR_SHA256,
}


# ---------------------------------------------------------------------------
# sampling plan
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SamplingPlan:
    """Everything needed to decode one manifest row, decided once, globally."""

    video_feature_key: str
    source: str
    raw_realpath: str
    source_kind: str  # "video" | "frames"
    cached_T: int
    num_frames: int
    grid_h: int
    grid_w: int
    spatial_tokens: int
    resized_height: int
    resized_width: int
    native_height: int
    native_width: int
    native_total_frames: int
    native_fps: float
    frame_fps: float
    source_frame_start: int
    source_frame_end_exclusive: int
    global_indices: np.ndarray
    global_indices_sha256: str
    extractor_provenance_id: str
    resize_branch: str

    @property
    def expected_grid_hw(self) -> tuple[int, int]:
        return (self.grid_h, self.grid_w)

    def chunk_spans(self, max_frames_per_chunk: int) -> list[tuple[int, int]]:
        limit = self.num_frames if max_frames_per_chunk <= 0 else max_frames_per_chunk
        return REFERENCE.even_chunks(self.num_frames, limit)

    def raw_feature_bytes(self, hidden_size: int, itemsize: int = 2) -> int:
        return self.cached_T * self.spatial_tokens * hidden_size * itemsize


def indices_digest(indices: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(indices.astype(np.int64))
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def build_global_indices(
    source_frame_start: int,
    source_frame_end_exclusive: int,
    num_frames: int,
) -> np.ndarray:
    """The one global sampling decision, honouring an integer source window.

    For a full video the window is ``[0, native_total_frames)`` and this reduces
    to the reference ``uniform_indices(total_frames, num_frames)`` exactly.  For
    a clip row the window is the historical ``[grid_lo_frame, grid_hi_frame + 1)``
    taken from provenance -- never re-derived from float clip seconds.
    """

    span = int(source_frame_end_exclusive) - int(source_frame_start)
    if span < 1:
        raise ValueError(
            f"empty source frame window [{source_frame_start}, {source_frame_end_exclusive})"
        )
    relative = REFERENCE.uniform_indices(span, int(num_frames))
    return (relative + int(source_frame_start)).astype(np.int64)


def plan_from_manifest_row(row: dict[str, Any]) -> SamplingPlan:
    """Turn one ``raw_media_manifest_v1.jsonl`` row into a SamplingPlan."""

    cached_t = int(row["cached_T"])
    num_frames = cached_t * TEMPORAL_PATCH_SIZE
    if int(row.get("sampled_frames", num_frames)) != num_frames:
        raise ValueError(
            f"{row['video_feature_key']}: manifest sampled_frames "
            f"{row['sampled_frames']} != 2*cached_T {num_frames}"
        )
    grid_h = int(row["grid_h"])
    grid_w = int(row["grid_w"])
    if grid_h % SPATIAL_MERGE_SIZE or grid_w % SPATIAL_MERGE_SIZE:
        raise ValueError(
            f"{row['video_feature_key']}: grid {grid_h}x{grid_w} not divisible by "
            f"spatial_merge_size={SPATIAL_MERGE_SIZE}"
        )
    spatial = (grid_h // SPATIAL_MERGE_SIZE) * (grid_w // SPATIAL_MERGE_SIZE)
    if int(row["S"]) != spatial:
        raise ValueError(
            f"{row['video_feature_key']}: manifest S {row['S']} != derived {spatial}"
        )
    start = int(row["source_frame_start"])
    end = int(row["source_frame_end_exclusive"])
    indices = build_global_indices(start, end, num_frames)
    digest = indices_digest(indices)
    recorded = row.get("global_indices_sha256")
    if recorded and recorded != digest:
        raise ValueError(
            f"{row['video_feature_key']}: recomputed global index digest {digest} "
            f"!= manifest {recorded}"
        )
    return SamplingPlan(
        video_feature_key=str(row["video_feature_key"]),
        source=str(row["source"]),
        raw_realpath=str(row["raw_realpath"]),
        source_kind=str(row["source_kind"]),
        cached_T=cached_t,
        num_frames=num_frames,
        grid_h=grid_h,
        grid_w=grid_w,
        spatial_tokens=spatial,
        resized_height=int(row["resized_height"]),
        resized_width=int(row["resized_width"]),
        native_height=int(row["native_height"]),
        native_width=int(row["native_width"]),
        native_total_frames=int(row["native_total_frames"]),
        native_fps=float(row["native_fps"]),
        frame_fps=float(row.get("frame_fps") or 0.0),
        source_frame_start=start,
        source_frame_end_exclusive=end,
        global_indices=indices,
        global_indices_sha256=digest,
        extractor_provenance_id=str(row["extractor_provenance_id"]),
        resize_branch=str(row.get("resize_branch", "unknown")),
    )


# ---------------------------------------------------------------------------
# CPU side: decode + processor (runs inside DataLoader workers, never CUDA)
# ---------------------------------------------------------------------------
class MediaDriftError(RuntimeError):
    """Raised when raw media no longer matches the recorded provenance."""


_FRAME_LIST_CACHE: dict[str, list[str]] = {}
_FRAME_LIST_LOCK = threading.Lock()


def _frame_files(folder: str) -> list[str]:
    with _FRAME_LIST_LOCK:
        cached = _FRAME_LIST_CACHE.get(folder)
    if cached is not None:
        return cached
    files = [str(item) for item in REFERENCE.sorted_frame_files(Path(folder))]
    with _FRAME_LIST_LOCK:
        _FRAME_LIST_CACHE[folder] = files
    return files


def decode_chunk_frames(
    plan: SamplingPlan,
    chunk_start: int,
    chunk_stop: int,
    decode_threads: int,
) -> np.ndarray:
    """Decode exactly ``global_indices[chunk_start:chunk_stop]`` as uint8 HWC RGB.

    The raw geometry is verified against the manifest on every chunk; a container
    whose frame count, fps or resolution drifted fails closed instead of being
    silently resampled.
    """

    indices = plan.global_indices[chunk_start:chunk_stop]
    if plan.source_kind == "frames":
        files = _frame_files(plan.raw_realpath)
        if len(files) != plan.native_total_frames:
            raise MediaDriftError(
                f"{plan.video_feature_key}: frame folder has {len(files)} images, "
                f"manifest recorded {plan.native_total_frames}"
            )
        from PIL import Image

        stack = []
        for index in indices:
            with Image.open(files[int(index)]) as image:
                stack.append(np.asarray(image.convert("RGB")))
        frames = np.stack(stack, axis=0)
    else:
        from decord import VideoReader, cpu

        reader = VideoReader(
            plan.raw_realpath, ctx=cpu(0), num_threads=max(1, int(decode_threads))
        )
        total = len(reader)
        if total != plan.native_total_frames:
            del reader
            raise MediaDriftError(
                f"{plan.video_feature_key}: container has {total} frames, manifest "
                f"recorded {plan.native_total_frames}"
            )
        fps = float(reader.get_avg_fps())
        if plan.native_fps > 0 and abs(fps - plan.native_fps) > 1e-3:
            del reader
            raise MediaDriftError(
                f"{plan.video_feature_key}: container fps {fps} != manifest "
                f"{plan.native_fps}"
            )
        frames = reader.get_batch(indices).asnumpy()
        del reader
    if frames.shape[0] != len(indices):
        raise MediaDriftError(
            f"{plan.video_feature_key}: decoded {frames.shape[0]} frames for "
            f"{len(indices)} indices"
        )
    if (int(frames.shape[1]), int(frames.shape[2])) != (
        plan.native_height,
        plan.native_width,
    ):
        raise MediaDriftError(
            f"{plan.video_feature_key}: decoded {frames.shape[1]}x{frames.shape[2]} "
            f"!= manifest {plan.native_height}x{plan.native_width}"
        )
    return frames


def process_chunk_pixels(
    processor,
    plan: SamplingPlan,
    frames: np.ndarray,
    chunk_start: int,
    chunk_stop: int,
    pixel_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the source-matched adaptive512eq processor for one chunk.

    Mirrors ``qwen35_adaptive512eq._forward_chunk`` lines 328-378: the same
    ``VideoMetadata``, the same ``do_sample_frames=False``, the same
    ``longest_edge = n * pixels_per_frame`` and the same
    ``shortest_edge`` disabling for partial chunks, then the same per-chunk
    grid assertion.

    Returns ``(pixel_values, grid_thw)``.  ``pixel_values`` is cast here to the
    dtype the frozen tower runs in, which is bit-identical to the reference's
    ``.to(device, dtype=model_dtype)`` and halves the worker->main transfer.
    """

    from transformers.video_utils import VideoMetadata

    count = int(frames.shape[0])
    if count % TEMPORAL_PATCH_SIZE:
        raise RuntimeError(f"chunk frame count must be even, got {count}")
    metadata = VideoMetadata(
        total_num_frames=plan.native_total_frames,
        fps=plan.native_fps if plan.source_kind == "video" else plan.frame_fps,
        duration=(
            plan.native_total_frames / plan.native_fps
            if plan.native_fps > 0
            else float(plan.native_total_frames)
        ),
        video_backend="decord" if plan.source_kind == "video" else "frames",
        height=int(frames.shape[1]),
        width=int(frames.shape[2]),
        frames_indices=plan.global_indices[chunk_start:chunk_stop],
    )
    processed = processor.video_processor(
        videos=[frames],
        video_metadata=[metadata],
        do_sample_frames=False,
        size={
            "shortest_edge": (
                int(MIN_TOTAL_PIXELS) if count == plan.num_frames else 1
            ),
            "longest_edge": int(count * PIXELS_PER_FRAME),
        },
        return_tensors="pt",
    )
    grid = processed["video_grid_thw"]
    grid_t, grid_h, grid_w = (int(value) for value in grid[0].tolist())
    if (grid_h, grid_w) != plan.expected_grid_hw:
        raise MediaDriftError(
            f"{plan.video_feature_key}: processor grid (h,w)=({grid_h},{grid_w}) != "
            f"manifest {plan.expected_grid_hw} for {count} frames of "
            f"{frames.shape[1]}x{frames.shape[2]}"
        )
    if grid_t != count // TEMPORAL_PATCH_SIZE:
        raise MediaDriftError(
            f"{plan.video_feature_key}: grid_t={grid_t} != {count}//{TEMPORAL_PATCH_SIZE}"
        )
    pixel_values = processed["pixel_values_videos"].to(dtype=pixel_dtype)
    return pixel_values, grid.to(dtype=torch.long)
