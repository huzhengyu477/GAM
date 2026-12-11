from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import DataConfig


VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"


class VideoDecodeError(RuntimeError):
    pass


@dataclass
class DecodedVideo:
    frames: np.ndarray
    frame_indices: np.ndarray
    total_frames: int
    fps: float


def load_jsonl(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            records.append(record)
            if limit is not None and len(records) >= limit:
                break
    if not records:
        raise ValueError(f"No examples found in {path}")
    return records


def _sample_frame_indices(
    total_frames: int,
    num_frames: int,
    training: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    if total_frames <= 0:
        raise VideoDecodeError(f"Video reports invalid frame count: {total_frames}")

    if not training:
        return np.linspace(0, total_frames - 1, num_frames).round().astype(np.int64)

    edges = np.linspace(0.0, float(total_frames), num_frames + 1)
    sampled: list[int] = []
    for left, right in zip(edges[:-1], edges[1:]):
        low = min(int(math.floor(left)), total_frames - 1)
        high = min(max(int(math.ceil(right)), low + 1), total_frames)
        sampled.append(int(rng.integers(low, high)))
    return np.asarray(sampled, dtype=np.int64)


def _decode_with_decord(
    path: str,
    num_frames: int,
    training: bool,
    rng: np.random.Generator,
) -> DecodedVideo:
    from decord import VideoReader, cpu

    reader = VideoReader(path, ctx=cpu(0), num_threads=1)
    total_frames = len(reader)
    fps = float(reader.get_avg_fps())
    if total_frames <= 0 or not math.isfinite(fps) or fps <= 0:
        raise VideoDecodeError(
            f"Decord returned invalid metadata for {path}: frames={total_frames}, fps={fps}"
        )
    indices = _sample_frame_indices(total_frames, num_frames, training, rng)
    frames = reader.get_batch(indices).asnumpy()
    return DecodedVideo(frames=frames, frame_indices=indices, total_frames=total_frames, fps=fps)


def _decode_with_opencv(
    path: str,
    num_frames: int,
    training: bool,
    rng: np.random.Generator,
) -> DecodedVideo:
    import cv2

    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise VideoDecodeError(f"OpenCV cannot open {path}")
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if total_frames <= 0 or not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise VideoDecodeError(
            f"OpenCV returned invalid metadata for {path}: frames={total_frames}, fps={fps}"
        )

    indices = _sample_frame_indices(total_frames, num_frames, training, rng)
    frames: list[np.ndarray] = []
    for index in indices.tolist():
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise VideoDecodeError(f"OpenCV failed reading frame {index} from {path}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return DecodedVideo(
        frames=np.stack(frames),
        frame_indices=indices,
        total_frames=total_frames,
        fps=fps,
    )


def decode_video(
    path: str,
    num_frames: int,
    training: bool,
    rng: np.random.Generator,
) -> DecodedVideo:
    errors: list[str] = []
    for decoder in (_decode_with_decord, _decode_with_opencv):
        try:
            return decoder(path, num_frames, training, rng)
        except Exception as exc:
            errors.append(f"{decoder.__name__}: {type(exc).__name__}: {exc}")
    raise VideoDecodeError(f"All video decoders failed for {path}. " + " | ".join(errors))


class OMTGVideoGroundingDataset(Dataset):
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
        self.annotations = str(annotations)
        self.data_config = data_config
        self.dataset_root = Path(data_config.dataset_root)
        self.pretrained_path = pretrained_path
        self.moment_token_start = int(moment_token_start)
        self.num_slots = int(num_slots)
        self.training = bool(training)
        self.sampling_seed = int(sampling_seed)
        limit = data_config.train_limit if training else data_config.val_limit
        self.records = load_jsonl(annotations, limit=limit)
        self._processor = None

        seen_sample_ids: set[str] = set()
        for record in self.records:
            moments = int(record.get("num_moments", len(record["intervals_sec"])))
            if moments != len(record["intervals_sec"]):
                raise ValueError(
                    f"{record['sample_id']} declares num_moments={moments} but has "
                    f"{len(record['intervals_sec'])} intervals"
                )
            if moments < 0 or moments > self.num_slots:
                raise ValueError(
                    f"{record['sample_id']} has {moments} moments; expected 0..{self.num_slots}"
                )
            if record["sample_id"] in seen_sample_ids:
                raise ValueError(f"Duplicate sample_id: {record['sample_id']}")
            seen_sample_ids.add(record["sample_id"])
            duration = float(record["video_duration"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(
                    f"{record['sample_id']} has invalid video_duration={duration}"
                )
            for interval in record["intervals_sec"]:
                if (
                    not isinstance(interval, list)
                    or len(interval) != 2
                    or not all(math.isfinite(float(value)) for value in interval)
                    or float(interval[0]) < 0
                    or float(interval[1]) <= float(interval[0])
                    or float(interval[1]) > duration + 1e-3
                ):
                    raise ValueError(
                        f"{record['sample_id']} has invalid interval {interval} "
                        f"for duration={duration}"
                    )
            annotation_scope = record.get("annotation_scope", "complete_set")
            if annotation_scope not in {"complete_set", "complete_single", "positive_only"}:
                raise ValueError(
                    f"{record['sample_id']} has unsupported annotation_scope="
                    f"{annotation_scope!r}"
                )

    def __len__(self) -> int:
        return len(self.records)

    def _get_processor(self):
        if self._processor is None:
            from transformers import AutoProcessor

            self._processor = AutoProcessor.from_pretrained(
                self.pretrained_path,
                local_files_only=True,
            )
        return self._processor

    def __getitem__(self, index: int | tuple[int, int]) -> dict[str, Any]:
        from transformers.video_utils import VideoMetadata

        if isinstance(index, tuple):
            epoch_index, record_index = int(index[0]), int(index[1])
        else:
            epoch_index, record_index = 0, int(index)
        record = self.records[record_index]
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [self.sampling_seed & 0xFFFFFFFF, epoch_index, record_index]
            )
        )
        if record.get("video_path"):
            video_path = Path(record["video_path"]).expanduser()
        else:
            video_path = self.dataset_root / record["video_relpath"]
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing video for {record['sample_id']}: {video_path}")

        num_frames = self.data_config.num_frames
        decoded = decode_video(
            str(video_path),
            num_frames=num_frames,
            training=self.training and self.data_config.train_temporal_jitter,
            rng=rng,
        )

        metadata = VideoMetadata(
            total_num_frames=decoded.total_frames,
            fps=decoded.fps,
            duration=decoded.total_frames / decoded.fps,
            video_backend="decord_or_opencv",
            height=int(decoded.frames.shape[1]),
            width=int(decoded.frames.shape[2]),
            frames_indices=decoded.frame_indices,
        )
        processor = self._get_processor()
        processor_output = processor(
            text=[VIDEO_PLACEHOLDER + record["query"]],
            videos=[decoded.frames],
            video_metadata=[metadata],
            do_sample_frames=False,
            size={
                "shortest_edge": self.data_config.min_total_pixels,
                "longest_edge": self.data_config.num_frames * self.data_config.pixels_per_frame,
            },
            return_mm_token_type_ids=True,
            return_tensors="pt",
        )

        input_ids = processor_output["input_ids"].squeeze(0)
        attention_mask = processor_output["attention_mask"].squeeze(0)
        mm_token_type_ids = processor_output["mm_token_type_ids"].squeeze(0)
        moment_ids = torch.arange(
            self.moment_token_start,
            self.moment_token_start + self.num_slots,
            dtype=torch.long,
        )
        input_ids = torch.cat((input_ids, moment_ids), dim=0)
        attention_mask = torch.cat(
            (attention_mask, torch.ones(self.num_slots, dtype=attention_mask.dtype)), dim=0
        )
        mm_token_type_ids = torch.cat(
            (mm_token_type_ids, torch.zeros(self.num_slots, dtype=mm_token_type_ids.dtype)), dim=0
        )
        moment_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        moment_mask[-self.num_slots :] = True

        duration = float(record["video_duration"])
        targets = torch.tensor(
            record["intervals_sec"], dtype=torch.float32
        ).reshape(-1, 2) / duration
        targets = targets.clamp(0.0, 1.0)
        if not torch.all(targets[:, 1] > targets[:, 0]):
            raise ValueError(f"Invalid normalized intervals for {record['sample_id']}: {targets}")

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
            "moment_mask": moment_mask,
            "pixel_values_videos": processor_output["pixel_values_videos"],
            "video_grid_thw": processor_output["video_grid_thw"].squeeze(0),
            "targets": targets,
            "duration": duration,
            "sample_id": record["sample_id"],
            "qid": int(record["qid"]),
            "video_id": record["video_id"],
            "video_relpath": record.get("video_relpath", str(video_path)),
            "video_path": str(video_path),
            "query": record["query"],
            "source": record.get("source", "unknown"),
            "source_split": record.get("source_split", "unknown"),
            "annotation_scope": record.get("annotation_scope", "complete_set"),
            "quality_flags": record.get("quality_flags", []),
            "frame_indices": decoded.frame_indices.tolist(),
            "decoder_fps": decoded.fps,
        }


class VideoGroundingCollator:
    def __init__(self, pad_token_id: int, num_slots: int) -> None:
        self.pad_token_id = int(pad_token_id)
        self.num_slots = int(num_slots)

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        batch_size = len(examples)
        max_length = max(example["input_ids"].numel() for example in examples)
        input_ids = torch.full(
            (batch_size, max_length), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
        mm_token_type_ids = torch.zeros((batch_size, max_length), dtype=torch.long)
        moment_mask = torch.zeros((batch_size, max_length), dtype=torch.bool)

        for batch_index, example in enumerate(examples):
            length = example["input_ids"].numel()
            start = max_length - length
            input_ids[batch_index, start:] = example["input_ids"]
            attention_mask[batch_index, start:] = example["attention_mask"]
            mm_token_type_ids[batch_index, start:] = example["mm_token_type_ids"]
            moment_mask[batch_index, start:] = example["moment_mask"]

        if not torch.all(moment_mask.sum(dim=1) == self.num_slots):
            raise RuntimeError("Every sample must contain exactly num_slots moment tokens")

        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
            "moment_mask": moment_mask,
            "pixel_values_videos": torch.cat(
                [example["pixel_values_videos"] for example in examples], dim=0
            ),
            "video_grid_thw": torch.stack(
                [example["video_grid_thw"] for example in examples], dim=0
            ),
            "targets": [example["targets"] for example in examples],
            "durations": torch.tensor(
                [example["duration"] for example in examples], dtype=torch.float32
            ),
        }
        metadata_keys = (
            "sample_id",
            "qid",
            "video_id",
            "video_relpath",
            "video_path",
            "query",
            "source",
            "source_split",
            "annotation_scope",
            "quality_flags",
            "frame_indices",
            "decoder_fps",
        )
        for key in metadata_keys:
            batch[key] = [example[key] for example in examples]
        return batch


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
