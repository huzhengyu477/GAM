from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .loss import HungarianIntervalCriterion
from .metrics import RawPrediction
from .frame_grid import PROTOCOL_VERSION, frame_spans_from_norm_np


MODEL_INPUT_KEYS = (
    "input_ids",
    "attention_mask",
    "mm_token_type_ids",
    "moment_mask",
    "pixel_values_videos",
    "video_grid_thw",
    "precomputed_video_features",
    "precomputed_video_mask",
    # Attention-pooling arm: raw [T, S, 1024] bfloat16 tokens, carried RAGGED as a list of the
    # distinct objects of the microbatch (a padded [B, Tmax, Smax, 1024] tensor is never built).
    # This whitelist is closed -- a key that is not listed here is dropped silently, which is
    # exactly how a new visual input path becomes an invisible no-op.
    "spatial_video_tokens",
    "spatial_video_index",
    "spatial_video_lengths",
    "spatial_pad_steps",
    "spatial_pad_tokens",
)

# Keys whose value is a LIST of tensors rather than a single tensor.
RAGGED_MODEL_INPUT_KEYS = frozenset({"spatial_video_tokens"})


def move_model_inputs(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key in MODEL_INPUT_KEYS:
        if key not in batch:
            continue
        value = batch[key]
        if key in {"spatial_pad_steps", "spatial_pad_tokens"}:
            moved[key] = int(value)
            continue
        if key in RAGGED_MODEL_INPUT_KEYS:
            if not isinstance(value, (list, tuple)):
                raise TypeError(
                    f"batch[{key!r}] must be a list of ragged tensors, got {type(value)}"
                )
            moved[key] = [
                item.to(device=device, non_blocking=True) for item in value
            ]
        else:
            moved[key] = value.to(device=device, non_blocking=True)
    return moved


@torch.no_grad()
def collect_predictions(
    model,
    data_loader,
    criterion: HungarianIntervalCriterion,
    device: torch.device,
) -> tuple[list[RawPrediction], dict[str, float]]:
    model.eval()
    raw_predictions: list[RawPrediction] = []
    total_examples = 0
    total_loss = 0.0
    total_start_loss = 0.0
    total_end_loss = 0.0
    total_membership_loss = 0.0
    total_presence_loss = 0.0
    total_boundary_loss = 0.0
    total_relevance_loss = 0.0
    total_presence_positive_loss = 0.0
    total_presence_negative_loss = 0.0
    total_matched_frame_iou = 0.0
    total_positive_slots = 0
    total_negative_slots_supervised = 0

    for batch in data_loader:
        model_inputs = move_model_inputs(batch, device)
        output = model(**model_inputs)
        device_targets = [target.to(device) for target in batch["targets"]]
        loss_output = criterion(
            output.intervals,
            output.presence_logits,
            device_targets,
            annotation_scopes=batch["annotation_scope"],
            membership_logits=output.membership_logits,
            start_logits=output.start_logits,
            end_logits=output.end_logits,
            pred_start_idx=output.pred_start_idx,
            pred_end_idx=output.pred_end_idx,
            temporal_valid_lengths=output.temporal_valid_lengths,
            temporal_mask=output.temporal_mask,
        )
        batch_size = len(batch["targets"])
        total_examples += batch_size
        total_loss += float(loss_output.loss.detach()) * batch_size
        total_start_loss += float(loss_output.start_loss.detach()) * batch_size
        total_end_loss += float(loss_output.end_loss.detach()) * batch_size
        total_membership_loss += float(loss_output.membership_loss.detach()) * batch_size
        total_presence_loss += float(loss_output.presence_loss.detach()) * batch_size
        total_boundary_loss += float(loss_output.boundary_loss.detach()) * batch_size
        total_relevance_loss += float(loss_output.relevance_loss.detach()) * batch_size
        total_presence_positive_loss += (
            float(loss_output.presence_positive_loss.detach()) * batch_size
        )
        total_presence_negative_loss += (
            float(loss_output.presence_negative_loss.detach()) * batch_size
        )
        total_matched_frame_iou += (
            float(loss_output.mean_matched_frame_iou.detach())
            * loss_output.positive_slots
        )
        total_positive_slots += loss_output.positive_slots
        total_negative_slots_supervised += loss_output.negative_slots_supervised

        intervals = output.intervals.detach().cpu().numpy()
        scores = output.presence_logits.detach().float().sigmoid().cpu().numpy()
        start_idx = output.pred_start_idx.detach().cpu().numpy().astype(np.int64)
        end_idx = output.pred_end_idx.detach().cpu().numpy().astype(np.int64)
        valid_lengths = output.temporal_valid_lengths.detach().cpu().numpy().astype(np.int64)
        scopes = batch["annotation_scope"]
        sources = batch.get("source", ["unknown"] * batch_size)
        for index in range(batch_size):
            raw_predictions.append(
                RawPrediction(
                    sample_id=batch["sample_id"][index],
                    video_id=batch["video_id"][index],
                    query=batch["query"][index],
                    duration=float(batch["durations"][index]),
                    intervals=intervals[index].astype(np.float64),
                    scores=scores[index].astype(np.float64),
                    targets=batch["targets"][index].numpy().astype(np.float64),
                    source_split=batch["source_split"][index],
                    quality_flags=batch["quality_flags"][index],
                    start_idx=start_idx[index],
                    end_idx=end_idx[index],
                    valid_length=int(valid_lengths[index]),
                    annotation_scope=scopes[index],
                    source=sources[index],
                )
            )

    denominator = max(total_examples, 1)
    loss_metrics = {
        "examples": total_examples,
        "loss": total_loss / denominator,
        "start_loss": total_start_loss / denominator,
        "end_loss": total_end_loss / denominator,
        "membership_loss": total_membership_loss / denominator,
        "presence_loss": total_presence_loss / denominator,
        "boundary_loss": total_boundary_loss / denominator,
        "relevance_loss": total_relevance_loss / denominator,
        "presence_positive_loss": total_presence_positive_loss / denominator,
        "presence_negative_loss": total_presence_negative_loss / denominator,
        "mean_matched_frame_iou": total_matched_frame_iou / max(total_positive_slots, 1),
        "positive_slots": total_positive_slots,
        "negative_slots_supervised": total_negative_slots_supervised,
    }
    return raw_predictions, loss_metrics


def save_raw_predictions(path: str | Path, predictions: list[RawPrediction]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            order = np.argsort(-prediction.scores, kind="stable")
            intervals = prediction.intervals[order]
            scores = prediction.scores[order]
            record = {
                "sample_id": prediction.sample_id,
                "video_id": prediction.video_id,
                "query": prediction.query,
                "duration": prediction.duration,
                "source_split": prediction.source_split,
                "quality_flags": prediction.quality_flags,
                "predictions": [
                    {
                        "score": float(score),
                        "interval_normalized": interval.tolist(),
                        "interval_sec": (interval * prediction.duration).tolist(),
                    }
                    for interval, score in zip(intervals, scores)
                ],
                "targets_normalized": prediction.targets.tolist(),
                "targets_sec": (prediction.targets * prediction.duration).tolist(),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_frame_predictions(path: str | Path, predictions: list[RawPrediction]) -> None:
    """Write the authoritative discrete-frame prediction file for offline scoring.

    Each line stores everything a frame scorer needs to recompute every metric
    without the model: the frame protocol/version, the per-sample valid length
    T, the integer closed frame span + presence score of ALL slots (score
    descending), the query's annotation scope, and both the GT normalized
    intervals AND their derived closed frame spans on the same T grid (so the
    stored GT discrete labels are self-checkable).
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            T = int(prediction.valid_length)
            order = np.argsort(-prediction.scores, kind="stable")
            starts = prediction.start_idx[order]
            ends = prediction.end_idx[order]
            scores = prediction.scores[order]
            slots = [
                {
                    "start_idx": int(s),
                    "end_idx": int(e),
                    "num_frames": int(e - s + 1),
                    "score": float(sc),
                }
                for s, e, sc in zip(starts, ends, scores)
            ]
            gt_spans = frame_spans_from_norm_np(prediction.targets, T) if len(prediction.targets) else np.zeros((0, 2), dtype=np.int64)
            record = {
                "sample_id": prediction.sample_id,
                "video_id": prediction.video_id,
                "query": prediction.query,
                "duration": prediction.duration,
                "protocol_version": PROTOCOL_VERSION,
                "valid_length": T,
                "seconds_per_frame": (prediction.duration / T) if T > 0 else None,
                "annotation_scope": prediction.annotation_scope,
                "source": prediction.source,
                "source_split": prediction.source_split,
                "quality_flags": prediction.quality_flags,
                "num_gt": int(len(prediction.targets)),
                "slots": slots,
                "gt_frame_spans": gt_spans.tolist(),
                "targets_normalized": prediction.targets.tolist(),
                "targets_sec": (prediction.targets * prediction.duration).tolist(),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
