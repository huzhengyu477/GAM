from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class RawPrediction:
    sample_id: str
    video_id: str
    query: str
    duration: float
    intervals: np.ndarray
    scores: np.ndarray
    targets: np.ndarray
    source_split: str
    quality_flags: list[str]
    # --- Frame-version/v1 discrete fields (defaults keep old constructors valid). ---
    # Per-slot integer closed frame spans decoded by the constrained argmax, the
    # per-sample valid feature length T that defines the frame grid, and the
    # query's annotation scope. ``targets`` stays normalized so GT frame labels
    # are recomputed on the same grid at scoring time.
    start_idx: np.ndarray | None = None      # [K] int
    end_idx: np.ndarray | None = None        # [K] int
    valid_length: int | None = None          # T
    annotation_scope: str = "complete_set"
    source: str = "unknown"


@dataclass
class FilteredPrediction:
    raw: RawPrediction
    intervals: np.ndarray
    scores: np.ndarray


def pairwise_iou_1d(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    if predicted.size == 0 or target.size == 0:
        return np.zeros((len(predicted), len(target)), dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    intersection = np.maximum(
        0.0,
        np.minimum(predicted[:, None, 1], target[None, :, 1])
        - np.maximum(predicted[:, None, 0], target[None, :, 0]),
    )
    predicted_length = np.maximum(0.0, predicted[:, 1] - predicted[:, 0])[:, None]
    target_length = np.maximum(0.0, target[:, 1] - target[:, 0])[None, :]
    union = predicted_length + target_length - intersection
    return intersection / np.maximum(union, 1e-12)


def temporal_nms(
    intervals: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> np.ndarray:
    if len(intervals) == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        remaining = order[1:]
        iou = pairwise_iou_1d(intervals[[current]], intervals[remaining])[0]
        order = remaining[iou <= threshold]
    return np.asarray(keep, dtype=np.int64)


def filter_prediction(
    raw: RawPrediction,
    presence_threshold: float,
    nms_threshold: float | None = None,
) -> FilteredPrediction:
    selected = np.flatnonzero(raw.scores >= presence_threshold)
    selected = selected[np.argsort(-raw.scores[selected], kind="stable")]
    intervals = raw.intervals[selected]
    scores = raw.scores[selected]
    if nms_threshold is not None and len(selected):
        keep = temporal_nms(intervals, scores, nms_threshold)
        intervals = intervals[keep]
        scores = scores[keep]
    return FilteredPrediction(raw=raw, intervals=intervals, scores=scores)


def _set_counts(
    predicted: np.ndarray,
    target: np.ndarray,
    tiou_threshold: float,
) -> tuple[int, int, int]:
    if len(predicted) == 0:
        return 0, 0, len(target)
    if len(target) == 0:
        return 0, len(predicted), 0
    iou = pairwise_iou_1d(predicted, target)
    valid = (iou >= tiou_threshold).astype(np.float64)
    # The large valid bonus makes Hungarian maximize the number of valid pairs
    # before using IoU as a deterministic tie-breaker.
    row, column = linear_sum_assignment(-(1000.0 * valid + iou))
    true_positive = int(np.sum(iou[row, column] >= tiou_threshold))
    return true_positive, len(predicted) - true_positive, len(target) - true_positive


def _safe_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return precision, recall, f1


def _aggregate_set_metrics(
    predictions: Iterable[FilteredPrediction],
    tiou_threshold: float,
) -> dict[str, float]:
    macro_precision: list[float] = []
    macro_recall: list[float] = []
    macro_f1: list[float] = []
    total_tp = total_fp = total_fn = 0
    count = 0
    for prediction in predictions:
        tp, fp, fn = _set_counts(
            prediction.intervals,
            prediction.raw.targets,
            tiou_threshold,
        )
        precision, recall, f1 = _safe_prf(tp, fp, fn)
        macro_precision.append(precision)
        macro_recall.append(recall)
        macro_f1.append(f1)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        count += 1
    if count == 0:
        return {
            "count": 0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "micro_precision": 0.0,
            "micro_recall": 0.0,
            "micro_f1": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
    micro_precision, micro_recall, micro_f1 = _safe_prf(total_tp, total_fp, total_fn)
    return {
        "count": count,
        "macro_precision": float(np.mean(macro_precision)) if count else 0.0,
        "macro_recall": float(np.mean(macro_recall)) if count else 0.0,
        "macro_f1": float(np.mean(macro_f1)) if count else 0.0,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
    }


def _average_precision(
    predictions: list[FilteredPrediction],
    tiou_threshold: float,
) -> float:
    detections: list[tuple[float, int]] = []
    total_targets = sum(len(prediction.raw.targets) for prediction in predictions)
    for prediction in predictions:
        target = prediction.raw.targets
        used = np.zeros(len(target), dtype=bool)
        order = np.argsort(-prediction.scores, kind="stable")
        for prediction_index in order:
            score = float(prediction.scores[prediction_index])
            if len(target) == 0:
                detections.append((score, 0))
                continue
            iou = pairwise_iou_1d(
                prediction.intervals[[prediction_index]], target
            )[0]
            iou[used] = -1.0
            best = int(np.argmax(iou))
            is_true_positive = int(iou[best] >= tiou_threshold)
            if is_true_positive:
                used[best] = True
            detections.append((score, is_true_positive))

    if total_targets == 0 or not detections:
        return 0.0
    detections.sort(key=lambda item: item[0], reverse=True)
    labels = np.asarray([item[1] for item in detections], dtype=np.float64)
    true_positive = np.cumsum(labels)
    false_positive = np.cumsum(1.0 - labels)
    recall = true_positive / total_targets
    precision = true_positive / np.maximum(true_positive + false_positive, 1e-12)

    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    for index in range(len(precision) - 2, -1, -1):
        precision[index] = max(precision[index], precision[index + 1])
    changes = np.flatnonzero(recall[1:] != recall[:-1])
    return float(np.sum((recall[changes + 1] - recall[changes]) * precision[changes + 1]))


def _boundary_errors(
    predictions: list[FilteredPrediction],
    tiou_threshold: float = 0.5,
) -> dict[str, float | int | None]:
    start_errors: list[float] = []
    end_errors: list[float] = []
    for prediction in predictions:
        if len(prediction.intervals) == 0 or len(prediction.raw.targets) == 0:
            continue
        iou = pairwise_iou_1d(prediction.intervals, prediction.raw.targets)
        valid = (iou >= tiou_threshold).astype(np.float64)
        row, column = linear_sum_assignment(-(1000.0 * valid + iou))
        accepted = iou[row, column] >= tiou_threshold
        row = row[accepted]
        column = column[accepted]
        if len(row) == 0:
            continue
        duration = prediction.raw.duration
        start_errors.extend(
            np.abs(
                prediction.intervals[row, 0] - prediction.raw.targets[column, 0]
            )
            * duration
        )
        end_errors.extend(
            np.abs(
                prediction.intervals[row, 1] - prediction.raw.targets[column, 1]
            )
            * duration
        )
    if not start_errors:
        return {
            "tiou_threshold": tiou_threshold,
            "matched_pairs": 0,
            "start_mae_sec": None,
            "end_mae_sec": None,
        }
    return {
        "tiou_threshold": tiou_threshold,
        "matched_pairs": len(start_errors),
        "start_mae_sec": float(np.mean(start_errors)),
        "end_mae_sec": float(np.mean(end_errors)),
    }


def evaluate_predictions(
    raw_predictions: list[RawPrediction],
    presence_threshold: float,
    tiou_thresholds: list[float],
    nms_threshold: float | None = None,
    include_buckets: bool = True,
) -> dict[str, Any]:
    filtered = [
        filter_prediction(raw, presence_threshold, nms_threshold)
        for raw in raw_predictions
    ]
    # AP is a score-ranked metric and must see every slot. Presence thresholding
    # is used only for set/cardinality/boundary metrics. If requested, NMS is
    # still applied consistently before ranking.
    ranked = [
        filter_prediction(raw, presence_threshold=-np.inf, nms_threshold=nms_threshold)
        for raw in raw_predictions
    ]
    metrics: dict[str, Any] = {
        "presence_threshold": presence_threshold,
        "temporal_nms_threshold": nms_threshold,
        "queries": len(filtered),
        "ground_truth_intervals": int(
            sum(len(prediction.raw.targets) for prediction in filtered)
        ),
        "predicted_intervals": int(sum(len(prediction.intervals) for prediction in filtered)),
    }
    cardinality_errors = np.asarray(
        [
            len(prediction.intervals) - len(prediction.raw.targets)
            for prediction in filtered
        ],
        dtype=np.float64,
    )
    metrics["cardinality_mae"] = float(np.mean(np.abs(cardinality_errors)))
    metrics["cardinality_bias"] = float(np.mean(cardinality_errors))
    metrics["count_accuracy"] = float(np.mean(cardinality_errors == 0))
    metrics["boundary"] = _boundary_errors(filtered)

    metrics["tiou"] = {}
    effective_f1_values: list[float] = []
    for threshold in tiou_thresholds:
        key = f"{threshold:.2f}"
        set_metrics = _aggregate_set_metrics(filtered, threshold)
        set_metrics["ap"] = _average_precision(ranked, threshold)
        metrics["tiou"][key] = set_metrics
        for prediction in filtered:
            if len(prediction.intervals) != len(prediction.raw.targets):
                effective_f1_values.append(0.0)
                continue
            tp, fp, fn = _set_counts(
                prediction.intervals,
                prediction.raw.targets,
                threshold,
            )
            effective_f1_values.append(_safe_prf(tp, fp, fn)[2])
    metrics["effective_temporal_f1"] = (
        float(np.mean(effective_f1_values)) if effective_f1_values else 0.0
    )

    if include_buckets:
        cardinality_buckets = {
            "M=1": lambda item: len(item.raw.targets) == 1,
            "M=2-5": lambda item: 2 <= len(item.raw.targets) <= 5,
            "M=6-10": lambda item: 6 <= len(item.raw.targets) <= 10,
            "M=11-20": lambda item: 11 <= len(item.raw.targets) <= 20,
            "M=21-32": lambda item: 21 <= len(item.raw.targets) <= 32,
            "M>32": lambda item: len(item.raw.targets) > 32,
        }
        duration_buckets = {
            "D<=60": lambda item: item.raw.duration <= 60.0,
            "60<D<=128": lambda item: 60.0 < item.raw.duration <= 128.0,
            "128<D<=512": lambda item: 128.0 < item.raw.duration <= 512.0,
            "D>512": lambda item: item.raw.duration > 512.0,
        }
        metrics["buckets"] = {"cardinality": {}, "duration": {}}
        for name, predicate in cardinality_buckets.items():
            subset = [item for item in filtered if predicate(item)]
            metrics["buckets"]["cardinality"][name] = _aggregate_set_metrics(
                subset, 0.5
            )
        for name, predicate in duration_buckets.items():
            subset = [item for item in filtered if predicate(item)]
            metrics["buckets"]["duration"][name] = _aggregate_set_metrics(
                subset, 0.5
            )
    return metrics


def sweep_presence_threshold(
    raw_predictions: list[RawPrediction],
    thresholds: list[float],
    nms_threshold: float | None = None,
    tiou_thresholds: list[float] | None = None,
) -> tuple[float, list[dict[str, float]]]:
    """Sweep presence thresholds without recomputing full evaluation reports.

    Presence filtering (with optional temporal NMS) always produces a prefix of
    the score-ranked, fully filtered prediction set.  Consequently, thresholds
    that retain the same number of predictions for a sample also have identical
    Hungarian assignments.  Cache those assignments by retained count and tIoU.

    AP, boundary errors, and bucket reports are not part of the returned sweep
    rows, so the full ``evaluate_predictions`` path deliberately is not invoked.
    """
    if tiou_thresholds is None:
        tiou_thresholds = [0.3, 0.5, 0.7]
    if 0.5 not in tiou_thresholds:
        raise ValueError("threshold sweep requires tIoU=0.5 in tiou_thresholds")

    # Match evaluate_predictions' formatted-key overwrite semantics.  This is
    # normally exactly 0.5, but choosing the last matching value also preserves
    # behavior for unusual lists such as [0.5, 0.504].
    report_tiou = next(
        threshold
        for threshold in reversed(tiou_thresholds)
        if f"{threshold:.2f}" == "0.50"
    )
    ranked_predictions = [
        filter_prediction(
            raw,
            presence_threshold=-np.inf,
            nms_threshold=nms_threshold,
        )
        for raw in raw_predictions
    ]
    match_cache: list[dict[tuple[int, float], tuple[int, int, int]]] = [
        {} for _ in ranked_predictions
    ]

    def counts_for(
        prediction_index: int,
        retained_count: int,
        tiou_threshold: float,
    ) -> tuple[int, int, int]:
        cache = match_cache[prediction_index]
        key = (retained_count, tiou_threshold)
        if key not in cache:
            prediction = ranked_predictions[prediction_index]
            cache[key] = _set_counts(
                prediction.intervals[:retained_count],
                prediction.raw.targets,
                tiou_threshold,
            )
        return cache[key]

    sweep: list[dict[str, float]] = []
    for threshold in thresholds:
        retained_counts = [
            int(np.count_nonzero(prediction.scores >= threshold))
            for prediction in ranked_predictions
        ]
        cardinality_errors = np.asarray(
            [
                retained_count - len(prediction.raw.targets)
                for prediction, retained_count in zip(
                    ranked_predictions,
                    retained_counts,
                    strict=True,
                )
            ],
            dtype=np.float64,
        )

        macro_f1: list[float] = []
        total_tp = total_fp = total_fn = 0
        for prediction_index, retained_count in enumerate(retained_counts):
            tp, fp, fn = counts_for(
                prediction_index,
                retained_count,
                report_tiou,
            )
            macro_f1.append(_safe_prf(tp, fp, fn)[2])
            total_tp += tp
            total_fp += fp
            total_fn += fn
        if macro_f1:
            macro_f1_tiou_0_5 = float(np.mean(macro_f1))
            micro_f1_tiou_0_5 = _safe_prf(
                total_tp,
                total_fp,
                total_fn,
            )[2]
        else:
            macro_f1_tiou_0_5 = 0.0
            micro_f1_tiou_0_5 = 0.0

        effective_f1_values: list[float] = []
        for tiou_threshold in tiou_thresholds:
            for prediction_index, (
                prediction,
                retained_count,
            ) in enumerate(
                zip(ranked_predictions, retained_counts, strict=True)
            ):
                if retained_count != len(prediction.raw.targets):
                    effective_f1_values.append(0.0)
                    continue
                tp, fp, fn = counts_for(
                    prediction_index,
                    retained_count,
                    tiou_threshold,
                )
                effective_f1_values.append(_safe_prf(tp, fp, fn)[2])

        sweep.append(
            {
                "threshold": float(threshold),
                "macro_f1_tiou_0.5": macro_f1_tiou_0_5,
                "micro_f1_tiou_0.5": micro_f1_tiou_0_5,
                "cardinality_mae": float(
                    np.mean(np.abs(cardinality_errors))
                ),
                "count_accuracy": float(np.mean(cardinality_errors == 0)),
                "effective_temporal_f1": (
                    float(np.mean(effective_f1_values))
                    if effective_f1_values
                    else 0.0
                ),
            }
        )
    best = max(
        sweep,
        key=lambda row: (
            row["macro_f1_tiou_0.5"],
            -row["cardinality_mae"],
            -abs(row["threshold"] - 0.5),
        ),
    )
    return float(best["threshold"]), sweep
