"""0918 three-machine evaluation · versioned scorer (machine C, scorer owner).

SINGLE SOURCE OF TRUTH for every reported metric.  It computes the four
TimeLens2 "new" metrics and the four/eight "old" metrics on the SAME discrete
frame grid the Our model already uses (``frame-v1``).  The pairwise/set IoU
backend is pluggable so the deterministic unit tests can reproduce the
old-metric.md worked example on continuous seconds (length = e - s) while the
production pipeline scores on closed integer frame spans (length = e - s + 1).

What this module does NOT do
----------------------------
* It does NOT re-derive P / C / top-1 from raw model output -- that is the
  model-specific adapter's job (ours_adapter for the Our slots; the baseline
  adapter for parsed seconds).  This scorer consumes ALREADY-derived
  ``ScoredQuery`` records (P, C, top1, GT, task, scope) and only computes
  numbers.  Keeping derivation out of the scorer is what lets six models share
  one evaluator.
* It does NOT copy ``frame_eval.py``'s ``span_match_counts`` -- that source
  matcher maximises the COUNT of threshold-meeting pairs
  (``-(1000*valid + iou)``).  old-metric.md §6 requires tF1 to maximise TOTAL
  tIoU first, then threshold.  We use ``linear_sum_assignment(-iou)`` and count
  matched pairs with IoU >= tau afterwards.

Frame protocol reproduction
---------------------------
``seconds_to_frame_spans`` reproduces the exact source numeric path
(``unpooled_cached.py:377-381`` float32 normalise + clamp, then
``evaluation.py`` float64 cast, then ``frame_grid.frame_spans_from_norm_np``).
A pure-float64 seconds formula is NOT allowed -- it drifts endpoints on 733
QVHighlights queries etc. (see references/frame_audit.md §float32).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from vendor.frame_grid import (  # type: ignore
    PROTOCOL_VERSION,
    frame_iou,
    frame_iou_matrix_np,
    frame_nms,
    frame_spans_from_norm_np,
    union_frame_set,
)

SCORER_VERSION = "scorer-v1"
NEW_TIOU = (0.3, 0.5, 0.7)
OLD_SINGLE_TIOU = (0.3, 0.5, 0.7)
OLD_MULTI_TIOU = (0.1, 0.3, 0.5)
TF1_TIOU = 0.5


# ===========================================================================
# 1. Canonical seconds -> frame span helper (float32 path, DO NOT change)
# ===========================================================================
def normalize_intervals_sec_f32(intervals_sec: Sequence[Sequence[float]], duration: float) -> np.ndarray:
    """Reproduce ``unpooled_cached.py:377-381`` then ``evaluation.py`` float64 cast.

    ``torch.tensor(sec, float32) / float(D)`` (float32 divide), ``.clamp(0,1)``,
    then ``.numpy().astype(float64)``.  Empty -> ``[0,2]`` array.
    """

    arr = np.asarray(intervals_sec, dtype=np.float64).reshape(-1, 2)
    if arr.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)
    t = torch.tensor(arr.tolist(), dtype=torch.float32).reshape(-1, 2) / float(duration)
    t = t.clamp(0.0, 1.0)
    return t.numpy().astype(np.float64)


def seconds_to_frame_spans(intervals_sec: Sequence[Sequence[float]], duration: float, T: int) -> np.ndarray:
    """Legal, ordered, in-range seconds -> closed integer frame spans ``[M,2]``.

    Callers MUST legalize (see ``legalize_intervals_sec``) before calling this;
    the frame helper's order-guard is never used to silently repair a reversed
    answer here because reversed intervals are dropped upstream.
    """

    norm = normalize_intervals_sec_f32(intervals_sec, duration)
    if norm.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int64)
    return frame_spans_from_norm_np(norm, int(T))


# ===========================================================================
# 2. Legalization in SECONDS (frozen, uniform across all 6 baselines)
# ===========================================================================
@dataclass
class LegalizeResult:
    kept_sec: list[list[float]] = field(default_factory=list)   # finite, ordered, in-range (clipped)
    n_input: int = 0
    n_dropped_nonfinite: int = 0
    n_dropped_reversed: int = 0
    n_dropped_out_of_range: int = 0
    n_clipped: int = 0

    @property
    def n_dropped(self) -> int:
        return self.n_dropped_nonfinite + self.n_dropped_reversed + self.n_dropped_out_of_range


def legalize_intervals_sec(intervals_sec: Sequence[Sequence[float]], duration: float) -> LegalizeResult:
    """Frozen legalization applied to every baseline seconds prediction.

    Per COMMON_PROTOCOL §4 / metrics_audit §5.4, BEFORE frame quantization:
      * non-finite (NaN/inf) endpoint          -> drop interval (recorded)
      * reversed (start > end, strictly)        -> drop interval (NO auto-swap)
      * fully outside [0, D] (e < 0 or s > D)   -> drop interval
      * finite, ordered, intersects [0, D]      -> clip to [0, D]; keep.
        In-range start == end maps to a legal single frame downstream.
    We DROP malformed intervals and count them; we never swap endpoints to turn
    a reversed answer into a hit.  An answer whose intervals all drop becomes an
    empty prediction (0 on a positive query).
    """

    res = LegalizeResult()
    D = float(duration)
    for iv in intervals_sec:
        res.n_input += 1
        try:
            s = float(iv[0]); e = float(iv[1])
        except (TypeError, ValueError, IndexError):
            res.n_dropped_nonfinite += 1
            continue
        if not (math.isfinite(s) and math.isfinite(e)):
            res.n_dropped_nonfinite += 1
            continue
        if s > e:
            res.n_dropped_reversed += 1
            continue
        if e < 0.0 or s > D:  # fully outside [0, D]
            res.n_dropped_out_of_range += 1
            continue
        cs = min(max(s, 0.0), D)
        ce = min(max(e, 0.0), D)
        if cs != s or ce != e:
            res.n_clipped += 1
        res.kept_sec.append([cs, ce])
    return res


# ===========================================================================
# 3. Pluggable IoU backends: FRAME (closed +1, integer sets) vs CONTINUOUS
# ===========================================================================
@dataclass
class Backend:
    name: str
    pair_iou: Callable[[Sequence[float], Sequence[float]], float]
    pair_iou_matrix: Callable[[np.ndarray, np.ndarray], np.ndarray]
    set_iou: Callable[[Sequence[Sequence[float]], Sequence[Sequence[float]]], float]


def _frame_pair_iou(a, b) -> float:
    return frame_iou(int(a[0]), int(a[1]), int(b[0]), int(b[1]))


def _frame_set_iou(pred_spans, gt_spans) -> float:
    """Union frame-set IoU.  Merges BOTH pred and GT (documented adaptation:
    the reference vidi_vue_tr merges only predictions and assumes GT is
    non-overlapping; integer set union merges GT support too so overlapping GT
    is handled -- validated to match the reference on non-overlapping cases)."""
    G = union_frame_set([[int(s), int(e)] for s, e in gt_spans])
    P = union_frame_set([[int(s), int(e)] for s, e in pred_spans])
    if not G:
        return 1.0 if not P else 0.0
    if not P:
        return 0.0
    inter = len(P & G)
    uni = len(P | G)
    return inter / uni if uni else 0.0


def _cont_pair_iou(a, b) -> float:
    """Continuous tIoU: I / (lenA + lenB - I), length = e - s (old-metric.md §2)."""
    s = max(float(a[0]), float(b[0]))
    e = min(float(a[1]), float(b[1]))
    inter = max(0.0, e - s)
    len_a = float(a[1]) - float(a[0])
    len_b = float(b[1]) - float(b[0])
    union = len_a + len_b - inter
    return inter / union if union > 0 else 0.0


def _cont_pair_iou_matrix(spans_a: np.ndarray, spans_b: np.ndarray) -> np.ndarray:
    a = np.asarray(spans_a, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(spans_b, dtype=np.float64).reshape(-1, 2)
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    out = np.zeros((len(a), len(b)), dtype=np.float64)
    for i in range(len(a)):
        for j in range(len(b)):
            out[i, j] = _cont_pair_iou(a[i], b[j])
    return out


def _merge_cont(intervals: list[list[float]]) -> list[list[float]]:
    if not intervals:
        return []
    iv = sorted([list(x) for x in intervals], key=lambda z: z[0])
    merged = [iv[0][:]]
    for cur in iv[1:]:
        if cur[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], cur[1])
        else:
            merged.append(cur[:])
    return merged


def _cont_set_iou(pred_spans, gt_spans) -> float:
    """Continuous set-union IoU, ported from vidi_vue_tr._overlap_ratio (merges
    both sides here for symmetry with the frame backend; equals the reference on
    non-overlapping GT)."""
    G = _merge_cont([[float(s), float(e)] for s, e in gt_spans])
    P = _merge_cont([[float(s), float(e)] for s, e in pred_spans])
    if not G:
        return 1.0 if not P else 0.0
    if not P:
        return 0.0
    len_g = sum(e - s for s, e in G)
    len_p = sum(e - s for s, e in P)
    inter = 0.0
    for ps, pe in P:
        for gs, ge in G:
            inter += max(0.0, min(pe, ge) - max(ps, gs))
    union = len_p + len_g - inter
    return float(max(min(1.0, inter / union), 0.0)) if union > 0 else 0.0


FRAME_BACKEND = Backend("frame", _frame_pair_iou, frame_iou_matrix_np, _frame_set_iou)
CONT_BACKEND = Backend("continuous", _cont_pair_iou, _cont_pair_iou_matrix, _cont_set_iou)


# ===========================================================================
# 4. Per-query metric primitives
# ===========================================================================
def single_iou(top1: Optional[Sequence[float]], gt: Sequence[float], backend: Backend) -> float:
    """tIoU of the single top-ranked prediction vs the single GT (0 if none)."""
    if top1 is None:
        return 0.0
    return backend.pair_iou(top1, gt)


def multi_set_iou(pred_spans: Sequence[Sequence[float]], gt_spans: Sequence[Sequence[float]], backend: Backend) -> float:
    return backend.set_iou(pred_spans, gt_spans)


def tf1_at(pred_spans, gt_spans, backend: Backend, tiou: float = TF1_TIOU) -> float:
    """tF1@tau: Hungarian max TOTAL tIoU, then count matched pairs >= tau.

    f = 2T / (|P| + |G|).  Positive query only; empty pred (or empty GT) -> 0.
    """
    P = len(pred_spans); G = len(gt_spans)
    if P == 0 or G == 0:
        return 0.0
    iou = backend.pair_iou_matrix(np.asarray(pred_spans), np.asarray(gt_spans))
    row, col = linear_sum_assignment(-iou)   # maximize total tIoU
    T = int(np.sum(iou[row, col] >= tiou))
    return 2.0 * T / (P + G)


def map_r_at(cand_spans, gt_spans, backend: Backend, tiou: float) -> tuple[float, float, int]:
    """Greedy ranked scan for mAP_m and R_m at one tau (old-metric.md §7-8, §5.1).

    Candidates are already in ranked (confidence-desc / emission) order.  For
    each candidate, match the UNMATCHED GT with the highest IoU >= tau (tie ->
    lowest GT index); a candidate matching no available GT is a valid FP.  When
    an occurrence is first found with F valid FPs seen so far:
        a_j = 1 / (F + 1)   (mAP_m contribution)
        h_j = 1[F == 0]     (R_m contribution)
    A correctly-matched candidate is NOT a FP for any occurrence.  Returns
    ``(sum_a, sum_h, K)`` for this query; aggregate over queries as
    ``sum(sum_a)/sum(K)`` and ``sum(sum_h)/sum(K)`` (occurrence-weighted).
    """
    G = len(gt_spans)
    if G == 0:
        return 0.0, 0.0, 0
    if len(cand_spans) == 0:
        return 0.0, 0.0, G   # every occurrence unfound; K still counts
    iou = backend.pair_iou_matrix(np.asarray(cand_spans), np.asarray(gt_spans))  # [C, G], ranked order
    matched = [False] * G
    a = [0.0] * G
    h = [0.0] * G
    valid_fp = 0
    for ci in range(iou.shape[0]):
        best_g = -1
        best_iou = -1.0
        row = iou[ci]
        for gi in range(G):
            if matched[gi]:
                continue
            if row[gi] >= tiou and row[gi] > best_iou:
                best_iou = row[gi]
                best_g = gi
        if best_g >= 0:
            matched[best_g] = True
            a[best_g] = 1.0 / (valid_fp + 1)
            h[best_g] = 1.0 if valid_fp == 0 else 0.0
        else:
            valid_fp += 1
    return float(sum(a)), float(sum(h)), G


# ===========================================================================
# 5. Query record + dataset aggregation
# ===========================================================================
@dataclass
class ScoredQuery:
    query_id: str
    task: str                     # "single" | "multi"
    scope: str                    # "positive" | "empty_gt"
    gt_spans: list                # closed frame spans [[s,e],...]
    top1: Optional[list]          # single top-1 frame span, or None
    committed: list               # P: committed frame spans (order irrelevant for set/tF1)
    candidates: list              # C: ranked frame spans (order = rank)
    parse_status: str = "ok"      # "ok" | "empty" | "parse_invalid"
    n_pred_raw: int = 0           # legal intervals the model emitted (pre P/C derivation)


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def score_single(queries: list[ScoredQuery], backend: Backend = FRAME_BACKEND) -> dict:
    """new+old single metrics over POSITIVE queries (identical formulas; both
    reported).  Denominator = all positive queries (missing/invalid pred = 0),
    which DIVERGES from timelens.py's exclude-missing behaviour (disclosed)."""
    pos = [q for q in queries if q.scope == "positive"]
    ious = [single_iou(q.top1, q.gt_spans[0], backend) for q in pos]
    miou = _mean(ious)
    out = {"miou": miou}
    for t in NEW_TIOU:
        out[f"r1_{t}"] = _mean([1.0 if u >= t else 0.0 for u in ious])
    return {"new": dict(out), "old": dict(out), "n_positive": len(pos)}


def score_multi(queries: list[ScoredQuery], backend: Backend = FRAME_BACKEND) -> dict:
    """new multi (set-union mIoU + R1@tau) and old multi (Set-mIoU, tF1@0.5,
    mAP_m@{.1,.3,.5}, R_m@{.1,.3,.5}) over POSITIVE queries.  Empty-GT queries
    are excluded here and reported separately by ``empty_gt_stats``."""
    pos = [q for q in queries if q.scope == "positive"]
    set_ious = [multi_set_iou(q.committed, q.gt_spans, backend) for q in pos]
    new = {"miou": _mean(set_ious)}
    for t in NEW_TIOU:
        new[f"r1_{t}"] = _mean([1.0 if u >= t else 0.0 for u in set_ious])

    tf1s = [tf1_at(q.committed, q.gt_spans, backend, TF1_TIOU) for q in pos]
    old = {"set_miou": _mean(set_ious), "tf1_0.5": _mean(tf1s)}
    for t in OLD_MULTI_TIOU:
        sum_a = sum_h = 0.0
        K = 0
        for q in pos:
            qa, qh, qk = map_r_at(q.candidates, q.gt_spans, backend, t)
            sum_a += qa; sum_h += qh; K += qk
        old[f"map_m_{t}"] = (sum_a / K) if K else 0.0
        old[f"r_m_{t}"] = (sum_h / K) if K else 0.0
    return {"new": new, "old": old, "n_positive": len(pos)}


def empty_gt_stats(queries: list[ScoredQuery], backend: Backend = FRAME_BACKEND) -> dict:
    """Empty-GT (null-query) reporting: empty-return / correct-reject and false-
    positive rate.  Correct-reject is credited to an empty committed set from a
    parse SUCCESS -- a parse failure or an unrun/crashed query is NOT a correct
    reject (COMMON_PROTOCOL §4: "a parse failure must not count as a correct rejection").  A committed set with
    >=1 frame span is a false positive.  This covers both score-based Our
    (parse_status='ok', empty committed = genuine abstention) and generative
    baselines (parse_status='empty' legal empty list, or 'ok' that legalized to
    empty).  Denominator keeps ALL empty-GT queries."""
    empt = [q for q in queries if q.scope == "empty_gt"]
    n = len(empt)
    if n == 0:
        return {"n_empty_gt": 0, "empty_return_rate": None, "false_positive_rate": None,
                "n_parse_invalid": 0}
    not_credit = {"parse_invalid", "system_failure"}
    correct_reject = sum(1 for q in empt if len(q.committed) == 0 and q.parse_status not in not_credit)
    false_positive = sum(1 for q in empt if len(q.committed) > 0)
    parse_invalid = sum(1 for q in empt if q.parse_status == "parse_invalid")
    return {
        "n_empty_gt": n,
        "empty_return_rate": correct_reject / n,
        "false_positive_rate": false_positive / n,
        "n_parse_invalid": parse_invalid,
    }
