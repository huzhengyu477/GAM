"""Qwen-HC2F three-way separated evaluator (spec section 10).

Evaluates candidate generation / Presence ranking / count decoding separately, fixing the flaw of the old
analyze_validation.py that pre-sorted the "oracle" by Presence. Consumes the list[RawPrediction] produced by
evaluation.collect_predictions (intervals[K,2] normalized, scores[K]=sigmoid(presence), targets[M,2] normalized).

Three selection modes (per query, K=32 slots, M = number of GT):
  A. score-free candidate oracle: ignore presence and choose at most M of all K predictions so that the maximum
     one-to-one matching with the M GT is optimal. F1_A = TP_bestM / M (choosing exactly M -> P=R=F1).
  B. top-GT-count: with the true M known, take the top-M by presence, maximum one-to-one. F1_B = TP_topM / M.
  C. decoded: N_hat = clip(round(sum(sigmoid(presence))),0,32), take the top-N_hat by presence,
     maximum one-to-one. F1_C = 2PR/(P+R), P=TP/N_hat, R=TP/M. No clipping to 10, no threshold sweep.

selection gap = A − B (ranking suboptimality), A − C (ranking + count suboptimality).
Buckets: video length <=128 / 128-256 / 256-512 / >512; GT count 1-2 / 3-5 / 6-10 / 11-32.
This round has no empty queries (M>=1), so no empty AUROC is reported.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment

from .metrics import RawPrediction, pairwise_iou_1d, _safe_prf

TIOUS = (0.3, 0.5, 0.7)
NUM_SLOTS_CAP = 32


# ----------------------------- matching helpers -----------------------------
def _one_to_one(pred: np.ndarray, gt: np.ndarray, thr: float) -> tuple[int, list[tuple[int, int, float]]]:
    """One-to-one matching that maximizes (hits at the threshold, IoU). Returns (TP@thr, [(pi,gj,iou)...])."""
    if len(pred) == 0 or len(gt) == 0:
        return 0, []
    iou = pairwise_iou_1d(pred, gt)  # [P,M]
    valid = (iou >= thr).astype(np.float64)
    rows, cols = linear_sum_assignment(-(1000.0 * valid + iou))
    pairs = [(int(r), int(c), float(iou[r, c])) for r, c in zip(rows, cols)]
    tp = int(sum(1 for _, _, v in pairs if v >= thr))
    return tp, pairs


def _best_matched_ious(pred: np.ndarray, gt: np.ndarray) -> list[float]:
    """Threshold-free one-to-one matching that maximizes total IoU; returns the IoU list of the matched pairs (length min(P,M))."""
    if len(pred) == 0 or len(gt) == 0:
        return []
    iou = pairwise_iou_1d(pred, gt)
    rows, cols = linear_sum_assignment(-iou)
    return [float(iou[r, c]) for r, c in zip(rows, cols)]


def _decode_count(scores: np.ndarray) -> int:
    return int(np.clip(round(float(scores.sum())), 0, NUM_SLOTS_CAP))


def _corr(x: list[float], y: list[float]) -> dict[str, float | None]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"pearson": None, "spearman": None, "n": int(len(x))}
    from scipy.stats import pearsonr, spearmanr
    return {
        "pearson": float(pearsonr(x, y)[0]),
        "spearman": float(spearmanr(x, y)[0]),
        "n": int(len(x)),
    }


def _ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    if len(probs) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (probs > lo) & (probs <= hi) if b > 0 else (probs >= lo) & (probs <= hi)
        if not m.any():
            continue
        ece += (m.sum() / n) * abs(labels[m].mean() - probs[m].mean())
    return float(ece)


# ----------------------------- core per-set F1 -----------------------------
def _set_f1_scores(records: list[dict], thr: float, mode: str) -> list[float]:
    """Per-query F1@thr (for the macro average). mode ∈ {oracle, topgt, decoded}."""
    f1s: list[float] = []
    for rec in records:
        pred, scores, gt, M = rec["pred"], rec["scores"], rec["gt"], rec["M"]
        if M == 0:
            f1s.append(1.0 if _decode_count(scores) == 0 else 0.0)
            continue
        order = rec["order"]
        if mode == "oracle":
            tp, _ = _one_to_one(pred, gt, thr)
            f1s.append(tp / M)
        elif mode == "topgt":
            sel = pred[order[:M]]
            tp, _ = _one_to_one(sel, gt, thr)
            f1s.append(tp / M)
        elif mode == "decoded":
            nhat = rec["nhat"]
            sel = pred[order[:nhat]]
            tp, _ = _one_to_one(sel, gt, thr)
            f1s.append(_safe_prf(tp, nhat - tp, M - tp)[2])
        else:
            raise ValueError(mode)
    return f1s


def _macro(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _subset_metrics(records: list[dict], tious: Iterable[float]) -> dict[str, Any]:
    """All three-mode metrics on one (possibly bucketed) set of records."""
    out: dict[str, Any] = {"queries": len(records)}
    if not records:
        return out
    for tag, mode in (("oracle", "oracle"), ("top_gt_count", "topgt"), ("decoded", "decoded")):
        out[tag] = {f"f1@{t}": _macro(_set_f1_scores(records, t, mode)) for t in tious}
    # selection gaps at each tIoU
    out["selection_gap_oracle_minus_topgt"] = {
        f"f1@{t}": out["oracle"][f"f1@{t}"] - out["top_gt_count"][f"f1@{t}"] for t in tious
    }
    out["selection_gap_oracle_minus_decoded"] = {
        f"f1@{t}": out["oracle"][f"f1@{t}"] - out["decoded"][f"f1@{t}"] for t in tious
    }
    # EtF1: F1 counts only when the decoded count == M, otherwise 0; averaged over (thr, query)
    etf1_vals: list[float] = []
    for rec in records:
        M = rec["M"]
        nhat = rec["nhat"]
        for t in tious:
            if nhat != M:
                etf1_vals.append(0.0)
                continue
            if M == 0:
                etf1_vals.append(1.0)
                continue
            tp, _ = _one_to_one(rec["pred"][rec["order"][:nhat]], rec["gt"], t)
            etf1_vals.append(_safe_prf(tp, nhat - tp, M - tp)[2])
    out["etf1"] = _macro(etf1_vals)
    # Recall@10 (top-10 by presence; a GT covered if any top-10 pred hits it at thr)
    for t in tious:
        rec_vals = []
        for rec in records:
            M = rec["M"]
            if M == 0:
                continue
            sel = rec["pred"][rec["order"][:10]]
            if len(sel) == 0:
                rec_vals.append(0.0); continue
            iou = pairwise_iou_1d(sel, rec["gt"])  # [<=10, M]
            rec_vals.append(float((iou.max(axis=0) >= t).mean()))
        out.setdefault("recall@10", {})[f"@{t}"] = _macro(rec_vals)
    # mean tIoU (candidate quality: best score-free one-to-one over all K vs M)
    all_ious: list[float] = []
    for rec in records:
        all_ious.extend(_best_matched_ious(rec["pred"], rec["gt"]))
    out["mean_tiou_oracle"] = float(np.mean(all_ious)) if all_ious else 0.0
    # mean tIoU (decoded set matched pairs)
    dec_ious: list[float] = []
    for rec in records:
        sel = rec["pred"][rec["order"][:rec["nhat"]]]
        dec_ious.extend(_best_matched_ious(sel, rec["gt"]))
    out["mean_tiou_decoded"] = float(np.mean(dec_ious)) if dec_ious else 0.0
    # count metrics (decoded N_hat vs M)
    errs = np.asarray([rec["nhat"] - rec["M"] for rec in records], dtype=np.float64)
    out["count_mae"] = float(np.mean(np.abs(errs)))
    out["count_bias"] = float(np.mean(errs))
    out["count_exact_acc"] = float(np.mean(errs == 0))
    return out


# ----------------------------- top-level -----------------------------
def evaluate_v4(raw_predictions: list[RawPrediction], tiou_thresholds: Iterable[float] = TIOUS) -> dict[str, Any]:
    tious = list(tiou_thresholds)
    records: list[dict] = []
    for rp in raw_predictions:
        scores = np.asarray(rp.scores, dtype=np.float64)
        pred = np.asarray(rp.intervals, dtype=np.float64)
        gt = np.asarray(rp.targets, dtype=np.float64).reshape(-1, 2)
        order = np.argsort(-scores, kind="stable")
        records.append({
            "pred": pred, "scores": scores, "gt": gt, "M": int(len(gt)),
            "order": order, "nhat": _decode_count(scores),
            "duration": float(rp.duration),
        })

    metrics: dict[str, Any] = {
        "queries": len(records),
        "tiou_thresholds": tious,
        "num_slots_cap": NUM_SLOTS_CAP,
    }
    metrics["overall"] = _subset_metrics(records, tious)

    # ---- correlations / calibration (pooled) ----
    sum_scores = [float(rec["scores"].sum()) for rec in records]
    gt_counts = [float(rec["M"]) for rec in records]
    metrics["sum_sigmoid_vs_gt_count"] = _corr(sum_scores, gt_counts)

    slot_scores: list[float] = []
    slot_maxiou: list[float] = []
    slot_matched_label: list[int] = []  # 1 if slot matched a GT at IoU>=0.5 via one-to-one
    for rec in records:
        pred, scores, gt = rec["pred"], rec["scores"], rec["gt"]
        if len(gt) == 0:
            miou = np.zeros(len(pred))
        else:
            miou = pairwise_iou_1d(pred, gt).max(axis=1)  # [K]
        slot_scores.extend(scores.tolist())
        slot_maxiou.extend(miou.tolist())
        labels = np.zeros(len(pred), dtype=np.int64)
        if len(gt) > 0:
            _, pairs = _one_to_one(pred, gt, 0.5)
            for pi, gj, v in pairs:
                if v >= 0.5:
                    labels[pi] = 1
        slot_matched_label.extend(labels.tolist())

    ss = np.asarray(slot_scores); mi = np.asarray(slot_maxiou); ml = np.asarray(slot_matched_label)
    metrics["presence_vs_matched_iou"] = _corr(slot_scores, slot_maxiou)
    good = ss[mi >= 0.5]; bad = ss[mi < 0.1]
    metrics["presence_score_gap_iouband"] = {
        "good_mean(iou>=0.5)": float(good.mean()) if good.size else None,
        "bad_mean(iou<0.1)": float(bad.mean()) if bad.size else None,
        "gap": float(good.mean() - bad.mean()) if (good.size and bad.size) else None,
        "n_good": int(good.size), "n_bad": int(bad.size),
    }
    matched = ss[ml == 1]; unmatched = ss[ml == 0]
    metrics["presence_score_gap_matched"] = {
        "matched_mean": float(matched.mean()) if matched.size else None,
        "unmatched_mean": float(unmatched.mean()) if unmatched.size else None,
        "gap": float(matched.mean() - unmatched.mean()) if (matched.size and unmatched.size) else None,
        "n_matched": int(matched.size), "n_unmatched": int(unmatched.size),
    }
    # per-slot presence calibration (label = matched@0.5); meaningful without empty queries
    metrics["presence_calibration_perslot"] = {
        "brier": float(np.mean((ss - ml) ** 2)) if ss.size else None,
        "ece_10bin": _ece(ss, ml.astype(np.float64)) if ss.size else None,
        "n_slots": int(ss.size),
        "positive_rate": float(ml.mean()) if ss.size else None,
    }

    # ---- buckets ----
    def dur_bucket(d: float) -> str:
        if d <= 128: return "D<=128"
        if d <= 256: return "128<D<=256"
        if d <= 512: return "256<D<=512"
        return "D>512"

    def cnt_bucket(m: int) -> str:
        if m <= 2: return "M=1-2"
        if m <= 5: return "M=3-5"
        if m <= 10: return "M=6-10"
        return "M=11-32"

    metrics["buckets"] = {"duration": {}, "count": {}}
    for name in ("D<=128", "128<D<=256", "256<D<=512", "D>512"):
        subset = [r for r in records if dur_bucket(r["duration"]) == name]
        metrics["buckets"]["duration"][name] = _subset_metrics(subset, tious)
    for name in ("M=1-2", "M=3-5", "M=6-10", "M=11-32"):
        subset = [r for r in records if cnt_bucket(r["M"]) == name]
        metrics["buckets"]["count"][name] = _subset_metrics(subset, tious)

    return metrics


# ----------------------------- reporting -----------------------------
def _fmt_modes(sub: dict[str, Any], tious: list[float]) -> list[str]:
    lines = []
    for tag in ("oracle", "top_gt_count", "decoded"):
        if tag in sub:
            vals = "  ".join(f"F1@{t}={sub[tag][f'f1@{t}']*100:5.2f}" for t in tious)
            lines.append(f"    {tag:14s} {vals}")
    if "etf1" in sub:
        lines.append(f"    EtF1={sub['etf1']*100:.3f}  mean_tIoU(oracle)={sub.get('mean_tiou_oracle',0)*100:.2f} "
                     f"decoded={sub.get('mean_tiou_decoded',0)*100:.2f}  "
                     f"CountMAE={sub.get('count_mae',0):.3f} exact={sub.get('count_exact_acc',0)*100:.2f}%")
    return lines


def format_v4_report(metrics: dict[str, Any], title: str = "") -> str:
    tious = metrics["tiou_thresholds"]
    L = [f"=== 3-way evaluator {title} (queries={metrics['queries']}) ==="]
    L.append("[OVERALL]")
    L += _fmt_modes(metrics["overall"], tious)
    ov = metrics["overall"]
    for t in tious:
        L.append(f"    sel_gap O-B@{t}={ov['selection_gap_oracle_minus_topgt'][f'f1@{t}']*100:5.2f}  "
                 f"O-C@{t}={ov['selection_gap_oracle_minus_decoded'][f'f1@{t}']*100:5.2f}")
    c = metrics["sum_sigmoid_vs_gt_count"]
    L.append(f"[COUNT] sum(sigmoid) vs GT count: pearson={c['pearson']} spearman={c['spearman']}")
    pg = metrics["presence_score_gap_matched"]
    L.append(f"[PRESENCE] matched-unmatched gap={pg['gap']} | iou-band gap={metrics['presence_score_gap_iouband']['gap']}")
    pc = metrics["presence_calibration_perslot"]
    L.append(f"[CALIB] per-slot Brier={pc['brier']} ECE10={pc['ece_10bin']} pos_rate={pc['positive_rate']}")
    piou = metrics["presence_vs_matched_iou"]
    L.append(f"[PRESENCE-IoU corr] pearson={piou['pearson']} spearman={piou['spearman']}")
    L.append("[BUCKETS: duration]")
    for name, sub in metrics["buckets"]["duration"].items():
        if sub.get("queries", 0) == 0:
            L.append(f"  {name}: (empty)"); continue
        L.append(f"  {name} (n={sub['queries']}):")
        L += _fmt_modes(sub, tious)
    L.append("[BUCKETS: GT count]")
    for name, sub in metrics["buckets"]["count"].items():
        if sub.get("queries", 0) == 0:
            L.append(f"  {name}: (empty)"); continue
        L.append(f"  {name} (n={sub['queries']}):")
        L += _fmt_modes(sub, tious)
    return "\n".join(L)
