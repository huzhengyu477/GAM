#!/usr/bin/env python3
"""Compare the predictions of two evaluation runs, set by set.
    python compare_predictions.py runs/full_epoch3/results runs_gam/verify_epoch3/results [datasets...]"""
import hashlib, json, sys
from pathlib import Path

a, b = Path(sys.argv[1]), Path(sys.argv[2])
names = sys.argv[3:] or sorted(p.parent.name for p in b.glob("*/frame_predictions.jsonl"))
for name in names:
    fa, fb = a / name / "frame_predictions.jsonl", b / name / "frame_predictions.jsonl"
    if not fb.exists():
        print(f"{name:16s} not finished"); continue
    same_bytes = hashlib.sha256(fa.read_bytes()).hexdigest() == hashlib.sha256(fb.read_bytes()).hexdigest()
    ra = {str(r["sample_id"]): r for r in map(json.loads, fa.open())}
    rb = {str(r["sample_id"]): r for r in map(json.loads, fb.open())}
    assert ra.keys() == rb.keys(), name
    slots = lambda r: [(s["start_idx"], s["end_idx"], s["score"]) for s in r["slots"]]
    differ = [k for k in ra if slots(ra[k]) != slots(rb[k]) or ra[k]["gt_frame_spans"] != rb[k]["gt_frame_spans"]]
    span_differ = [k for k in ra if [s[:2] for s in slots(ra[k])] != [s[:2] for s in slots(rb[k])]]
    worst = max((abs(x[2] - y[2]) for k in ra for x, y in zip(slots(ra[k]), slots(rb[k]))), default=0.0)
    other = [k for k in ra if {x: v for x, v in ra[k].items() if x != "slots"} != {x: v for x, v in rb[k].items() if x != "slots"}]
    print(f"{name:16s} queries {len(ra):6d} | file bytes identical: {same_bytes} | queries with different slots: {len(differ)} "
          f"(different intervals: {len(span_differ)}, largest score difference {worst:.2e}) | other fields differ: {len(other)}")
