#!/usr/bin/env python3
"""Build the metadata of a release dataset folder (and, for eval, hard-link its videos).

    python build_stage.py eval     # release/GAM_eval_dataset: 9 evaluation scopes + 7,911 videos
    python build_stage.py train    # release/GAM_train_dataset: metadata only (videos: extract_train_videos.py)

Written per scope: annotations/<scope>.jsonl, mappings/<scope>.{npz,json}, objects/<scope>.jsonl,
index/<scope>.jsonl; per repo: <repo>_summary.json and (eval) eval_videos.jsonl
(both lists are rewritten with the source of every video by write_video_lists.py).
Paths of the original cluster are replaced by paths relative to the dataset root.
"""
import argparse, collections, json, os, re, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout as L  # noqa: E402

# Check raw strings and serialized JSON for local file paths without listing usernames or mounts.
LOCAL_PATH = re.compile(r'(?:^|["\s=])/(?!/)[^/\s"]+/')


def clean_annotation(record, video):
    """Drop cluster paths from one annotation record; ``video_path`` becomes the relative video path."""
    out, changed = {}, False
    for key, value in record.items():
        if isinstance(value, str) and LOCAL_PATH.search(value):
            changed = True
            if key == "video_path":
                out[key] = video
            continue
        out[key] = value
    return out, changed


def build_scope(scope, stage, plans):
    source_ann = L.DATA / "annotations" / f"{scope}.jsonl"
    lines = [line for line in source_ann.read_text().splitlines() if line.strip()]
    records = [json.loads(line) for line in lines]
    with np.load(L.DATA / "mappings" / f"{scope}.npz", allow_pickle=False) as blob:
        object_of = dict(zip(blob["sample_id"].astype(str).tolist(), blob["object_id"].astype(str).tolist()))
        for key in blob.files:
            values = blob[key]
            if values.dtype.kind in "SU":
                assert not any(LOCAL_PATH.search(s) for s in values.astype(str, copy=False).flat), (scope, key)
    for sub in ("annotations", "mappings", "objects", "index"):
        (stage / sub).mkdir(parents=True, exist_ok=True)

    cleaned, touched = [], 0
    for record in records:
        video = L.canonical(plans[object_of[str(record["sample_id"])]])
        record, changed = clean_annotation(record, video)
        cleaned.append(record); touched += changed
    target_ann = stage / "annotations" / f"{scope}.jsonl"
    if touched:
        target_ann.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cleaned))
    else:
        shutil.copyfile(source_ann, target_ann)  # byte-identical to the packaged file
    digest = L.sha256_file(target_ann)

    shutil.copyfile(L.DATA / "mappings" / f"{scope}.npz", stage / "mappings" / f"{scope}.npz")
    side = json.loads((L.DATA / "mappings" / f"{scope}.json").read_text())
    (stage / "mappings" / f"{scope}.json").write_text(json.dumps({
        "annotation": f"annotations/{scope}.jsonl", "annotation_sha256": digest, "num_records": len(records),
        "cache_tag": side.get("cache_tag"),
        "note": "sample_id -> object_id index. shards/shard_index name the feature cache of the original run and "
                "are not used when videos are decoded online.",
    }, indent=2) + "\n")

    objects = list(dict.fromkeys(object_of[str(r["sample_id"])] for r in records))
    with (stage / "objects" / f"{scope}.jsonl").open("w") as handle:
        for oid in objects:
            row = json.dumps({"object_id": oid, "plan": L.release_plan(plans[oid])}, ensure_ascii=False)
            assert not LOCAL_PATH.search(row), row[:300]
            handle.write(row + "\n")
    with (stage / "index" / f"{scope}.jsonl").open("w") as handle:
        for record in cleaned:
            oid = object_of[str(record["sample_id"])]
            plan = plans[oid]
            handle.write(json.dumps({"sample_id": record["sample_id"], "object_id": oid, "video": L.canonical(plan),
                                     "clip_start": plan.get("clip_start"), "clip_end": plan.get("clip_end")},
                                    ensure_ascii=False) + "\n")
    text = target_ann.read_text()
    assert not LOCAL_PATH.search(text), f"cluster path left in {target_ann}"
    videos = L.videos_of(plans[o] for o in objects)
    return {"queries": len(records), "objects": len(objects), "videos": len(videos),
            "video_bytes": sum(size for size, _ in videos.values()), "annotation_sha256": digest,
            "annotation_sha256_original_package": L.sha256_file(source_ann), "annotation_lines_cleaned": touched}, videos


def link_eval_videos(stage, scopes, plans, videos):
    """Hard-link the verified local eval files (training/online/eval manifest) into videos/."""
    local = {}
    for scope in scopes:
        for line in (L.ROOT / "exp14-online-main/training/online/eval" / f"{scope}.objects.jsonl").open():
            row = json.loads(line)
            assert row["mode"] == "exact"
            local.setdefault(L.canonical(plans[row["object_id"]]), row["path"])
    assert set(local) == set(videos), (len(local), len(videos))

    def one(video):
        size, fingerprint = videos[video]
        source, target = local[video], stage / video
        assert os.stat(source).st_size == size and L.fingerprint_file(source, size) == fingerprint, source
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.link(source, target)
        return video, L.sha256_file(target)

    with ThreadPoolExecutor(48) as pool:
        return dict(pool.map(one, sorted(videos)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", choices=["eval", "train"])
    args = parser.parse_args()
    scopes = L.EVAL_SCOPES if args.repo == "eval" else ["train"]
    stage = L.STAGE / f"GAM_{args.repo}_dataset"
    needed = {o for scope in scopes for o in L.scope_objects(scope)}
    plans = L.load_plans(needed)
    summary, videos, scopes_of = {}, {}, collections.defaultdict(list)
    for scope in scopes:
        summary[scope], scope_videos = build_scope(scope, stage, plans)
        videos.update(scope_videos)
        for video in scope_videos:
            scopes_of[video].append(scope)
        print(scope, json.dumps(summary[scope]), flush=True)
    (stage / f"{args.repo}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.repo == "eval":
        digests = link_eval_videos(stage, scopes, plans, videos)
        with (stage / "eval_videos.jsonl").open("w") as handle:
            for video in sorted(videos):
                size, fingerprint = videos[video]
                handle.write(json.dumps({"video": video, "bytes": size, "sha256": digests[video],
                                         "fingerprint": fingerprint, "scopes": scopes_of[video]}) + "\n")
        print("videos linked:", len(digests), f"{sum(s for s, _ in videos.values()) / 1e9:.1f} GB", flush=True)
    print("stage:", stage)


if __name__ == "__main__":
    main()
