#!/usr/bin/env python3
"""Write eval_videos.jsonl and train_videos.jsonl with the source archive of every video.

Input: release/_work/provenance.jsonl (provenance.py), the sha256 of every video (eval: existing list,
train: release/_work/train_sha256.jsonl).  Each row: video, bytes, sha256, fingerprint, [scopes],
source = {"repo": Hub dataset, "job": key in fetch_videos.SOURCES, "file": archive file or pattern}.
"""
import collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/fetch_videos.py
import layout as L  # noqa: E402
import fetch_videos as F  # noqa: E402

NATURAL = {  # folder -> the source one would expect; preferred when a video is in several archives
    "videos/omtg_bench": ["omtg_bench"], "videos/st_evidence_gen": ["st_evidence"], "videos/eg_vqa": ["eg_vqa"],
    "videos/activitynet": ["activitynet", "eg_vqa"], "videos/captaincook4d": ["captaincook4d"], "videos/holoassist": ["holoassist"],
    "videos/longvale/test": ["longvale_test"], "videos/longvale/train": ["longvale_train"], "videos/qvhighlights": ["qvhighlights"],
    "videos/coin": ["coin"], "videos/timelens100k": ["timelens"], "videos/omtg56k/sft": ["omtg56k_sft", "omtg56k_rl"],
    "videos/omtg56k/rl": ["omtg56k_rl", "omtg56k_sft"], "videos/soccer_gmr": ["soccer_moments", "soccer_wc2022"],
}


def folder_of(video):
    parts = video.split("/")
    return "/".join(parts[:3]) if parts[1] in ("longvale", "omtg56k") else "/".join(parts[:2])


def main():
    found = collections.defaultdict(list)
    for line in (L.STAGE / "_work/provenance.jsonl").open():
        row = json.loads(line)
        found[row["video"]].append((row["job"], row["file"]))

    def source(video):
        options = sorted(set(found[video]))
        assert options, f"no source archive for {video}"
        for job in NATURAL[folder_of(video)]:
            for candidate in options:
                if candidate[0] == job:
                    return {"repo": F.SOURCES[job]["repo"], "job": job, "file": candidate[1]}
        job, file = options[0]
        return {"repo": F.SOURCES[job]["repo"], "job": job, "file": file}

    stats = {}
    stage = L.STAGE / "GAM_eval_dataset"
    rows = [json.loads(line) for line in (stage / "eval_videos.jsonl").open()]
    for row in rows:
        row["source"] = source(row["video"])
    (stage / "eval_videos.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    stats["eval"] = collections.Counter((folder_of(r["video"]), r["source"]["job"]) for r in rows)

    stage = L.STAGE / "GAM_train_dataset"
    videos = L.videos_of(L.load_plans(set(L.scope_objects("train"))).values())
    sha = {}
    for line in (L.STAGE / "_work/train_sha256.jsonl").open():
        row = json.loads(line); sha[row["video"]] = row["sha256"]
    rows = [{"video": v, "bytes": videos[v][0], "sha256": sha[v], "fingerprint": videos[v][1], "source": source(v)} for v in sorted(videos)]
    (stage / "train_videos.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (stage / "train_video_shards.jsonl").unlink(missing_ok=True)
    stats["train"] = collections.Counter((folder_of(r["video"]), r["source"]["job"]) for r in rows)
    for name, table in stats.items():
        print(f"== {name}: {sum(table.values())} videos")
        for (folder, job), count in sorted(table.items()):
            print(f"   {folder:24s} <- {job:16s} {count:6d}")


if __name__ == "__main__":
    main()
