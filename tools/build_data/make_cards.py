#!/usr/bin/env python3
"""Write the data cards (README.md) of release/GAM_eval_dataset and release/GAM_train_dataset.

Run after write_video_lists.py.  Numbers come from the staged metadata; which evaluation videos the
Hub repository stores is read from the Hub, sizes of the source archives from their repositories.
"""
import collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/fetch_videos.py
import layout as L  # noqa: E402
import fetch_videos as F  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402

TOKENS = {"gam": "HF_TOKEN", "soccer": "HF_TOKEN_SOCCER"}  # env variables; the second one may read diiiA22B9S/Soccer-GMR
EVAL = L.STAGE / "GAM_eval_dataset"
TRAIN = L.STAGE / "GAM_train_dataset"
SETS = [  # scope, moments per query, annotations from, videos from
    ("activitynet", "one", "`TencentARC/TimeLens-Bench` (`activitynet-timelens.json`)", "`friedrichor/ActivityNet_Captions` (3 fps, 224 px)"),
    ("qvhighlights", "one", "`TencentARC/TimeLens-Bench` (`qvhighlights-timelens.json`)", "`yeliudev/VideoMind-Dataset` (`qvhighlights/videos_3fps_480_noaudio`)"),
    ("longvale", "one", "`ttgeng233/LongVALE` (evaluation split)", "`ttgeng233/LongVALE` (`raw_videos_test`)"),
    ("coin", "one", "COIN (testing split)", "`yeliudev/VideoMind-Dataset` (`coin/videos`)"),
    ("procobject", "403 queries with one, 408 with several", "`BrightGuo/ProcObject-10K` (testing)",
     "`SabrianLinnn/captain_cook_4d` (360p), `hyf015/holoassist` (pitch-shifted videos), COIN"),
    ("omtg_bench", "two or more", "`insomnia7/omtg_bench`", "`insomnia7/omtg_bench`"),
    ("soccer", "544 queries with one or more, 492 with none", "`diiiA22B9S/Soccer-GMR` (test)", "`diiiA22B9S/Soccer-GMR`"),
    ("st_evidence_gen", "two or more", "`Salesforce/ST-Evidence-Bench` (`st_evidence_gen`)", "`Salesforce/ST-Evidence-Bench` (`videos_6fps.zip`)"),
    ("eg_vqa", "two or more", "`lphuang33/EG-VQA` (test)", "`lphuang33/EG-VQA`"),
]
TRAIN_SOURCES = [  # label, annotation sources
    ("OMTG-56K, SFT split", ["omtg_sft"]), ("OMTG-56K, RL split", ["omtg_rl"]),
    ("TimeLens-100K: CosMo-Cap", ["timelens_cosmo_cap"]), ("TimeLens-100K: InternVid-VTime", ["timelens_internvid_vtime"]),
    ("TimeLens-100K: DiDeMo", ["timelens_didemo"]), ("TimeLens-100K: QuerYD", ["timelens_queryd"]),
    ("TimeLens-100K: HiREST", ["timelens_hirest", "timelens_hirest_step", "timelens_hirest_grounding"]),
    ("LongVALE", ["longvale"]), ("COIN", ["coin"]), ("ActivityNet Captions", ["activitynet_captions"]),
    ("QVHighlights (train and val)", ["qvhighlights"]), ("ProcObject-10K", ["procobject"]), ("Soccer-GMR", ["soccer_gmr"]),
]
OBJECT_FIELDS = """| Field | Meaning |
| --- | --- |
| `video` | video file, relative to the data folder |
| `raw_size_bytes`, `raw_content_fingerprint` | byte size and `sha256(first 256 KiB + last 256 KiB + size)` of that file |
| `clip_start`, `clip_end` | clip boundaries in seconds; `null` for a whole video |
| `source_frame_start`, `source_frame_end_exclusive` | frame window that is sampled |
| `cached_T` | number of time steps (one per 0.5 s); `2 × T` frames are sampled uniformly from the window |
| `resized_height`, `resized_width` | frame size fed to the vision tower |
| `native_height`, `native_width`, `native_fps`, `native_total_frames` | properties of the video file |
| `global_indices_sha256` | checksum of the sampled frame indices |"""


def folder_of(video):
    parts = video.split("/")
    return "/".join(parts[:3]) if parts[1] in ("longvale", "omtg56k", "timelens100k") else "/".join(parts[:2])


def archive_sizes():
    """{(job, file or pattern): bytes} of every source archive, read from the Hub."""
    import os
    sizes, tokens = {}, {k: os.environ.get(v) or os.environ.get("HF_TOKEN") for k, v in TOKENS.items()}
    for job, source in F.SOURCES.items():
        os.environ["HF_TOKEN"] = tokens["soccer" if "Soccer" in source["repo"] else "gam"] or ""
        F.remote_files.__defaults__[0].clear()
        files = F.remote_files(job)
        for unit, names in F.units_of(job, files):
            sizes[(job, unit)] = sum(files[n] for n in names)
    if tokens["gam"]:
        os.environ["HF_TOKEN"] = tokens["gam"]
    else:
        os.environ.pop("HF_TOKEN", None)
    return sizes


def source_table(rows, sizes):
    """Per source dataset: the archives the given videos need."""
    need = collections.defaultdict(lambda: [set(), 0, 0])
    for row in rows:
        source = row["source"]
        item = need[source["repo"]]
        item[0].add((source["job"], source["file"])); item[1] += 1; item[2] += row["bytes"]
    lines = []
    for repo in sorted(need, key=lambda r: -need[r][2]):
        units, count, size = need[repo]
        archive = sum(sizes[u] for u in units)
        names = sorted({F.SOURCES[job]["pattern"] if len([u for u in units if u[0] == job]) > 3 else file for job, file in units})
        lines.append(f"| `{repo}` | {', '.join('`' + n + '`' for n in names[:6])}{' …' if len(names) > 6 else ''} | {archive / 1e9:.1f} GB | {count:,} | {size / 1e9:.1f} GB |")
    return lines, sum(sizes[u] for item in need.values() for u in item[0])


def eval_card(sizes):
    api = HfApi()
    try:
        hosted = {item.path: item.size for item in api.list_repo_tree("King477/GAM_eval_dataset", path_in_repo="videos", repo_type="dataset", recursive=True)
                  if getattr(item, "size", None) is not None}
    except Exception as error:  # noqa: BLE001 -- 404: the repository stores no videos
        assert "404" in str(error), error
        hosted = {}
    rows = [json.loads(line) for line in (EVAL / "eval_videos.jsonl").open()]
    total_bytes = sum(r["bytes"] for r in rows)
    summary = json.loads((EVAL / "eval_summary.json").read_text())
    here = lambda row: hosted.get(row["video"]) == row["bytes"]
    set_rows = []
    for scope, moments, _, _ in SETS:
        mine = [r for r in rows if scope in r["scopes"]]
        folders = sorted({folder_of(r["video"]) for r in mine}, key=lambda f: -sum(1 for r in mine if folder_of(r["video"]) == f))
        stored = sum(here(r) for r in mine)
        state = "all" if stored == len(mine) else ("none" if stored == 0 else f"{stored:,} of {len(mine):,}")
        set_rows.append(f"| `{scope}` | {summary[scope]['queries']:,} | {len(mine):,} | {sum(r['bytes'] for r in mine) / 1e9:.1f} GB | {moments} | "
                        f"{', '.join('`' + f + '`' for f in folders)} |" + (f" {state} |" if hosted else ""))
    absent = [r for r in rows if not here(r)]
    lines, archive_total = source_table(absent, sizes)
    stored_bytes = sum(r["bytes"] for r in rows if here(r))
    total_bytes = sum(r["bytes"] for r in rows)
    if hosted and not absent:
        lines, archive_total = source_table(rows, sizes)
        intro = f"""This repository stores the annotations, the frame-sampling plans, a checksum list of every video and
all {len(rows):,} videos ({total_bytes / 1e9:.1f} GB, under `videos/`): the exact files the reported results were computed on."""
        steps = """1. downloads the annotations, plans, lists and scripts of this repository into `data/`,
2. downloads the videos (`data/videos/...`, `.mp4`, some `.mkv`) and compares byte size and fingerprint
   of every video with `eval_videos.jsonl`.

The videos come from these public source datasets. `python data/scripts/fetch_videos.py --data-root data`
(without `--repo`) rebuilds them from there instead; it downloads the archives below and writes only
files whose byte size and fingerprint match:"""
        closing = (f"Disk: {total_bytes / 1e9:.0f} GB of videos. `--scopes` limits the download to the chosen sets.\n"
                   "With the GAM code, `python scripts/download.py eval` does the same.")
        header = "| Set (`<scope>`) | Queries | Videos | Size | Moments per query | Videos in |\n| --- | ---: | ---: | ---: | --- | --- |"
        video_row = "| `videos/<dataset>/...` | the videos (`.mp4`, some `.mkv`) |\n"
        set_rows = [r.rsplit(" all |", 1)[0] if r.endswith(" all |") else r for r in set_rows]
    elif hosted:
        intro = f"""This repository stores the annotations, the frame-sampling plans, a checksum list of every video and
{len(rows) - len(absent):,} of the videos ({stored_bytes / 1e9:.1f} GB). `download.sh` gets the other {len(absent):,} videos
({sum(r['bytes'] for r in absent) / 1e9:.1f} GB) from their public source datasets on the Hub and checks every file, so the result is the
exact set of files the reported results were computed on."""
        steps = """1. downloads the annotations, plans, lists and scripts of this repository into `data/`,
2. downloads the videos this repository stores,
3. runs `scripts/fetch_videos.py` for the rest: it downloads the source archives listed below into
   `data/_archives`, writes the needed members to `data/videos/...` and compares byte size and
   fingerprint of every video with `eval_videos.jsonl`. A file that does not match is not written.

Source archives needed for the videos that are not stored here:"""
        closing = (f"In total {archive_total / 1e9:.0f} GB of archives are downloaded for these {len(absent):,} videos; `--delete-archives` removes each\n"
                   "archive after it was read. With the GAM code, `python scripts/download.py eval` does the same.")
        header = "| Set (`<scope>`) | Queries | Videos | Size | Moments per query | Videos in | Stored here |\n| --- | ---: | ---: | ---: | --- | --- | --- |"
        video_row = "| `videos/<dataset>/...` | the stored videos (`.mp4`, some `.mkv`) |\n"
    else:
        intro = """This repository stores the annotations, the frame-sampling plans and a checksum list of every video.
The videos themselves are not stored here: `download.sh` gets them from their public source datasets
on the Hub and checks every file, so the result is the exact set of files the reported results were
computed on."""
        steps = """1. downloads the annotations, plans, lists and scripts of this repository into `data/`,
2. runs `scripts/fetch_videos.py`: it downloads the source archives listed below into `data/_archives`,
   writes the needed members to `data/videos/...` (`.mp4`, some `.mkv`) and compares byte size and
   fingerprint of every video with `eval_videos.jsonl`. A file that does not match is not written.
"""
        closing = (f"Disk: {total_bytes / 1e9:.0f} GB of videos plus {archive_total / 1e9:.0f} GB of archives; `--delete-archives` removes each archive after it\n"
                   "was read, and `--scopes` limits the download to the archives of the chosen sets. `diiiA22B9S/Soccer-GMR` is a\n"
                   "gated repository: request access on its page first. With the GAM code, `python scripts/download.py eval`\ndoes the same.")
        header = "| Set (`<scope>`) | Queries | Videos | Size | Moments per query | Videos in |\n| --- | ---: | ---: | ---: | --- | --- |"
        video_row = ""
    text = f"""---
license: other
pretty_name: GAM evaluation sets
tags:
- video-temporal-grounding
- moment-retrieval
- video
configs:
{chr(10).join(f"- config_name: {scope}{chr(10)}  data_files: annotations/{scope}.jsonl" for scope, _, _, _ in SETS)}
---

# GAM evaluation sets

The nine video temporal grounding benchmarks used to evaluate GAM, in one layout: {sum(v['queries'] for v in summary.values()):,} queries on
{len(rows):,} videos ({sum(r['bytes'] for r in rows) / 1e9:.1f} GB). Each query comes with the time intervals in which it happens.

{intro}

Code: [GAM](https://github.com/huzhengyu477/GAM). Checkpoints: `King477/GAM_0.8B_high`.
Training set: `King477/GAM_train_dataset` (same layout).

## Download

```bash
hf download King477/GAM_eval_dataset download.sh --repo-type dataset --local-dir .
bash download.sh data                                      # everything
bash download.sh data --scopes omtg_bench st_evidence_gen  # only some sets
bash download.sh data --dry-run                            # show what would be downloaded
```

`download.sh` needs Python with `huggingface_hub` and a login that can read this repository
(`hf auth login` or `HF_TOKEN`). It

{steps}

| Source dataset | Files | Archive size | Videos taken | Their size |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(lines)}

{closing}

## Evaluation sets

{header}
{chr(10).join(set_rows)}

ProcObject is scored as two settings (single moment, multiple moments), which gives the ten settings
of the result tables. The 129 ProcObject videos are long recordings; its 811 queries refer to 236
clips of them.

## Files

| Path | Content |
| --- | --- |
| `download.sh` | downloads everything into one folder (see above) |
| `scripts/fetch_videos.py` | downloads and verifies the videos (from this repository or from the source datasets) |
| `scripts/build_data/` | the scripts that built this repository from the original training package (a record; not needed to use the data) |
| `annotations/<scope>.jsonl` | one query per line |
| `mappings/<scope>.npz`, `.json` | `sample_id` → `object_id`, and the number of time steps `T` of each object |
| `objects/<scope>.jsonl` | one visual object per line: video file, byte size, fingerprint, frame-sampling plan |
| `index/<scope>.jsonl` | convenience table: `sample_id`, `object_id`, `video`, `clip_start`, `clip_end` |
| `eval_videos.jsonl` | every video: path, bytes, sha256, fingerprint, the sets that use it, the source archive that contains it |
| `eval_summary.json` | counts and annotation sha256 per set |
{video_row}
### Annotation fields

| Field | Meaning |
| --- | --- |
| `sample_id` | identifier of the query; joins `mappings/` and `index/` |
| `video_id` | identifier of the video (or clip) |
| `query` | the text query |
| `intervals_sec` | ground-truth intervals `[start, end]` in seconds; for a clip, seconds from the clip start |
| `num_moments` | number of ground-truth intervals (0 for the Soccer-GMR queries without a moment) |
| `video_duration` | duration of the video (or clip) in seconds |

Some sets carry extra fields of their source (`qid`, `source_split`, `video_path`, …). `video_path`,
where present, is the video path relative to the data folder.

### Object fields (`objects/<scope>.jsonl`)

Each line is `{{"object_id": ..., "plan": {{...}}}}`. An object is one video, or one clip of a video, with
the frame sampling used by GAM. The main `plan` fields:

{OBJECT_FIELDS}

## Use

With the GAM code (the first evaluation checks every video and writes the local manifest):

```bash
python scripts/download.py eval            # into data_root of configs/paths.yaml
python scripts/evaluate.py --name epoch3 --checkpoint checkpoints/checkpoint_epoch3.pt
```

Without it, each annotation line can be joined to its video through `index/`:

```python
import json

scope = "omtg_bench"
video_of = {{}}
for line in open(f"index/{{scope}}.jsonl"):
    row = json.loads(line)
    video_of[row["sample_id"]] = (row["video"], row["clip_start"], row["clip_end"])

for line in open(f"annotations/{{scope}}.jsonl"):
    query = json.loads(line)
    video, clip_start, clip_end = video_of[query["sample_id"]]
    print(video, query["query"], query["intervals_sec"])
    break
```

## Sources

| Set | Annotations | Videos |
| --- | --- | --- |
{chr(10).join(f"| `{scope}` | {ann} | {vid} |" for scope, _, ann, vid in SETS)}

No video is re-encoded: every file is byte-identical to the member of its source archive. Each source
keeps its own license and terms of use. Soccer-GMR is distributed by its authors under an agreement
that does not allow redistribution: access to this repository is granted only to the authors of GAM.
Anyone else gets the videos from the source datasets (`scripts/fetch_videos.py` without `--repo`).

## Overlap with the training set

Some evaluation videos are also training videos of `King477/GAM_train_dataset` (same file, compared by
path, size and fingerprint):

| Set | Evaluation videos also used for training | Queries on those videos | Queries whose text also appears in training on the same video |
| --- | ---: | ---: | ---: |
| `qvhighlights` | 1,511 of 1,511 | 1,541 of 1,541 | 679 |
| `activitynet` | 1,386 of 1,453 | 4,294 of 4,489 | 547 |
| `coin` | 148 of 2,419 | 548 of 9,442 | 0 |
| `procobject` | 20 of 129 | 49 of 811 | 0 |
| the other five sets | 0 | 0 | 0 |

The training set contains the QVHighlights `train` and `val` splits and ActivityNet Captions videos that
the TimeLens-Bench versions of these two benchmarks also use. The overlapping COIN evaluation videos
carry ProcObject-10K or HiREST training queries, and the overlapping ProcObject evaluation videos carry
COIN training queries; the query texts differ. No evaluation `sample_id` appears in the training set.

## Changes to the source annotations

Absolute file paths of the machine the data was prepared on were removed from four annotation files
(`omtg_bench`, `soccer`, `st_evidence_gen`, `eg_vqa`): `video_path` now holds the path relative to the
data folder and `feature_path` was dropped. Queries, intervals and identifiers are unchanged. The other
five annotation files are unchanged. `eval_summary.json` records both checksums.
"""
    (EVAL / "README.md").write_text(text)
    return len(absent), archive_total


def train_card(sizes):
    index = [json.loads(line) for line in (TRAIN / "index/train.jsonl").open()]
    source_of = {}
    for line in (TRAIN / "annotations/train.jsonl").open():
        row = json.loads(line); source_of[row["sample_id"]] = row["source"]
    queries, objects, videos = collections.Counter(), collections.defaultdict(set), collections.defaultdict(set)
    for row in index:
        source = source_of[row["sample_id"]]
        queries[source] += 1; objects[source].add(row["object_id"]); videos[source].add(row["video"])
    files = [json.loads(line) for line in (TRAIN / "train_videos.jsonl").open()]
    size_of = {row["video"]: row["bytes"] for row in files}
    assert {s for _, sources in TRAIN_SOURCES for s in sources} == set(queries)
    source_rows = []
    for label, sources in TRAIN_SOURCES:
        vids = set().union(*[videos[s] for s in sources])
        source_rows.append(f"| {label} | {sum(queries[s] for s in sources):,} | {len(set().union(*[objects[s] for s in sources])):,} | "
                           f"{len(vids):,} | {sum(size_of[v] for v in vids) / 1e9:.1f} GB |")
    folders = collections.defaultdict(lambda: [0, 0])
    for row in files:
        folders[folder_of(row["video"])][0] += 1; folders[folder_of(row["video"])][1] += row["bytes"]
    folder_rows = [f"| `{f}` | {n:,} | {b / 1e9:.1f} GB |" for f, (n, b) in sorted(folders.items())]
    lines, archive_total = source_table(files, sizes)
    total = sum(size_of.values())
    shards = {row["shard"] for row in files}
    text = f"""---
license: other
pretty_name: GAM training set
tags:
- video-temporal-grounding
- moment-retrieval
- video
configs:
- config_name: train
  data_files: annotations/train.jsonl
---

# GAM training set

The training set of GAM, a video temporal grounding model: {len(index):,} queries on {len(files):,} videos
({total / 1e9:,.0f} GB). Each query comes with the time intervals in which it happens.

This repository stores the annotations, the frame-sampling plans, a checksum list of every video and
all videos, packed into {len(shards)} tar shards of up to 10 GB (`video_shards/<folder>-NNNN.tar`, one series per
video folder): the exact files the released checkpoints were trained on.

Code: [GAM](https://github.com/huzhengyu477/GAM). Checkpoints: `King477/GAM_0.8B_high`.
Evaluation sets: `King477/GAM_eval_dataset` (same layout).

## Download

```bash
hf download King477/GAM_train_dataset download.sh --repo-type dataset --local-dir .
bash download.sh data                                  # everything
bash download.sh data --folders videos/soccer_gmr      # only some video folders
bash download.sh data --dry-run                        # show what would be downloaded
```

`download.sh` needs Python with `huggingface_hub` and a login that can read this repository
(`hf auth login` or `HF_TOKEN`). It

1. downloads the annotations, plans, lists and scripts of this repository into `data/`,
2. runs `scripts/fetch_videos.py`: it downloads the shards that hold the wanted videos into
   `data/_archives`, unpacks them to `data/videos/...` and compares byte size and fingerprint of every
   video with `train_videos.jsonl`. A file that does not match is not written.

Disk: {total / 1e12:.2f} TB of videos plus the shards; `--delete-archives` removes each shard after it was
unpacked, and `--folders` downloads only the shards of the chosen folders.
With the GAM code, `python scripts/download.py train` does the same.

The videos come from these public source datasets. `python data/scripts/fetch_videos.py --data-root data`
(without `--repo`) rebuilds them from there instead; it downloads the archives below
({archive_total / 1e12:.2f} TB) and writes only files whose byte size and fingerprint match:

| Source dataset | Files | Archive size | Videos taken | Their size |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(lines)}

## Sources

| Source | Queries | Video objects | Video files | Size |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(source_rows)}
| **Total** | **{len(index):,}** | **{len({row['object_id'] for row in index}):,}** | **{len(files):,}** | **{total / 1e9:,.1f} GB** |

A video object is one video, or one clip of a video, with its frame-sampling plan. Sources share some
video files (the two OMTG-56K splits share videos, and ProcObject-10K uses COIN videos), so the file
counts of the rows add up to more than the total.

## Files

| Path | Content |
| --- | --- |
| `download.sh` | downloads everything into one folder (see above) |
| `scripts/fetch_videos.py` | downloads and verifies the videos (from this repository or from the source datasets) |
| `scripts/build_data/` | the scripts that built this repository from the original training package (a record; not needed to use the data) |
| `video_shards/<folder>-NNNN.tar` | the videos; member names are their paths in the data folder (`videos/...`) |
| `annotations/train.jsonl` | one query per line |
| `mappings/train.npz`, `.json` | `sample_id` → `object_id`, and the number of time steps `T` of each object |
| `objects/train.jsonl` | one visual object per line: video file, byte size, fingerprint, frame-sampling plan |
| `index/train.jsonl` | convenience table: `sample_id`, `object_id`, `video`, `clip_start`, `clip_end` |
| `train_videos.jsonl` | every video: path, bytes, sha256, fingerprint, its shard here, the source archive that contains it |
| `train_summary.json` | counts and annotation sha256 |

After the download, the videos are in these folders:

| Folder | Videos | Size |
| --- | ---: | ---: |
{chr(10).join(folder_rows)}

### Annotation fields

| Field | Meaning |
| --- | --- |
| `sample_id` | identifier of the query; joins `mappings/` and `index/` |
| `source`, `source_split` | source dataset of the query and its split there |
| `video_id` | identifier of the video (or clip) |
| `query` | the text query |
| `intervals_sec` | ground-truth intervals `[start, end]` in seconds; for a clip, seconds from the clip start |
| `num_moments` | number of ground-truth intervals |
| `video_duration` | duration of the video (or clip) in seconds |

### Object fields (`objects/train.jsonl`)

Each line is `{{"object_id": ..., "plan": {{...}}}}`. An object is one video, or one clip of a video, with
the frame sampling used by GAM. The main `plan` fields:

{OBJECT_FIELDS}

## Use

```bash
python scripts/download.py train                      # GAM code; or: bash download.sh data
python scripts/train.py train --name gam_0p8b --gpus 8 --auto-resume
```

## Licenses

No video is re-encoded: every file is byte-identical to the member of its source archive. Each source
keeps its own license and terms of use. Soccer-GMR is distributed by its authors under an agreement
that does not allow redistribution: access to this repository is granted only to the authors of GAM.
Anyone else gets the videos from the source datasets (`scripts/fetch_videos.py` without `--repo`).

## Overlap with the evaluation sets

3,065 of the training videos are also evaluation videos of `King477/GAM_eval_dataset`: all 1,511
QVHighlights evaluation videos, 1,386 of the 1,453 ActivityNet evaluation videos, 148 COIN and 20
ProcObject evaluation videos. The card of the evaluation sets has the query-level numbers.
No `sample_id` is shared.
"""
    (TRAIN / "README.md").write_text(text)
    return archive_total


def main():
    sizes = archive_sizes()
    absent, eval_archives = eval_card(sizes)
    train_archives = train_card(sizes)
    print(f"eval: {absent} videos not stored on the Hub, {eval_archives / 1e9:.0f} GB of archives | train archives: {train_archives / 1e12:.2f} TB")


if __name__ == "__main__":
    main()
