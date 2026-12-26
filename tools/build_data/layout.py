"""Shared definitions for building the GAM release datasets.

Every visual object of the packaged manifest (cache_generation/data/objects.jsonl) records the path its
video had on the original cluster.  The release replaces that path by one relative to the dataset
root, ``videos/<dataset>/<file>``.  CANONICAL maps the original folders to those dataset folders.
"""
import collections, hashlib, json, os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GAM_BUILD_ROOT", ".")).resolve()  # working folder of the original build (see README.md)
DATA = ROOT / "checkpoints/qwen3.5-0.8b-vtg-full/cache_generation/data"
STAGE = ROOT / "release"
EVAL_SCOPES = ["activitynet", "qvhighlights", "longvale", "coin", "procobject", "omtg_bench", "soccer",
               "st_evidence_gen", "eg_vqa"]
PATH_KEYS = ("raw_realpath", "original_raw_realpath", "raw_path")
FP = 262144

_D = "dataset/01-new-more-single-multi-range-dataset"
_FOLDERS = {  # Stable dataset folders, independent of the original mount point or user.
    "dataset/processed/omtg56k/videos/sft": "omtg56k/sft",
    "dataset/processed/omtg56k/videos/rl": "omtg56k/rl",
    "benchmark/omtg_bench/videos": "omtg_bench",
    f"{_D}/01-LongVALE/raw_videos/video_train_7240": "longvale/train",
    f"{_D}/01-LongVALE/raw_videos/video_test_1171": "longvale/test",
    "project/version3/Combine-ALL-data/extract-activitynet/videos/activitynet": "activitynet",
    f"{_D}/04-COIN/videos_extracted/videos": "coin",
    f"{_D}/07-QVHighlights/videos_3fps_480_noaudio": "qvhighlights",
    "project/version3/Combine-ALL-data/_timelens_prep/videos": "timelens100k",
    f"{_D}/06-ProcObject-10K/media/captaincook4d/resolution_360p": "captaincook4d",
    f"{_D}/06-ProcObject-10K/media/holoassist/extracted": "holoassist",
    "project/version2/result-v2/iter-v31/data/raw_full": "soccer_gmr",
    "data/media/EG-VQA": "eg_vqa",
    "data/media/st_evidence_gen": "st_evidence_gen",
}
CANONICAL = [(f"/{sub}/", f"videos/{name}/") for sub, name in _FOLDERS.items()]
CANONICAL.sort(key=lambda rule: len(rule[0]), reverse=True)


def canonical(plan):
    """Relative release path of the video of one object (first path key a rule can name)."""
    for key in PATH_KEYS:
        raw = "/" + (plan.get(key) or "").lstrip("/")
        for folder, target in CANONICAL:
            _, matched, filename = raw.partition(folder)
            if matched and filename and not filename.startswith("/") and ".." not in filename.split("/"):
                return target + filename
    return None


def fingerprint_file(path, size):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        digest.update(handle.read(FP)); handle.seek(max(0, size - FP)); digest.update(handle.read(FP))
    digest.update(str(size).encode())
    return digest.hexdigest()


def fingerprint_bytes(data):
    digest = hashlib.sha256()
    digest.update(data[:FP]); digest.update(data[max(0, len(data) - FP):]); digest.update(str(len(data)).encode())
    return digest.hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scope_objects(scope):
    """object ids of one scope, in first-use order of its annotation file."""
    with np.load(DATA / "mappings" / f"{scope}.npz", allow_pickle=False) as blob:
        return list(dict.fromkeys(blob["object_id"].astype(str).tolist()))


def load_plans(needed=None):
    plans = {}
    with (DATA / "objects.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if needed is None or row["object_id"] in needed:
                plans[row["object_id"]] = row["plan"]
    return plans


def release_plan(plan):
    """The plan as released: cluster paths replaced by the relative ``video`` path."""
    video = canonical(plan)
    assert video, plan.get("raw_realpath")
    out = {"video": video}
    out.update((key, value) for key, value in plan.items() if key not in PATH_KEYS + ("media_raw_realpath",))
    return out


def videos_of(plans):
    """{relative video path: (size, fingerprint)}; asserts one content per path."""
    videos = {}
    for plan in plans:
        video = canonical(plan)
        assert video, f"no canonical rule: {plan.get('raw_realpath')}"
        item = (plan["raw_size_bytes"], plan["raw_content_fingerprint"])
        assert videos.setdefault(video, item) == item, f"two contents for {video}"
    return videos
