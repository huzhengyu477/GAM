#!/usr/bin/env python3
"""Pack the training videos into tar shards and commit them to ZhengyuHu/GAM_train_dataset.

102,060 single files are too many for one Hub repository, so the videos go into ~10 GB tar shards,
one series per video folder (``video_shards/<folder>-NNNN.tar``; member name = the video's path in the
data root, e.g. ``videos/omtg56k/sft/x.mp4``).  Every row of train_videos.jsonl gets ``"shard"``.
Shards are built in /dev/shm and committed in batches; a shard already on the Hub with the same size
is skipped (tars are deterministic: sorted members, mtime 0, uid/gid 0), so the script can be rerun.

    python shard_train.py            # plan, rewrite train_videos.jsonl, build and upload
    python shard_train.py --plan     # only rewrite train_videos.jsonl with the shard of each video
"""
import argparse, json, os, tarfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
from huggingface_hub import CommitOperationAdd, HfApi  # noqa: E402

ROOT = Path(os.environ.get("GAM_BUILD_ROOT", ".")).resolve()  # working folder of the original build (see README.md)
DATA = ROOT / "release/GAM_train_dataset"
LIST = DATA / "train_videos.jsonl"
REPO = "ZhengyuHu/GAM_train_dataset"
WORK = Path("/dev/shm/gam_train_shards")
LIMIT = 10_000_000_000


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def folder_key(video):
    parts = video.split("/")
    return "_".join(parts[1:3]) if parts[1] in ("longvale", "omtg56k", "timelens100k") else parts[1]


def plan(rows):
    shards, groups = {}, {}
    for row in sorted(rows, key=lambda r: r["video"]):
        groups.setdefault(folder_key(row["video"]), []).append(row)
    for key, items in sorted(groups.items()):
        index, size = 0, 0
        for row in items:
            if size and size + row["bytes"] > LIMIT:
                index, size = index + 1, 0
            name = f"video_shards/{key}-{index:04d}.tar"
            shards.setdefault(name, []).append(row["video"])
            row["shard"], size = name, size + row["bytes"]
    return shards


def build(name, videos):
    path = WORK / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(str(path) + ".part", "w", format=tarfile.GNU_FORMAT) as archive:
        for video in videos:
            source = DATA / video
            info = tarfile.TarInfo(video)
            info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = source.stat().st_size, 0, 0o644, 0, 0, "", ""
            with open(source, "rb") as handle:
                archive.addfile(info, handle)
    os.replace(str(path) + ".part", path)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--batch", type=int, default=8, help="shards per commit")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    rows = [json.loads(line) for line in LIST.open()]
    shards = plan(rows)
    LIST.write_text("".join(json.dumps(row) + "\n" for row in rows))
    log(f"{len(rows)} videos in {len(shards)} shards; wrote {LIST}")
    if args.plan:
        return
    api = HfApi()  # token: HF_TOKEN or `hf auth login`
    remote = {s.rfilename: s.size for s in api.repo_info(REPO, repo_type="dataset", files_metadata=True).siblings}
    todo = list(shards)
    WORK.mkdir(parents=True, exist_ok=True)
    built = {}
    for name in todo:  # shards left from an interrupted run
        if (WORK / name).is_file():
            built[name] = WORK / name
    todo = [n for n in todo if n not in remote or (n in built and remote[n] != built[n].stat().st_size)]
    log(f"{len(shards) - len(todo)} shards already on the Hub; to upload: {len(todo)}")
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    uploader, done = None, 0

    def upload(batch, paths):
        nonlocal done
        operations = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(p)) for n, p in zip(batch, paths)]
        size = sum(p.stat().st_size for p in paths)
        started = time.time()
        for attempt in range(30):
            try:
                api.create_commit(REPO, operations, repo_type="dataset", commit_message=f"Add training video shards ({batch[0]} ...)")
                break
            except Exception as error:  # noqa: BLE001
                log(f"commit failed ({type(error).__name__}: {str(error)[:300]}); retry in 5 min")
                time.sleep(300)
        else:
            raise SystemExit("giving up")
        for p in paths:
            p.unlink()
        done += len(batch)
        log(f"COMMITTED {len(batch)} shards, {size / 1e9:.0f} GB in {time.time() - started:.0f}s "
            f"({size / 1e6 / max(1, time.time() - started):.0f} MB/s); {done}/{len(todo)} shards done")

    with ThreadPoolExecutor(args.workers) as pool:
        for batch in batches:
            paths = list(pool.map(lambda n: built.get(n) or build(n, shards[n]), batch))
            log(f"built {len(batch)} shards ({sum(p.stat().st_size for p in paths) / 1e9:.0f} GB)")
            if uploader is not None:
                uploader.join()
            uploader = threading.Thread(target=upload, args=(batch, paths))
            uploader.start()
    if uploader is not None:
        uploader.join()
    remote = {s.rfilename: s.size for s in api.repo_info(REPO, repo_type="dataset", files_metadata=True).siblings}
    missing = [n for n in shards if n not in remote]
    log(f"shards on the Hub: {len(shards) - len(missing)}/{len(shards)}")
    log("UPLOAD COMPLETE" if not missing else f"INCOMPLETE: {missing[:5]}")


if __name__ == "__main__":
    main()
