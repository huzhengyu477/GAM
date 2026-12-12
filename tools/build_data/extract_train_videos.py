#!/usr/bin/env python3
"""Extract the 102,060 training videos from the pre-downloaded archives into the release layout.

Destination: release/GAM_train_dataset/videos/<dataset>/...  (layout.CANONICAL).  A video that the eval
release already holds is hard-linked.  Archive members are matched by file name (or byte size) and kept
only if byte size and the recorded head/tail fingerprint equal objects.jsonl.  The full sha256 of every
kept file is appended to release/_work/train_sha256.jsonl.  Archives are never modified.  Re-runnable.

    python extract_train_videos.py [--jobs omtg_sft coin ...] [--dry-run]
"""
import argparse, collections, glob, hashlib, json, os, subprocess, sys, tarfile, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout as L  # noqa: E402

VIDEO = L.ROOT / "video-data"
STAGE = L.STAGE / "GAM_train_dataset"
EVAL_STAGE = L.STAGE / "GAM_eval_dataset"
WORK = L.STAGE / "_work"
lock = threading.Lock()


def log(*parts):
    with lock:
        print(time.strftime("%H:%M:%S"), *parts, flush=True)


class Needs:
    def __init__(self):
        plans = L.load_plans(set(L.scope_objects("train")))
        self.items = {video: {"size": size, "fp": fp, "done": False}
                      for video, (size, fp) in L.videos_of(plans.values()).items()}
        self.by_name, self.by_size = collections.defaultdict(list), collections.defaultdict(list)
        for video, item in self.items.items():
            self.by_name[os.path.basename(video)].append(video)
            self.by_size[item["size"]].append(video)
        self.written = 0
        WORK.mkdir(parents=True, exist_ok=True)
        self.sha_path = WORK / "train_sha256.jsonl"
        self.sha = {}
        if self.sha_path.exists():
            for line in self.sha_path.open():
                row = json.loads(line); self.sha[row["video"]] = row["sha256"]
        self.sha_log = self.sha_path.open("a")

    def record(self, video, digest):
        with lock:
            self.sha[video] = digest
            self.sha_log.write(json.dumps({"video": video, "sha256": digest}) + "\n"); self.sha_log.flush()

    def scan(self):
        """Mark files already in place (size + fingerprint); hard-link the ones the eval release holds."""
        def one(video):
            item, target = self.items[video], STAGE / video
            try:
                if not target.exists() and (EVAL_STAGE / video).exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.link(EVAL_STAGE / video, target)
                item["done"] = os.stat(target).st_size == item["size"] and L.fingerprint_file(target, item["size"]) == item["fp"]
                if item["done"] and video not in self.sha:
                    self.record(video, L.sha256_file(target))
            except OSError:
                pass
        with ThreadPoolExecutor(64) as pool:
            list(pool.map(one, list(self.items)))

    def candidates(self, name, size):
        out = [v for v in self.by_name.get(os.path.basename(name), []) if self.items[v]["size"] == size]
        out += [v for v in self.by_size.get(size, []) if v not in out]
        return [v for v in out if not self.items[v]["done"]]

    def offer(self, name, size, read):
        cands = self.candidates(name, size)
        if not cands:
            return 0
        data = read()
        if data is None or len(data) != size:
            return 0
        fingerprint, kept, digest = L.fingerprint_bytes(data), 0, None
        for video in cands:
            item = self.items[video]
            if item["fp"] != fingerprint or item["done"]:
                continue
            target = STAGE / video
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(str(target) + ".part", "wb") as handle:
                handle.write(data)
            os.replace(str(target) + ".part", target)
            digest = digest or hashlib.sha256(data).hexdigest()
            self.record(video, digest)
            with lock:
                item["done"] = True; self.written += size
            kept += 1
        return kept

    def summary(self):
        table = collections.defaultdict(lambda: [0, 0, 0])
        for video, item in self.items.items():
            parts = video.split("/")
            key = "/".join(parts[1:3]) if parts[1] in ("longvale", "omtg56k", "timelens100k") else parts[1]
            table[key][0] += 1; table[key][1] += item["done"]; table[key][2] += item["size"] * item["done"]
        return {k: {"needed": n, "present": d, "missing": n - d, "present_gb": round(b / 1e9, 1)}
                for k, (n, d, b) in sorted(table.items())}


def tar_stream(needs, command, label):
    started, seen, kept = time.time(), 0, 0
    process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, bufsize=1 << 24)
    with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
        for member in archive:
            if not member.isfile():
                continue
            seen += 1
            kept += needs.offer(member.name, member.size, lambda: archive.extractfile(member).read())
            if seen % 5000 == 0:
                log(f"  [{label}] {seen} members, {kept} kept, {time.time() - started:.0f}s")
    code = process.wait()
    log(f"[{label}] done: {seen} members, {kept} kept, exit {code}, {time.time() - started:.0f}s")


def zips(needs, paths, label, threads=8):
    def one(path):
        kept = 0
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    kept += needs.offer(info.filename, info.file_size, lambda: archive.read(info))
        return kept
    started = time.time()
    with ThreadPoolExecutor(min(threads, max(1, len(paths)))) as pool:
        kept = sum(pool.map(one, paths))
    log(f"[{label}] done: {len(paths)} zips, {kept} kept, {time.time() - started:.0f}s")


def loose(needs, folder, label):
    kept = 0
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file() and ".cache" not in p.parts):
        kept += needs.offer(path.name, path.stat().st_size, path.read_bytes)
    log(f"[{label}] done: {kept} kept")


def many_tars(needs, paths, label, threads=6):
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(lambda p: tar_stream(needs, f"pigz -dc '{p}'", f"{label}:{os.path.basename(p)}"), paths))


def q(paths):
    assert paths, "no archive files found"
    return " ".join("'" + str(p) + "'" for p in paths)


def g(pattern):
    return sorted(glob.glob(str(VIDEO / pattern), recursive=True))


JOBS = {
    "cc4d": lambda n: loose(n, VIDEO / "CaptainCook4D/_archives", "cc4d"),
    "omtg_sft": lambda n: tar_stream(n, "pigz -dc " + q(g("OMTG-56K/_archives/sft/videos.tar.gz")), "omtg_sft"),
    "omtg_rl": lambda n: tar_stream(n, "pigz -dc " + q(g("OMTG-56K/_archives/rl/videos.tar.gz")), "omtg_rl"),
    "longvale_train": lambda n: zips(n, g("LongVALE/_archives/raw_videos_train/*.zip"), "longvale_train"),
    "timelens": lambda n: many_tars(n, g("TimeLens-100K/_archives/video_shards/**/*.tar.gz"), "timelens"),
    "anet": lambda n: tar_stream(n, "cat " + q(g("ActivityNet_Captions_3fps224/_archives/ActivityNet_Videos.tar.part-*")), "anet"),
    "qvh": lambda n: tar_stream(n, "cat " + q(g("QVHighlights/_archives/qvhighlights/videos_3fps_480_noaudio.tar.gz.*")) + " | pigz -dc", "qvh"),
    "coin": lambda n: tar_stream(n, "cat " + q(g("COIN/_archives/coin/videos.tar.gz.*")) + " | pigz -dc", "coin"),
    "soccer_sm": lambda n: tar_stream(n, "cat " + q(g("Soccer-GMR/_archives/SportsMoments-GMR.tar")), "soccer_sm"),
    "soccer_wc": lambda n: tar_stream(n, "cat " + q(g("Soccer-GMR/_archives/WC2022-GMR/*.tar.part*")), "soccer_wc"),
    "holoassist": lambda n: tar_stream(n, "cat " + q(g("HoloAssist/_archives/video_pitch_shifted_part_*")), "holoassist"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", nargs="+", default=list(JOBS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    needs = Needs()
    needs.scan()
    log("needed:", json.dumps(needs.summary()))
    if args.dry_run:
        return
    with ThreadPoolExecutor(len(args.jobs)) as pool:
        for job, future in [(j, pool.submit(JOBS[j], needs)) for j in args.jobs]:
            try:
                future.result()
            except Exception as error:  # noqa: BLE001
                log(f"[{job}] FAILED: {type(error).__name__}: {error}")
    missing = sorted(v for v, item in needs.items.items() if not item["done"])
    result = {"summary": needs.summary(), "written_gb": round(needs.written / 1e9, 2), "missing": missing}
    (WORK / "extract_train_report.json").write_text(json.dumps(result, indent=1) + "\n")
    log("RESULT", json.dumps(result["summary"]), "written GB", result["written_gb"], "missing", len(missing))


if __name__ == "__main__":
    main()
