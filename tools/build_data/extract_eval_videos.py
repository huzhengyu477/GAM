#!/usr/bin/env python3
"""Extract the videos the eval scopes need from the pre-downloaded archives.

For every video object mapped by an eval scope, the destination is the first local candidate that
paths.y2.yaml's rewrite rules give for its original path.  Archive members are matched by file
name (or, for renamed copies, by byte size) and accepted only if byte size and the recorded
head/tail fingerprint are identical to objects.jsonl.  Archives are never modified or removed.

    python extract_eval_videos.py [--jobs anet coin ...] [--dry-run]
"""
import argparse, collections, glob, hashlib, json, os, subprocess, sys, tarfile, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GAM_BUILD_ROOT", ".")).resolve()  # working folder of the original build (see README.md)
PACKAGE = ROOT / "exp14-online-main"
DATA = PACKAGE / "cache_generation/data"
VIDEO = ROOT / "video-data"
sys.path.insert(0, str(PACKAGE / "training/scripts"))
from prepare_online import load_rewrites, rewrite  # noqa: E402

EVAL_SCOPES = ["activitynet", "qvhighlights", "longvale", "coin", "procobject", "omtg_bench", "soccer",
               "st_evidence_gen", "eg_vqa"]
FP = 262144
lock = threading.Lock()


def log(*parts):
    with lock:
        print(time.strftime("%H:%M:%S"), *parts, flush=True)


def fp_bytes(data):
    h = hashlib.sha256(); h.update(data[:FP]); h.update(data[max(0, len(data) - FP):]); h.update(str(len(data)).encode())
    return h.hexdigest()


def fp_file(path, size):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(FP)); f.seek(max(0, size - FP)); h.update(f.read(FP))
    h.update(str(size).encode())
    return h.hexdigest()


class Needs:
    def __init__(self, rules):
        scopes_of = collections.defaultdict(set)
        for scope in EVAL_SCOPES:
            with np.load(DATA / "mappings" / f"{scope}.npz", allow_pickle=False) as blob:
                for oid in set(blob["object_id"].astype(str).tolist()):
                    scopes_of[oid].add(scope)
        self.items, self.unmapped, self.non_video = {}, [], collections.Counter()
        with (DATA / "objects.jsonl").open() as handle:
            for line in handle:
                row = json.loads(line)
                if row["object_id"] not in scopes_of:
                    continue
                plan = row["plan"]
                if plan.get("source_kind", "video") != "video":
                    self.non_video[(plan.get("source_kind"), tuple(sorted(scopes_of[row["object_id"]])))] += 1
                    continue
                candidates = list(dict.fromkeys(p for key in ("raw_realpath", "original_raw_realpath", "raw_path")
                                                for p in rewrite(plan.get(key) or "", rules)))
                if not candidates:
                    self.unmapped.append((sorted(scopes_of[row["object_id"]]), plan.get("original_raw_realpath") or plan["raw_realpath"]))
                    continue
                dest = candidates[0]
                item = self.items.setdefault(dest, {"size": plan["raw_size_bytes"], "fp": plan["raw_content_fingerprint"],
                                                    "scopes": set(), "done": False})
                item["scopes"] |= scopes_of[row["object_id"]]
        self.by_name, self.by_size = collections.defaultdict(list), collections.defaultdict(list)
        for dest, item in self.items.items():
            self.by_name[os.path.basename(dest)].append(dest)
            self.by_size[item["size"]].append(dest)
        self.written = 0

    def scan(self):
        def one(dest):
            item = self.items[dest]
            try:
                item["done"] = os.stat(dest).st_size == item["size"] and fp_file(dest, item["size"]) == item["fp"]
            except OSError:
                pass
        with ThreadPoolExecutor(64) as pool:
            list(pool.map(one, list(self.items)))

    def candidates(self, name, size):
        """Destinations a member (file name, byte size) may fill."""
        out = [d for d in self.by_name.get(os.path.basename(name), []) if self.items[d]["size"] == size]
        out += [d for d in self.by_size.get(size, []) if d not in out]
        return [d for d in out if not self.items[d]["done"]]

    def offer(self, name, size, read):
        cands = self.candidates(name, size)
        if not cands:
            return 0
        data = read()
        if data is None or len(data) != size:
            return 0
        digest, kept = fp_bytes(data), 0
        for dest in cands:
            item = self.items[dest]
            if item["fp"] != digest or item["done"]:
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest + ".part", "wb") as f:
                f.write(data)
            os.replace(dest + ".part", dest)
            with lock:
                item["done"] = True; self.written += size
            kept += 1
        return kept

    def summary(self):
        table = collections.defaultdict(lambda: [0, 0, 0])
        for item in self.items.values():
            for scope in item["scopes"]:
                table[scope][0] += 1; table[scope][1] += item["done"]; table[scope][2] += item["size"] * item["done"]
        return {s: {"needed": n, "present": d, "missing": n - d, "present_gb": round(b / 1e9, 2)} for s, (n, d, b) in sorted(table.items())}


def tar_stream(needs, command, label):
    started, seen, kept = time.time(), 0, 0
    process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, bufsize=1 << 24)
    with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
        for member in archive:
            if not member.isfile():
                continue
            seen += 1
            kept += needs.offer(member.name, member.size, lambda: archive.extractfile(member).read())
            if seen % 20000 == 0:
                log(f"  [{label}] {seen} members, {kept} kept, {time.time() - started:.0f}s")
    code = process.wait()
    log(f"[{label}] done: {seen} members, {kept} kept, exit {code}, {time.time() - started:.0f}s")


def zips(needs, paths, label):
    def one(path):
        kept = 0
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    kept += needs.offer(info.filename, info.file_size, lambda: archive.read(info))
        return kept
    started = time.time()
    with ThreadPoolExecutor(min(16, max(1, len(paths)))) as pool:
        kept = sum(pool.map(one, paths))
    log(f"[{label}] done: {len(paths)} zips, {kept} kept, {time.time() - started:.0f}s")


def loose(needs, folder, label):
    kept = 0
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        kept += needs.offer(path.name, path.stat().st_size, path.read_bytes)
    log(f"[{label}] done: {kept} kept")


def q(paths):
    assert paths, "no archive files found"
    return " ".join("'" + str(p) + "'" for p in paths)


def g(pattern):
    return sorted(glob.glob(str(VIDEO / pattern), recursive=True))


JOBS = {
    "omtg_bench": lambda n: zips(n, g("OMTG-Bench/_archives/videos.zip"), "omtg_bench"),
    "st_evidence": lambda n: zips(n, g("ST-Evidence-Bench/_archives/**/videos_6fps.zip"), "st_evidence"),
    "eg_vqa": lambda n: tar_stream(n, "cat " + q(g("EG-VQA/_archives/videos.tar")), "eg_vqa"),
    "cc4d": lambda n: loose(n, VIDEO / "CaptainCook4D/_archives", "cc4d"),
    "longvale_test": lambda n: zips(n, g("LongVALE/_archives/raw_videos_test/*.zip"), "longvale_test"),
    "anet": lambda n: tar_stream(n, "cat " + q(g("ActivityNet_Captions_3fps224/_archives/ActivityNet_Videos.tar.part-*")), "anet"),
    "qvh": lambda n: tar_stream(n, "cat " + q(g("QVHighlights/_archives/qvhighlights/videos_3fps_480_noaudio.tar.gz.*")) + " | pigz -dc", "qvh"),
    "coin": lambda n: tar_stream(n, "cat " + q(g("COIN/_archives/coin/videos.tar.gz.*")) + " | pigz -dc", "coin"),
    "soccer_sm": lambda n: tar_stream(n, "cat " + q(g("Soccer-GMR/_archives/SportsMoments-GMR.tar")), "soccer_sm"),
    "soccer_wc": lambda n: tar_stream(n, "cat " + q(g("Soccer-GMR/_archives/WC2022-GMR/*.tar.part*")), "soccer_wc"),
    "holoassist": lambda n: tar_stream(n, "cat " + q(g("HoloAssist/_archives/video_pitch_shifted_part_*")), "holoassist"),
    "hirest": lambda n: [tar_stream(n, f"pigz -dc '{p}'", os.path.basename(p)) for p in g("TimeLens-100K/_archives/video_shards/**/*hirest*.tar.gz")],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", default=str(PACKAGE / "paths.y2.yaml"))
    parser.add_argument("--jobs", nargs="+", default=list(JOBS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    needs = Needs(load_rewrites(args.paths))
    needs.scan()
    log("needed:", json.dumps(needs.summary()))
    log("non-video objects:", dict(needs.non_video), "| without rewrite rule:", len(needs.unmapped))
    for scopes, path in needs.unmapped[:8]:
        log("  unmapped", scopes, path)
    if args.dry_run:
        return
    with ThreadPoolExecutor(len(args.jobs)) as pool:
        for job, future in [(j, pool.submit(JOBS[j], needs)) for j in args.jobs]:
            try:
                future.result()
            except Exception as error:  # noqa: BLE001
                log(f"[{job}] FAILED: {type(error).__name__}: {error}")
    result = {"summary": needs.summary(), "written_gb": round(needs.written / 1e9, 2),
              "missing": sorted(d for d, i in needs.items.items() if not i["done"])}
    (VIDEO / "_extract_eval_report.json").write_text(json.dumps(result, indent=1) + "\n")
    log("RESULT", json.dumps(result["summary"]), "written GB", result["written_gb"], "missing", len(result["missing"]))


if __name__ == "__main__":
    main()
