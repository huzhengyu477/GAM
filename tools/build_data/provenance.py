#!/usr/bin/env python3
"""Record, for every released video, which source archive on the Hub contains it.

Reads the local copies of the source archives (release/_work/archives_hf/<owner>__<name>/, the layout of
tools/fetch_videos.py) once, one process per archive, and matches members to videos by file name / byte
size and fingerprint.  Output: release/_work/provenance.jsonl, one line per (video, archive) match.
"""
import collections, fnmatch, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/fetch_videos.py
import layout as L  # noqa: E402
import fetch_videos as F  # noqa: E402

ARCHIVES = L.STAGE / "_work/archives_hf"
ITEMS, BY_NAME, BY_SIZE = {}, collections.defaultdict(list), collections.defaultdict(list)


def load():
    plans = L.load_plans()
    for video, (size, fp) in L.videos_of(plans.values()).items():
        ITEMS[video] = (size, fp)
        BY_NAME[os.path.basename(video)].append(video)
        BY_SIZE[size].append(video)


def scan(task):
    job, unit, paths = task
    out, seen, started = [], 0, time.time()
    for name, size, read in F.members(F.SOURCES[job]["kind"], paths):
        seen += 1
        candidates = [v for v in BY_NAME.get(os.path.basename(name), []) if ITEMS[v][0] == size]
        candidates += [v for v in BY_SIZE.get(size, []) if v not in candidates]
        if not candidates:
            continue
        data = read()
        if data is None or len(data) != size:
            continue
        fingerprint = F.fingerprint_bytes(data)
        out += [(v, job, unit, name) for v in candidates if ITEMS[v][1] == fingerprint]
    return job, unit, seen, out, time.time() - started


def main():
    load()
    tasks = []
    for job, source in F.SOURCES.items():
        folder = F.repo_folder(ARCHIVES, source["repo"])
        files = sorted(os.path.relpath(os.path.join(root, name), folder) for root, _, names in os.walk(folder, followlinks=True)
                       for name in names if ".cache" not in root)
        files = [f for f in files if fnmatch.fnmatchcase(f, source["pattern"])]
        assert files, (job, folder)
        if source["kind"] == "files":   # plain files: one task for all of them, unit = the file itself
            tasks.append((job, None, [str(folder / f) for f in files]))
        else:
            tasks += [(job, unit, [str(folder / n) for n in names]) for unit, names in F.units_of(job, files)]
    print(time.strftime("%H:%M:%S"), len(ITEMS), "videos;", len(tasks), "archives to read", flush=True)
    found = collections.defaultdict(list)
    with ProcessPoolExecutor(28) as pool, (L.STAGE / "_work/provenance.jsonl").open("w") as handle:
        for future in as_completed([pool.submit(scan, task) for task in tasks]):
            job, unit, seen, out, seconds = future.result()
            for video, job, unit, member in out:
                unit_name = unit if unit is not None else "resolution_360p/" + os.path.basename(member)
                found[video].append(job)
                handle.write(json.dumps({"video": video, "job": job, "file": unit_name, "member": member}) + "\n")
            handle.flush()
            print(time.strftime("%H:%M:%S"), f"[{job}] {unit or 'files'}: {seen} members, {len(out)} matches, {seconds:.0f}s", flush=True)
    print(time.strftime("%H:%M:%S"), "videos with a source:", len(found), "of", len(ITEMS), "| without:", len(ITEMS) - len(found), flush=True)


if __name__ == "__main__":
    main()
