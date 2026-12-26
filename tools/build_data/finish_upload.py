#!/usr/bin/env python3
"""Commit everything of a staged folder that the Hub repo does not have yet, in ONE commit.

upload_large_folder creates many small commits and ran into the Hub's limit of 128 commits per hour
per repository.  The file contents are already on the Hub's storage by then; this script lists what
the repo is missing, (re-)registers those files and creates a single commit, waiting for the limit.

    python finish_upload.py release/GAM_eval_dataset ZhengyuHu/GAM_eval_dataset [--delete scopes.json videos.jsonl]
"""
import argparse, os, time
from pathlib import Path

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi  # noqa: E402


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("repo")
    parser.add_argument("--token-file", help="file with a Hub token (default: HF_TOKEN or the login)")
    parser.add_argument("--delete", nargs="*", default=[])
    parser.add_argument("--always", nargs="*", default=["README.md"], help="re-upload these even if present")
    parser.add_argument("--exclude", nargs="*", default=[], help="paths (files or folders, relative to the folder) that are not uploaded")
    parser.add_argument("--message", default="Add remaining files")
    args = parser.parse_args()
    api = HfApi(token=Path(args.token_file).read_text().strip() if args.token_file else None)
    folder = Path(args.folder)
    local = sorted(str(p.relative_to(folder)) for p in folder.rglob("*")
                   if p.is_file() and ".cache" not in p.relative_to(folder).parts
                   and not any(str(p.relative_to(folder)) == e.rstrip("/") or str(p.relative_to(folder)).startswith(e.rstrip("/") + "/")
                               for e in args.exclude))
    remote = {s.rfilename: s.size for s in api.repo_info(args.repo, repo_type="dataset", files_metadata=True).siblings}
    todo = [name for name in local if name in args.always or remote.get(name) != (folder / name).stat().st_size]
    deletions = [name for name in args.delete if name in remote]
    size = sum((folder / name).stat().st_size for name in todo)
    log(f"local {len(local)} files, on the Hub {len(remote)}; to commit: {len(todo)} files ({size / 1e9:.1f} GB), to delete: {deletions}")
    if not todo and not deletions:
        log("NOTHING TO DO"); return
    additions = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(folder / name)) for name in todo]
    for start in range(0, len(additions), 500):  # contents are already stored: this only registers them again
        api.preupload_lfs_files(args.repo, additions[start:start + 500], repo_type="dataset")
        log(f"  registered {min(start + 500, len(additions))}/{len(additions)}")
    operations = additions + [CommitOperationDelete(path_in_repo=name) for name in deletions]
    for attempt in range(int(os.environ.get("COMMIT_ATTEMPTS", "60"))):
        try:
            commit = api.create_commit(args.repo, operations, commit_message=args.message, repo_type="dataset")
            log("COMMITTED", commit.oid[:12]); break
        except Exception as error:  # noqa: BLE001
            log(f"commit attempt {attempt + 1} failed: {type(error).__name__}: {str(error)[:1500]}; waiting 5 min")
            time.sleep(300)
    remote = {s.rfilename: s.size for s in api.repo_info(args.repo, repo_type="dataset", files_metadata=True).siblings}
    missing = [name for name in local if remote.get(name) != (folder / name).stat().st_size]
    log(f"on the Hub now: {len(remote)} files; local files missing or different on the Hub: {len(missing)}")
    log("UPLOAD COMPLETE" if not missing else f"INCOMPLETE, e.g. {missing[:3]}")


if __name__ == "__main__":
    main()
