#!/usr/bin/env python3
"""Commit everything of a staged dataset folder except its videos, in one commit:
annotations, mappings, objects, index, lists, data card, download.sh and scripts/.

    python commit_metadata.py eval|train ["commit message"]
"""
import os, sys, time
from pathlib import Path

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi  # noqa: E402

ROOT = Path(os.environ.get("GAM_BUILD_ROOT", ".")).resolve()  # working folder of the original build (see README.md)


def main():
    name = sys.argv[1]
    message = sys.argv[2] if len(sys.argv) > 2 else "Update metadata, data card and download scripts"
    stage, repo = ROOT / f"release/GAM_{name}_dataset", f"ZhengyuHu/GAM_{name}_dataset"
    api = HfApi()  # token: HF_TOKEN or `hf auth login`
    local = sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()
                   and p.relative_to(stage).parts[0] not in ("videos", "video_shards", ".cache", "_archives"))
    remote = {s.rfilename for s in api.repo_info(repo, repo_type="dataset").siblings}
    stale = sorted(f for f in remote if not f.startswith(("videos/", "video_shards/")) and f not in local and f != ".gitattributes")
    operations = [CommitOperationAdd(path, str(stage / path)) for path in local] + [CommitOperationDelete(path) for path in stale]
    try:
        commit = api.create_commit(repo, operations, commit_message=message, repo_type="dataset")
        print(time.strftime("%H:%M:%S"), "COMMITTED", repo, commit.oid[:12], f"{len(local)} files added/updated, removed: {stale}")
    except Exception as error:  # noqa: BLE001
        print(time.strftime("%H:%M:%S"), "FAILED", repo, str(error).replace("\n", " | ")[-400:]); sys.exit(1)
    info = api.repo_info(repo, repo_type="dataset", files_metadata=True)
    top = sorted({s.rfilename.split("/")[0] for s in info.siblings})
    print(f"  on the Hub: {len(info.siblings)} files, {sum(s.size or 0 for s in info.siblings) / 1e9:.2f} GB; top level: {top}")


if __name__ == "__main__":
    main()
