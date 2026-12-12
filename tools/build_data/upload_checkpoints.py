#!/usr/bin/env python3
"""Upload the three epoch checkpoints and their run records to the Hub (dataset repo).

    python upload_checkpoints.py [--repo King477/GAM_0.8B_high] [--token-file FILE]
"""
import argparse, os, time
from pathlib import Path

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from huggingface_hub import HfApi  # noqa: E402

ROOT = Path(os.environ.get("GAM_BUILD_ROOT", ".")).resolve()  # working folder of the original build (see README.md)
SRC = ROOT / "checkpoints/qwen3.5-0.8b-vtg-full"
FILES = ["checkpoint_epoch3.pt", "checkpoint_epoch2.pt", "checkpoint_epoch1.pt", "training_config.json",
         "epoch1_summary.json", "epoch2_summary.json", "epoch3_summary.json", "train_log_epochs1-3.csv"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="King477/GAM_0.8B_high")
    parser.add_argument("--token-file", help="file with a Hub token (default: HF_TOKEN or the login)")
    args = parser.parse_args()
    api = HfApi(token=Path(args.token_file).read_text().strip() if args.token_file else None)
    present = {s.rfilename: s.size for s in api.repo_info(args.repo, repo_type="dataset", files_metadata=True).siblings}
    for name in FILES:
        path = SRC / name
        if present.get(name) == path.stat().st_size:
            print(time.strftime("%H:%M:%S"), "already on the Hub:", name, flush=True)
            continue
        started = time.time()
        api.upload_file(path_or_fileobj=str(path), path_in_repo=name, repo_id=args.repo, repo_type="dataset",
                        commit_message=f"Add {name}")
        size = path.stat().st_size
        print(time.strftime("%H:%M:%S"), f"uploaded {name}: {size / 1e9:.2f} GB in {time.time() - started:.0f} s "
              f"({size / 1e6 / max(1.0, time.time() - started):.0f} MB/s)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
