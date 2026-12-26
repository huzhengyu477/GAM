# How the GAM datasets were built

These scripts build the two datasets and upload the GAM checkpoints. For training and evaluation,
download the release with [`scripts/download.py`](../../scripts/download.py).
[Training data](https://huggingface.co/datasets/ZhengyuHu/GAM_train_dataset) · [Evaluation data](https://huggingface.co/datasets/ZhengyuHu/GAM_eval_dataset) · [Model](https://huggingface.co/ZhengyuHu/GAM_0.8B_high)

They expect the working folder of the original build (set `GAM_BUILD_ROOT`, default: the current folder):

| Path under `GAM_BUILD_ROOT` | Content |
| --- | --- |
| `checkpoints/qwen3.5-0.8b-vtg-full/` | the three checkpoints, run records and `cache_generation/data/` (annotations, mappings, `objects.jsonl` with the frame-sampling plan of every video object and the video's path on the original cluster) |
| `exp14-online-main/` | the original training package (eval manifests, `paths.y2.yaml`, `prepare_online.py`) |
| `video-data/` | the source archives as downloaded from the Hub, and the videos extracted from them |
| `release/` | output: `GAM_eval_dataset/`, `GAM_train_dataset/`, `GAM_0.8B_high/`, `_work/` (scan results) |

Hub access: `HF_TOKEN` or `hf auth login`; `HF_TOKEN_SOCCER` for a token that can read the gated
`diiiA22B9S/Soccer-GMR` (only `make_cards.py` lists its files).

## Order

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `extract_eval_videos.py` | extracts the videos of the nine evaluation sets from the source archives in `video-data/` (byte size and head/tail fingerprint must equal the plan) |
| 2 | `build_stage.py eval`, `build_stage.py train` | writes `annotations/`, `mappings/`, `objects/`, `index/` and `<name>_summary.json` per repository; cluster paths become paths relative to the data folder (`videos/<dataset>/...`, rules in `layout.py`); hard-links the evaluation videos |
| 3 | `extract_train_videos.py` | extracts the 102,060 training videos into `release/GAM_train_dataset/videos/` and records the sha256 of each |
| 4 | `provenance.py` | reads every source archive once (`release/_work/archives_hf/`, the layout of `tools/fetch_videos.py`) and records which archive holds each video |
| 5 | `write_video_lists.py` | writes `eval_videos.jsonl` and `train_videos.jsonl` (path, bytes, sha256, fingerprint, source archive) |
| 6 | `shard_train.py` | packs the training videos into 127 deterministic tar shards of up to 10 GB, adds `shard` to `train_videos.jsonl` and commits the shards |
| 7 | `make_cards.py` | writes the two data cards (`README.md`) from the staged metadata |
| 8 | `commit_metadata.py eval`, `commit_metadata.py train` | commits everything except the videos in one commit per repository |
| 9 | `finish_upload.py release/GAM_eval_dataset ZhengyuHu/GAM_eval_dataset` | commits the evaluation videos (single files) in one commit |
| 10 | `upload_checkpoints.py` | uploads the checkpoints and run records to the model repository |
| check | `compare_predictions.py` | compares the per-query predictions of two evaluation runs (used to confirm that the released code and data reproduce the original predictions byte for byte) |

`tools/fetch_videos.py` (also in each dataset repository as `scripts/fetch_videos.py`) is the reverse
of steps 3 to 6: it rebuilds the video folder from the shards of the GAM repository or from the source
archives, and checks every file.

Hub limits met while uploading: 128 commits per hour per repository (one `create_commit` for thousands
of files instead of `upload_large_folder`), 1,000 API requests per 5 minutes, and the 100 GB storage
limit of private repositories on a free account, which is checked when a commit is made.
