# GAM

Video temporal grounding with Qwen3.5-0.8B. Given a video and a text query, the model predicts the
time intervals in which the query happens: up to 32 intervals, each with a presence score.

This repository holds the training and evaluation code. Weights and data are on the Hugging Face Hub.
The dataset repositories store the annotations, the frame-sampling plans, a checksum list of the
videos and the videos themselves (see Download).

| What | Hub repository | Size |
| --- | --- | --- |
| Checkpoints after epochs 1, 2 and 3 | [`King477/GAM_0.8B_high`](https://huggingface.co/datasets/King477/GAM_0.8B_high) | 3 × 5.4 GB |
| Evaluation sets (9 benchmarks, 34,159 queries, 7,911 videos) | [`King477/GAM_eval_dataset`](https://huggingface.co/datasets/King477/GAM_eval_dataset) | 140 GB of videos |
| Training set (282,967 queries, 102,060 videos) | [`King477/GAM_train_dataset`](https://huggingface.co/datasets/King477/GAM_train_dataset) | 1.19 TB of videos |
| Base model | [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 1.7 GB |

## Model

- Input sequence: every visual token of the video, then the text query, then 32 learned moment tokens.
  The language model (24 layers, hidden size 1024) reads the whole sequence with bidirectional attention.
- The vision tower is frozen. Videos are decoded during training and evaluation; no feature cache is used.
- One time step covers 0.5 s of video. `2 × T` frames are sampled uniformly (about 4 frames per second),
  each resized to at most 512 × 512 pixels of area. A time step has up to 256 visual tokens.
- After the language model, 16 learned queries pool the visual tokens of each time step. Boundary
  (start, end), membership and presence heads produce the intervals.

## Results

mIoU (%) of the three released checkpoints on the ten evaluation settings, decoder `linear_weight_loo`
(the paper protocol, `scripts/score_paper.py`). All 34,159 queries were evaluated on 8 × H100 with
`--attention sdpa` and a token budget of 640,000.

| Setting | Queries | Epoch 1 | Epoch 2 | Epoch 3 |
| --- | ---: | ---: | ---: | ---: |
| ActivityNet | 4,489 | 42.97 | 47.60 | 47.76 |
| QVHighlights | 1,541 | 64.37 | 64.72 | 64.58 |
| LongVALE | 13,867 | 49.69 | 52.78 | 52.97 |
| COIN | 9,442 | 36.06 | 38.84 | 39.13 |
| ProcObject (single moment) | 403 | 46.58 | 46.31 | 46.47 |
| ProcObject (multiple moments) | 408 | 60.26 | 60.37 | 60.37 |
| OMTG-Bench | 320 | 51.74 | 55.41 | 56.09 |
| Soccer-GMR | 544 | 13.00 | 18.74 | 18.95 |
| ST-Evidence | 164 | 39.15 | 44.80 | 44.29 |
| EG-VQA | 2,489 | 48.46 | 47.10 | 47.46 |
| **Mean of the ten settings** | | **45.23** | **47.67** | **47.81** |

R1@0.3 / 0.5 / 0.7 and the second decoder (`nms_score02`) are in [`docs/results.md`](docs/results.md).

Reading the table:

- Single-moment settings (ActivityNet, QVHighlights, LongVALE, COIN, ProcObject single) score the top-1
  interval. The other settings score the union of the predicted intervals against the union of the
  ground-truth intervals.
- Soccer-GMR has 1,036 queries; 492 of them have no ground-truth moment and are not part of its score.
- The same recipe was trained a second time, from cached vision features on other hardware (those
  checkpoints are not part of this release). That run scored means of 45.10, 47.26 and 47.76. The two
  runs differ by at most 0.7 points on eight settings and by up to 2.4 points on ST-Evidence
  (164 queries) and Soccer-GMR (544 queries).
- Some evaluation videos are also training videos (all 1,511 QVHighlights videos, 1,386 of the 1,453
  ActivityNet videos). The evaluation data card lists the overlap.

## Setup

Python 3.11, PyTorch 2.8.0 (CUDA 12.8), Transformers 5.6.0. One command builds the environment with
[uv](https://docs.astral.sh/uv/):

```bash
bash scripts/setup_env.sh            # creates ./env
source env/bin/activate
```

The script installs PyTorch, the packages of `requirements.txt` and compiles `causal-conv1d`
(needs `nvcc`, about 4 minutes). `pigz` is optional; it makes reading the `.tar.gz` source archives faster.

Then set the three paths:

```bash
cp configs/paths.example.yaml configs/paths.yaml     # pretrained_model, data_root, output_root
```

## Download

The GAM repositories are private. Log in first (`hf auth login`) or set `HF_TOKEN`.

```bash
python scripts/download.py base-model              # Qwen/Qwen3.5-0.8B -> pretrained_model
python scripts/download.py checkpoints --epochs 3  # -> checkpoints/checkpoint_epoch3.pt
python scripts/download.py eval                    # evaluation sets -> data_root (140 GB of videos)
python scripts/download.py train                   # training set -> data_root (1.19 TB; only needed for training)
```

The dataset repositories hold the annotations, the frame-sampling plans, a list of every video with
its byte size, checksums and source archive, and the videos: single files in the evaluation
repository, 127 tar shards of up to 10 GB in the training repository. `tools/fetch_videos.py`
downloads them, writes the videos to `data_root/videos` and checks every file against the list. No
video is re-encoded, so the files are byte-identical to the ones the results were computed on.

- `eval --datasets omtg_bench st_evidence_gen` downloads only some evaluation sets;
  `train --folders videos/soccer_gmr` only some video folders. `--dry-run` shows what would be downloaded.
- Training shards go to `data_root/_archives` (`--archives DIR` to change); `--delete-archives`
  removes each one after it was unpacked.
- The dataset repositories are gated: request access on their pages, then log in.
- Without `--repo`, `tools/fetch_videos.py` rebuilds the videos from their public source datasets
  instead (791 GB of archives for the evaluation sets, 1.57 TB for the training set; Soccer-GMR,
  `diiiA22B9S/Soccer-GMR`, is gated).
- Each dataset repository also has a `download.sh` that does the same without this code repository.

## Evaluate

```bash
python scripts/evaluate.py --name epoch3 --checkpoint checkpoints/checkpoint_epoch3.pt
```

On first use it checks every downloaded video (byte size and fingerprint) and writes the local
manifest to `<output_root>/manifests/eval/` (`scripts/prepare_data.py`, CPU only, under a minute);
rerun `python scripts/prepare_data.py --name eval` after downloading more sets. The command runs on all visible GPUs (1, 2, 4 or 8) and prints the table of the paper protocol.
Results are in `<output_root>/epoch3/results/`:

| File | Content |
| --- | --- |
| `<dataset>/frame_predictions.jsonl` | per query: the 32 predicted intervals with scores, and the ground truth |
| `paper_protocol_metrics.csv` | mIoU and R1@0.3/0.5/0.7 for `linear_weight_loo` and `nms_score02` |
| `report_metrics.csv` | scores of the fixed `nms_score02` report (`scripts/score.py`) |

All nine sets take 6 to 7 hours on 8 × H100; LongVALE and COIN are most of it. Without them
(`--datasets activitynet qvhighlights procobject omtg_bench soccer st_evidence_gen eg_vqa`) a run takes
under one hour. Peak GPU memory is about 47 GiB with the default `--eval-token-budget 640000`; lower
the budget on smaller cards.

Set `TILELANG_CACHE_DIR` to a writable local folder if the home directory is slow or read-only.
Running the same evaluation twice on one machine gives identical prediction files.

## Train

```bash
python scripts/train.py check --name any                      # read-only check
python scripts/train.py train --name gam_0p8b --gpus 8 --auto-resume
```

The first command checks the 102,060 videos and writes the manifest `<output_root>/manifests/train/`.

The same `train` command resumes an interrupted run. To train and then evaluate every epoch, build one
manifest with all scopes (`--scopes train activitynet qvhighlights ...`) and use `train-eval`.

| Setting | Value |
| --- | --- |
| Data | 282,967 queries on 102,060 videos, 3 epochs, 13,266 optimizer updates |
| Batch | 64 queries per update: 4 groups of 16 queries. Fewer GPUs run the same update more slowly. |
| Optimizer | AdamW, betas (0.9, 0.999), weight decay 0.01, gradient clipping at norm 1.0 |
| Learning rate | language model 1e-5; heads and spatial pooler 1e-4; 5% linear warm-up, then cosine decay to 0 |
| Loss | boundary start + boundary end + membership + presence, each with weight 1 |
| Seed | 20260720 |
| Memory | at most 384,000 tokens per forward/backward pass on 80 GB cards (`--token-budget`); a longer video is trained at a lower per-frame resolution with the same number of time steps |
| Released run | 8 × H100 80 GB, 63 to 68 hours per epoch, peak 65 GiB per GPU |

The full configuration is `configs/model.yaml`. A short test before a long run:

```bash
python scripts/train.py train --manifest train --name smoke --smoke-steps 2
```

Add `--smoke-order longest` to start with the longest videos and measure peak memory.

The first backward pass compiles CUDA kernels for the linear-attention layers (TileLang). This needs
`nvcc` and a host compiler that this `nvcc` accepts. If the default `g++` is too new for it, select an
older one, for example `export CXX=g++-12` with CUDA 12.0. Evaluation does not need a compiler.

## Repository layout

| Path | Content |
| --- | --- |
| `gam/vtg/` | model (`model.py`), heads and loss (`loss.py`), spatial pooling (`spatial_pooler.py`, `post_backbone_pooling.py`), online video decoding and vision tower (`online_video.py`), evaluation (`evaluation.py`, `frame_eval.py`) |
| `gam/train_online.py`, `gam/evaluate_online.py` | multi-GPU trainer and evaluator; started by the launchers in `scripts/` |
| `gam/sampling/` | frame sampling and resizing rules (`vendor/qwen35_adaptive512eq.py` is checked against a fixed sha256 when it is loaded) |
| `gam/report_metrics/` | scorers and the two interval decoders (`slot_postprocess.py`) |
| `scripts/` | `setup_env.sh`, `download.py`, `prepare_data.py`, `evaluate.py`, `train.py`, `score.py`, `score_paper.py` |
| `configs/` | `model.yaml` (model, loss and optimizer), `evaluation.yaml`, `paths.example.yaml` |
| `tools/build_data/` | the scripts that built the dataset and checkpoint repositories from the original training package (a record; not needed to use GAM) |
| `tools/fetch_videos.py` | downloads the videos (from the GAM dataset repositories or the source datasets) and verifies them (used by `scripts/download.py`) |
| `tests/` | unit tests: `python -m pytest tests` |

`gam/train.py` and `gam/train_ddp.py` are the trainers of an earlier variant that read cached vision
features. `train_online.py` and `evaluate_online.py` import their samplers, optimizer setup and batch
logic, so the files are kept unchanged. Their own `main()` entry points are not used.

## Data format

Both data repositories use the same layout, so they can share one `data_root`:

| Path | Content |
| --- | --- |
| `annotations/<scope>.jsonl` | one query per line: `sample_id`, `video_id`, `query`, `intervals_sec`, `video_duration` |
| `mappings/<scope>.npz` | `sample_id` → `object_id` (a video, or a clip of a video, with its sampling plan) |
| `objects/<scope>.jsonl` | per object: the video path relative to `data_root`, byte size, fingerprint and frame-sampling plan |
| `index/<scope>.jsonl` | convenience table: `sample_id` → video path and clip boundaries |
| `videos/<dataset>/...` | the video files (written by `scripts/download.py`) |
| `eval_videos.jsonl`, `train_videos.jsonl` | every video: path, bytes, sha256, fingerprint, the source archive that contains it and (training set) its shard |

`<scope>` is `train` or one of the nine evaluation sets: `activitynet`, `qvhighlights`, `longvale`,
`coin`, `procobject`, `omtg_bench`, `soccer`, `st_evidence_gen`, `eg_vqa`.
