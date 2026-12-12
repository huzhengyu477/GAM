# Ground Any Moment (GAM)

[arXiv](https://arxiv.org/abs/2612.09057) · [Project page](https://groundanymoment.github.io/) · [Hugging Face model](https://huggingface.co/King477/GAM_0.8B_high) · [Training data](https://huggingface.co/datasets/King477/GAM_train_dataset) · [Evaluation data](https://huggingface.co/datasets/King477/GAM_eval_dataset)

GAM locates the moments in a video that match a text query. Video tokens, text tokens, and learnable moment slots share one pretrained backbone. The released GAM-High 0.8B checkpoints use [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B).

![GAM architecture showing how video, text, and moment slots produce time intervals and confidence scores](docs/figures/framework.webp)

## Results

Mean mIoU (%) across ten evaluation settings for the released checkpoints, using the `linear_weight_loo` decoder.

| Checkpoint | Epoch 1 | Epoch 2 | Epoch 3 |
| --- | ---: | ---: | ---: |
| Mean mIoU | 45.23 | 47.67 | **47.81** |

[Per-setting scores, recall, and scoring protocol](docs/results.md)

### Model size and inference cost

The paper compares mean mIoU and R1@0.5 against model size and inference TFLOPs per query.

![Paper results comparing mIoU and R1 at IoU 0.5 by model size](docs/figures/model-size-performance.webp)

![Paper results comparing mIoU and R1 at IoU 0.5 by inference TFLOPs per query](docs/figures/flops-performance.webp)

[More figures and results](https://groundanymoment.github.io/#efficiency)

## Setup

The setup script uses [uv](https://docs.astral.sh/uv/) to install Python 3.11 and PyTorch 2.8.0 with CUDA 12.8. It needs `nvcc` to build `causal-conv1d`.

```bash
bash scripts/setup_env.sh
source env/bin/activate
cp configs/paths.example.yaml configs/paths.yaml
```

Set `pretrained_model`, `data_root`, and `output_root` in `configs/paths.yaml`.

## Download

Sign in with `hf auth login` or set `HF_TOKEN`. You need access to the private model repository and approval for the gated datasets.

```bash
python scripts/download.py base-model
python scripts/download.py checkpoints --epochs 3
python scripts/download.py eval
```

Allow about 140 GB for the evaluation videos. Use `eval --datasets omtg_bench st_evidence_gen` to download selected evaluation sets.

To train, download the training set as well. Allow about 1.19 TB for the videos, plus space for downloaded shards. Use `--delete-archives` to remove each shard after extraction.

```bash
python scripts/download.py train
```

Use `--folders` to select training video folders or `--dry-run` to preview either dataset download. The dataset cards also document how to download directly from the Hub.

## Evaluate

```bash
python scripts/evaluate.py --name epoch3 --checkpoint checkpoints/checkpoint_epoch3.pt
```

The first run prepares the dataset manifest. Predictions and metrics are written to `<output_root>/epoch3/results/`. Use `--datasets` to select evaluation sets or reduce `--eval-token-budget` for GPUs with less memory.

## Train

```bash
python scripts/train.py train --name gam_0p8b --gpus 8 --auto-resume
```

The training configuration is in [`configs/model.yaml`](configs/model.yaml). To check a setup before a full run, pass `--smoke-steps 2`. Compiling the training kernels requires `nvcc` and a compatible host compiler.

## Citation

If you find GAM useful, consider starring the repository and citing our paper.

```bibtex
@inproceedings{Hu2026NowYS,
  title={Now You See It, Now you Ground It: Temporal Grounding with Vision-Language Models},
  author={Zhengyu Hu and Jie-Yu Zhang and Zi-Qi Gao and Ranjay Krishna and Radha Poovendran},
  year={2026},
  url={https://api.semanticscholar.org/CorpusID:297356003}
}
```
