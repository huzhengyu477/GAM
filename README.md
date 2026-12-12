<h1 align="center">Ground Any Moment (GAM)</h1>

<p align="center"><strong>Now You See It, Now You Ground It: Temporal Grounding with Vision–Language Models</strong></p>

<p align="center">
  <a href="https://huzhengyu477.github.io/">Zhengyu&nbsp;Hu</a>,
  <a href="https://jieyuz2.github.io/">Jieyu&nbsp;Zhang</a><sup>†</sup>,
  <a href="https://uwgzq.github.io/">Ziqi&nbsp;Gao</a>,
  <a href="https://ranjaykrishna.com/index.html">Ranjay&nbsp;Krishna</a>,
  <a href="https://scholar.google.com/citations?hl=en&amp;user=EEoNZ7NbVzMC&amp;view_op=list_works&amp;sortby=pubdate">Radha&nbsp;Poovendran</a>
  <br>
  University of Washington &nbsp; <sup>†</sup>Project leader
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.09057"><img src="https://img.shields.io/badge/arXiv-2612.09057-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv paper"></a>
  <a href="https://groundanymoment.github.io/"><img src="https://img.shields.io/badge/Project%20page-0969da?logo=googlechrome&amp;logoColor=white" alt="Project page"></a>
</p>

<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/figures/grounding-overview-mobile.gif">
    <img src="docs/figures/grounding-overview.gif" width="100%" alt="GAM predicts start and end times, scores each interval, and marks one or more matches along the full video timeline.">
  </picture>
</p>

Given a video and a text query, GAM finds the matching time intervals and assigns each a confidence score.

## Models and datasets

| Resource | Hugging Face | Access |
| --- | --- | --- |
| GAM-High 0.8B checkpoints | [King477/GAM_0.8B_high](https://huggingface.co/King477/GAM_0.8B_high) | Private |
| Evaluation dataset | [King477/GAM_eval_dataset](https://huggingface.co/datasets/King477/GAM_eval_dataset) | Request access |
| Training dataset | [King477/GAM_train_dataset](https://huggingface.co/datasets/King477/GAM_train_dataset) | Request access |
| Qwen3.5-0.8B base model | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | Public |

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

## How GAM works

Video tokens, text tokens, and learnable moment slots share one pretrained backbone. Start and end scores locate each interval, and membership scores within the interval determine its confidence. [Architecture diagram](docs/figures/framework.webp)

<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/figures/matrix-scoring-mobile.gif">
    <img src="docs/figures/matrix-scoring.gif" width="100%" alt="An animated slot–frame dot product shows how GAM trains its scores and decodes an interval at inference time.">
  </picture>
</p>

## Setup

The setup script uses [uv](https://docs.astral.sh/uv/) to install Python 3.11 and PyTorch 2.8.0 with CUDA 12.8. It needs `nvcc` to build `causal-conv1d`.

```bash
bash scripts/setup_env.sh
source env/bin/activate
cp configs/paths.example.yaml configs/paths.yaml
```

Set `pretrained_model`, `data_root`, and `output_root` in `configs/paths.yaml`.

## Download

Sign in with `hf auth login` or set `HF_TOKEN` before downloading. [Models and datasets](#models-and-datasets)

```bash
python scripts/download.py base-model
python scripts/download.py checkpoints --epochs 3
python scripts/download.py eval
```

For training, download the training dataset as well.

```bash
python scripts/download.py train
```

Use `--datasets` to select evaluation sets, `--folders` to select training video folders, or `--dry-run` to preview a dataset download.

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
