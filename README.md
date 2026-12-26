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

| Resource | Hugging Face |
| --- | --- |
| GAM-High 0.8B checkpoints | [King477/GAM_0.8B_high](https://huggingface.co/King477/GAM_0.8B_high) |
| Evaluation dataset | [King477/GAM_eval_dataset](https://huggingface.co/datasets/King477/GAM_eval_dataset) |
| Training dataset | [King477/GAM_train_dataset](https://huggingface.co/datasets/King477/GAM_train_dataset) |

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
Relative paths in this file are resolved from its directory. Local manifests store the resolved video paths.
After moving the data, use a new `--manifest` name to rebuild them on the next launch.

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

Training defaults to `--attention auto` for language-model full attention. The launcher selects one backend for the job.

| Selected GPUs | Preferred backend |
| --- | --- |
| H100 / H200 (SM 9.x) | [FlashAttention-3](https://huggingface.co/kernels-community/flash-attn3/tree/e29f138fc363b396e5d2706c8a5f6fa7d36f41e0) |
| A100 (SM 8.x) | [FlashAttention-2](https://huggingface.co/kernels-community/flash-attn2/tree/c3f3c93a4a39e3d2cf49c13eac49229bc726ea13) |
| Other GPUs, mixed backend requirements or unavailable builds | PyTorch SDPA |

The launcher reuses an installed FA2 or caches the matching pinned build from Hugging Face on first use
(about 990 MiB for FA2 or 770 MiB for FA3 in the default environment). Workers never download kernels.
For offline use, set `HF_HUB_OFFLINE=1` with a populated cache or point `VTG_FA2_KERNEL_DIR` or `VTG_FA3_KERNEL_DIR` at a snapshot containing `build/`.

Use `--attention sdpa` for the original path or `--attention fa2` / `--attention fa3` to require a local build.
Failed numerical checks stop training. Check `runs/execution.json` for the selected backend.
Evaluation defaults to SDPA, including the evaluation stage of `train-eval`. An explicit `--attention` applies to both stages.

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
