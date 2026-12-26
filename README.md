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
  <a href="https://huggingface.co/ZhengyuHu/GAM_0.8B_high"><img src="https://img.shields.io/badge/Model-ffcc4d?logo=huggingface&amp;logoColor=black" alt="Hugging Face model"></a>
  <a href="#models-and-datasets"><img src="https://img.shields.io/badge/Dataset-ffcc4d?logo=huggingface&amp;logoColor=black" alt="Hugging Face datasets"></a>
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
| GAM-High 0.8B checkpoints | [ZhengyuHu/GAM_0.8B_high](https://huggingface.co/ZhengyuHu/GAM_0.8B_high) |
| Evaluation dataset | [ZhengyuHu/GAM_eval_dataset](https://huggingface.co/datasets/ZhengyuHu/GAM_eval_dataset) |
| Training dataset | [ZhengyuHu/GAM_train_dataset](https://huggingface.co/datasets/ZhengyuHu/GAM_train_dataset) |

## Results

Scores are averaged over ten evaluation settings across nine benchmarks. [Project results](https://groundanymoment.github.io/#results)

| Model | Size | Mean mIoU (%) | Mean R1@0.5 (%) |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B Base | 0.8B | 19.3 | 17.6 |
| **GAM-High 0.8B** | 0.8B | **47.9** | **48.0** |
| Marlin-2B | 2B | 23.3 | 19.4 |
| Qwen3-VL-2B | 2B | 29.9 | 27.8 |
| TimeLens2-2B | 2B | 37.3 | 35.2 |
| Qwen3.5-2B Base | 2B | 31.3 | 29.9 |
| InternVL3.5-4B | 4B | 21.1 | 17.5 |
| Qwen3-VL-4B | 4B | 33.9 | 32.8 |
| Molmo2-4B | 4B | 34.2 | 33.3 |
| TimeLens2-4B | 4B | 41.7 | 40.9 |
| Qwen3.5-4B Base | 4B | 38.1 | 37.8 |
| Molmo2-8B | 8B | 36.2 | 35.4 |
| InternVL3.5-8B | 8B | 22.4 | 17.6 |
| TimeLens2-8B | 8B | 42.2 | 40.9 |
| Qwen3.5-9B | 9B | 35.6 | 35.5 |
| MiMo-V2.6-9B | 9B | 34.2 | 34.3 |
| Qwen3.5-27B | 27B | 42.5 | 42.3 |
| Qwen3.6-27B | 27B | 43.5 | 43.5 |
| Qwen3.8-27B | 27B | 42.1 | 42.4 |
| Qwen3-VL-30B-A3B | 30B | 37.4 | 36.8 |
| Moment-DETR | — | 37.8 | 35.4 |
| CG-DETR | — | 38.3 | 35.7 |
| EaTR | — | 38.8 | 36.5 |
| FlashVTG | — | 36.9 | 33.5 |
| GMR | — | 36.1 | 33.5 |
| GPT-6.1-Terra | — | 44.0 | 42.6 |
| Gemini-3.8-Flash | — | 42.4 | 39.9 |

GAM-High 0.8B leads Qwen3.6-27B by 4.4 mIoU points and 4.5 R1@0.5 points.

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

`--attention` accepts `auto`, `sdpa`, `fa2`, and `fa3`. Training defaults to `auto` and evaluation defaults to `sdpa`. With `auto`, A100 prefers `fa2` and H100/H200 prefer `fa3`, with `sdpa` as the fallback. [FlashAttention documentation](https://github.com/Dao-AILab/flash-attention#flashattention-3-beta-release)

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
