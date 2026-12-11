# Results of the released checkpoints

All 34,159 queries of the nine evaluation sets, evaluated with `gam/evaluate_online.py` on 8 × H100 (`--attention sdpa`, token budget 640,000) and scored with `scripts/score_paper.py`.

- `linear_weight_loo` is the decoder of the paper's main table; `nms_score02` keeps intervals with presence ≥ 0.2 after temporal NMS.
- Single-moment settings score the top-1 interval; the other settings score the union of the predicted intervals.
- All numbers are percentages on the model's time grid (one step per 0.5 s). Soccer-GMR is scored on its 544 queries that have a ground-truth moment.

## Epoch 3, `linear_weight_loo`

| Setting | Queries | mIoU | R1@0.3 | R1@0.5 | R1@0.7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ActivityNet | 4,489 | 47.76 | 63.31 | 49.34 | 34.91 |
| QVHighlights | 1,541 | 64.58 | 80.34 | 69.44 | 55.29 |
| LongVALE | 13,867 | 52.97 | 67.95 | 57.00 | 42.50 |
| COIN | 9,442 | 39.13 | 52.45 | 41.32 | 28.97 |
| ProcObject (single moment) | 403 | 46.47 | 58.06 | 45.41 | 33.75 |
| ProcObject (multiple moments) | 408 | 60.37 | 78.68 | 64.95 | 45.83 |
| OMTG-Bench | 320 | 56.09 | 82.81 | 58.44 | 36.25 |
| Soccer-GMR | 544 | 18.95 | 27.76 | 9.19 | 3.12 |
| ST-Evidence | 164 | 44.29 | 66.46 | 38.41 | 18.29 |
| EG-VQA | 2,489 | 47.46 | 67.34 | 45.80 | 25.39 |
| **Mean of the ten settings** |  | **47.81** | **64.52** | **47.93** | **32.43** |

## Epoch 2, `linear_weight_loo`

| Setting | Queries | mIoU | R1@0.3 | R1@0.5 | R1@0.7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ActivityNet | 4,489 | 47.60 | 63.07 | 49.41 | 34.73 |
| QVHighlights | 1,541 | 64.72 | 80.47 | 69.31 | 55.16 |
| LongVALE | 13,867 | 52.78 | 67.78 | 56.51 | 42.29 |
| COIN | 9,442 | 38.84 | 52.15 | 41.14 | 28.48 |
| ProcObject (single moment) | 403 | 46.31 | 59.31 | 44.91 | 32.51 |
| ProcObject (multiple moments) | 408 | 60.37 | 78.92 | 64.71 | 45.83 |
| OMTG-Bench | 320 | 55.41 | 80.31 | 57.50 | 35.94 |
| Soccer-GMR | 544 | 18.74 | 28.86 | 9.38 | 2.76 |
| ST-Evidence | 164 | 44.80 | 68.29 | 39.02 | 18.29 |
| EG-VQA | 2,489 | 47.10 | 66.77 | 46.04 | 25.39 |
| **Mean of the ten settings** |  | **47.67** | **64.59** | **47.79** | **32.14** |

## Epoch 1, `linear_weight_loo`

| Setting | Queries | mIoU | R1@0.3 | R1@0.5 | R1@0.7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ActivityNet | 4,489 | 42.97 | 55.80 | 43.15 | 30.74 |
| QVHighlights | 1,541 | 64.37 | 79.62 | 68.92 | 56.07 |
| LongVALE | 13,867 | 49.69 | 64.30 | 52.46 | 38.29 |
| COIN | 9,442 | 36.06 | 48.55 | 37.89 | 25.64 |
| ProcObject (single moment) | 403 | 46.58 | 60.05 | 42.18 | 32.51 |
| ProcObject (multiple moments) | 408 | 60.26 | 78.68 | 64.95 | 45.59 |
| OMTG-Bench | 320 | 51.74 | 73.12 | 52.19 | 30.00 |
| Soccer-GMR | 544 | 13.00 | 19.85 | 10.66 | 4.96 |
| ST-Evidence | 164 | 39.15 | 56.71 | 29.27 | 14.02 |
| EG-VQA | 2,489 | 48.46 | 68.42 | 47.93 | 28.16 |
| **Mean of the ten settings** |  | **45.23** | **60.51** | **44.96** | **30.60** |

## Epoch 3, `nms_score02`

| Setting | Queries | mIoU | R1@0.3 | R1@0.5 | R1@0.7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ActivityNet | 4,489 | 47.69 | 64.02 | 49.97 | 34.71 |
| QVHighlights | 1,541 | 64.03 | 79.88 | 68.46 | 54.51 |
| LongVALE | 13,867 | 52.67 | 67.29 | 56.93 | 42.68 |
| COIN | 9,442 | 38.26 | 51.54 | 40.76 | 28.65 |
| ProcObject (single moment) | 403 | 41.10 | 52.36 | 38.21 | 27.79 |
| ProcObject (multiple moments) | 408 | 60.40 | 78.68 | 65.20 | 45.83 |
| OMTG-Bench | 320 | 56.15 | 82.81 | 58.12 | 36.88 |
| Soccer-GMR | 544 | 18.85 | 27.57 | 9.01 | 3.31 |
| ST-Evidence | 164 | 44.12 | 66.46 | 38.41 | 18.29 |
| EG-VQA | 2,489 | 47.37 | 67.18 | 45.72 | 25.35 |
| **Mean of the ten settings** |  | **47.06** | **63.78** | **47.08** | **31.80** |

## Epoch 2, `nms_score02`

| Setting | Queries | mIoU | R1@0.3 | R1@0.5 | R1@0.7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ActivityNet | 4,489 | 47.22 | 63.18 | 49.34 | 34.37 |
| QVHighlights | 1,541 | 63.80 | 79.75 | 67.88 | 53.99 |
| LongVALE | 13,867 | 52.27 | 67.07 | 56.30 | 42.21 |
| COIN | 9,442 | 38.02 | 51.27 | 40.44 | 28.31 |
| ProcObject (single moment) | 403 | 40.86 | 51.86 | 38.71 | 28.04 |
| ProcObject (multiple moments) | 408 | 60.33 | 78.92 | 64.71 | 45.59 |
| OMTG-Bench | 320 | 55.45 | 80.31 | 57.50 | 36.56 |
| Soccer-GMR | 544 | 18.79 | 28.86 | 9.56 | 2.76 |
| ST-Evidence | 164 | 44.70 | 68.29 | 38.41 | 18.29 |
| EG-VQA | 2,489 | 47.00 | 66.89 | 45.96 | 25.11 |
| **Mean of the ten settings** |  | **46.84** | **63.64** | **46.88** | **31.52** |

## Epoch 1, `nms_score02`

| Setting | Queries | mIoU | R1@0.3 | R1@0.5 | R1@0.7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ActivityNet | 4,489 | 44.23 | 58.50 | 45.36 | 31.77 |
| QVHighlights | 1,541 | 64.79 | 80.60 | 69.57 | 56.26 |
| LongVALE | 13,867 | 50.01 | 64.77 | 53.34 | 39.25 |
| COIN | 9,442 | 34.71 | 46.92 | 36.91 | 24.98 |
| ProcObject (single moment) | 403 | 42.66 | 56.08 | 37.97 | 29.28 |
| ProcObject (multiple moments) | 408 | 60.28 | 78.68 | 65.20 | 45.59 |
| OMTG-Bench | 320 | 51.78 | 73.12 | 51.88 | 30.00 |
| Soccer-GMR | 544 | 12.97 | 19.49 | 10.66 | 4.96 |
| ST-Evidence | 164 | 39.08 | 56.71 | 28.66 | 14.02 |
| EG-VQA | 2,489 | 48.40 | 68.46 | 47.77 | 28.12 |
| **Mean of the ten settings** |  | **44.89** | **60.33** | **44.73** | **30.42** |
