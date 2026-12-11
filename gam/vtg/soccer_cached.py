from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import DataConfig
from .data import load_jsonl


class SoccerCachedFeatureDataset(Dataset):
    """Soccer-GMR queries paired with frozen Qwen temporal video features."""

    def __init__(
        self,
        annotations: str | Path,
        data_config: DataConfig,
        pretrained_path: str,
        moment_token_start: int,
        num_slots: int,
        training: bool,
        sampling_seed: int = 0,
    ) -> None:
        del sampling_seed
        self.annotations = str(annotations)
        self.data_config = data_config
        self.pretrained_path = pretrained_path
        self.moment_token_start = int(moment_token_start)
        self.num_slots = int(num_slots)
        self.training = bool(training)
        from transformers import AutoConfig

        backbone_config = AutoConfig.from_pretrained(
            self.pretrained_path,
            local_files_only=True,
        )
        self.hidden_size = int(backbone_config.text_config.hidden_size)
        limit = data_config.train_limit if training else data_config.val_limit
        self.records = load_jsonl(annotations, limit=limit)
        if not data_config.video_feature_dir:
            raise ValueError("cached feature dataset requires data.video_feature_dir")
        self.video_feature_dir = Path(data_config.video_feature_dir)
        self._tokenizer = None

        seen: set[str] = set()
        for record in self.records:
            sample_id = str(record["sample_id"])
            if sample_id in seen:
                raise ValueError(f"Duplicate sample_id: {sample_id}")
            seen.add(sample_id)
            moments = int(record.get("num_moments", len(record["intervals_sec"])))
            if moments != len(record["intervals_sec"]) or not 0 <= moments <= self.num_slots:
                raise ValueError(f"{sample_id} has invalid num_moments={moments}")
            feature_path = self.video_feature_dir / f"{record.get('video_feature_key', record['video_id'])}.npz"
            if not feature_path.is_file():
                raise FileNotFoundError(f"Missing Qwen video feature: {feature_path}")

    def __len__(self) -> int:
        return len(self.records)

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.pretrained_path,
                local_files_only=True,
            )
        return self._tokenizer

    def __getitem__(self, index: int | tuple[int, int]) -> dict[str, Any]:
        if isinstance(index, tuple):
            _, index = index
        record = self.records[int(index)]
        tokenizer = self._get_tokenizer()
        encoded = tokenizer(
            str(record["query"]),
            add_special_tokens=True,
            truncation=True,
            max_length=self.data_config.max_query_tokens,
            return_tensors="pt",
        )
        query_ids = encoded["input_ids"].squeeze(0)
        moment_ids = torch.arange(
            self.moment_token_start,
            self.moment_token_start + self.num_slots,
            dtype=torch.long,
        )
        input_ids = torch.cat((query_ids, moment_ids), dim=0)
        attention_mask = torch.ones_like(input_ids)
        moment_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        moment_mask[-self.num_slots :] = True

        feature_path = self.video_feature_dir / f"{record.get('video_feature_key', record['video_id'])}.npz"
        features = np.load(feature_path)["features"]
        if features.ndim != 2 or features.shape[1] != self.hidden_size:
            raise ValueError(f"Invalid Qwen feature shape at {feature_path}: {features.shape}")
        video_features = torch.from_numpy(features.astype(np.float32, copy=False))

        duration = float(record["video_duration"])
        targets = (
            torch.tensor(record["intervals_sec"], dtype=torch.float32).reshape(-1, 2)
            / duration
        ).clamp(0.0, 1.0)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "moment_mask": moment_mask,
            "precomputed_video_features": video_features,
            "targets": targets,
            "duration": duration,
            "sample_id": record["sample_id"],
            "qid": int(record.get("qid", int(index))),
            "video_id": record["video_id"],
            "video_relpath": str(feature_path),
            "video_path": str(feature_path),
            "query": record["query"],
            "source": record.get("source", "soccer_gmr"),
            "source_split": record.get("source_split", "unknown"),
            "annotation_scope": record.get("annotation_scope", "complete_set"),
            "quality_flags": record.get("quality_flags", []),
            "frame_indices": [],
            "decoder_fps": 0.0,
        }


class SoccerCachedFeatureCollator:
    def __init__(self, pad_token_id: int, num_slots: int) -> None:
        self.pad_token_id = int(pad_token_id)
        self.num_slots = int(num_slots)

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        batch_size = len(examples)
        max_text_length = max(example["input_ids"].numel() for example in examples)
        max_video_length = max(
            example["precomputed_video_features"].shape[0] for example in examples
        )
        hidden_size = examples[0]["precomputed_video_features"].shape[1]

        input_ids = torch.full(
            (batch_size, max_text_length), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, max_text_length), dtype=torch.long)
        moment_mask = torch.zeros((batch_size, max_text_length), dtype=torch.bool)
        video_features = torch.zeros(
            (batch_size, max_video_length, hidden_size), dtype=torch.float32
        )
        video_mask = torch.zeros((batch_size, max_video_length), dtype=torch.bool)

        for batch_index, example in enumerate(examples):
            text_length = example["input_ids"].numel()
            text_start = max_text_length - text_length
            input_ids[batch_index, text_start:] = example["input_ids"]
            attention_mask[batch_index, text_start:] = example["attention_mask"]
            moment_mask[batch_index, text_start:] = example["moment_mask"]
            video_length = example["precomputed_video_features"].shape[0]
            video_features[batch_index, :video_length] = example[
                "precomputed_video_features"
            ]
            video_mask[batch_index, :video_length] = True

        if not torch.all(moment_mask.sum(dim=1) == self.num_slots):
            raise RuntimeError("Every sample must contain exactly num_slots moment tokens")
        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "moment_mask": moment_mask,
            "precomputed_video_features": video_features,
            "precomputed_video_mask": video_mask,
            "targets": [example["targets"] for example in examples],
            "durations": torch.tensor(
                [example["duration"] for example in examples], dtype=torch.float32
            ),
        }
        for key in (
            "sample_id",
            "qid",
            "video_id",
            "video_relpath",
            "video_path",
            "query",
            "source",
            "source_split",
            "annotation_scope",
            "quality_flags",
            "frame_indices",
            "decoder_fps",
        ):
            batch[key] = [example[key] for example in examples]
        return batch
