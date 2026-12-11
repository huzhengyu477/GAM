from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .model import (
    INTERVAL_COMPATIBLE_INITIALIZATION_KEYS,
    INTERVAL_ZERO_INITIALIZATION_KEYS,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


class JsonlLogger:
    def __init__(self, path: str | Path, truncate: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if truncate:
            self.path.write_text("", encoding="utf-8")

    def log(self, values: dict[str, Any]) -> None:
        record = {"time_unix": time.time(), **values}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def atomic_torch_save(value: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open('wb') as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _tensors_to_cpu(value: Any) -> Any:
    """Copy tensors in a checkpoint tree to CPU while preserving its containers."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        converted = value.__class__()
        for key, item in value.items():
            converted[key] = _tensors_to_cpu(item)
        if hasattr(value, "_metadata"):
            converted._metadata = _tensors_to_cpu(value._metadata)
        return converted
    if isinstance(value, list):
        return [_tensors_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        converted_items = tuple(_tensors_to_cpu(item) for item in value)
        if hasattr(value, "_fields"):
            return value.__class__(*converted_items)
        return converted_items
    return value


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
    }
    state["torch_cuda"] = (
        [item.cpu() for item in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else []
    )
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_states = state.get("torch_cuda", [])
    if cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda_states])


def save_checkpoint(
    path: str | Path,
    model,
    step: int,
    epoch: float,
    config: dict[str, Any],
    optimizer=None,
    scheduler=None,
    extra_state: dict[str, Any] | None = None,
) -> None:
    checkpoint: dict[str, Any] = {
        "model": _tensors_to_cpu(model.state_dict()),
        "step": int(step),
        "epoch": float(epoch),
        "config": config,
        "rng_state": capture_rng_state(),
    }
    if extra_state:
        checkpoint.update(extra_state)
    if optimizer is not None:
        checkpoint["optimizer"] = _tensors_to_cpu(optimizer.state_dict())
    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()
    atomic_torch_save(checkpoint, path)


def load_checkpoint(
    path: str | Path,
    model,
    optimizer=None,
    scheduler=None,
    map_location: str | torch.device = "cpu",
    restore_random_state: bool = False,
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if restore_random_state and "rng_state" in checkpoint:
        restore_rng_state(checkpoint["rng_state"])
    return checkpoint


def load_checkpoint_with_moment_expansion(
    path: str | Path,
    model,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Initialize a model checkpoint while allowing K to grow.

    Every shared parameter must have an identical name and shape except
    ``moment_tokens``. Existing moment tokens are copied in order and any new
    rows retain the model's freshly initialized values. A legacy checkpoint may
    omit only explicitly allowlisted interval-fusion parameters. Parameters
    that directly affect the step-zero output must be zero; the correspondence
    video projection may retain its random initialization because the zero
    bilinear gate blocks it. Every other missing or unexpected key is rejected.
    Optimizer, scheduler, step, and RNG state are deliberately not restored.
    """

    checkpoint = torch.load(
        path,
        map_location=map_location,
        mmap=True,
        weights_only=False,
    )
    checkpoint_state = checkpoint["model"]
    current_state = model.state_dict()
    missing = set(current_state) - set(checkpoint_state)
    unexpected = set(checkpoint_state) - set(current_state)
    disallowed_missing = missing - INTERVAL_COMPATIBLE_INITIALIZATION_KEYS
    if disallowed_missing or unexpected:
        raise ValueError(
            "Initialization checkpoint keys differ from the current model: "
            f"missing={sorted(missing)[:10]}, "
            f"unexpected={sorted(unexpected)[:10]}"
        )

    initialized_state: dict[str, torch.Tensor] = {}
    expanded_parameter = None
    new_parameters = []
    for name, current_value in current_state.items():
        if name not in checkpoint_state:
            requires_zero = name in INTERVAL_ZERO_INITIALIZATION_KEYS
            if requires_zero and torch.count_nonzero(current_value).item() != 0:
                raise ValueError(
                    f"New fusion parameter {name} must be zero initialized to "
                    "preserve the baseline output"
                )
            initialized_state[name] = current_value
            new_parameters.append(
                {
                    "name": name,
                    "shape": list(current_value.shape),
                    "initialization": (
                        "zeros" if requires_zero else "model_default_gated_by_zero"
                    ),
                }
            )
            continue
        checkpoint_value = checkpoint_state[name]
        if checkpoint_value.shape == current_value.shape:
            initialized_state[name] = checkpoint_value
            continue
        if name != "moment_tokens":
            raise ValueError(
                f"Cannot initialize {name}: checkpoint shape "
                f"{tuple(checkpoint_value.shape)} != current shape "
                f"{tuple(current_value.shape)}"
            )
        if (
            checkpoint_value.ndim != current_value.ndim
            or checkpoint_value.shape[1:] != current_value.shape[1:]
            or checkpoint_value.shape[0] > current_value.shape[0]
        ):
            raise ValueError(
                "moment_tokens can only expand along axis 0: checkpoint shape "
                f"{tuple(checkpoint_value.shape)}, current shape "
                f"{tuple(current_value.shape)}"
            )
        expanded = current_value.detach().clone()
        copied_rows = int(checkpoint_value.shape[0])
        expanded[:copied_rows].copy_(
            checkpoint_value.to(device=expanded.device, dtype=expanded.dtype)
        )
        initialized_state[name] = expanded
        expanded_parameter = {
            "name": name,
            "checkpoint_shape": list(checkpoint_value.shape),
            "current_shape": list(current_value.shape),
            "copied_rows": copied_rows,
            "new_rows": int(current_value.shape[0] - copied_rows),
        }

    model.load_state_dict(initialized_state, strict=True)
    return {
        "checkpoint": str(Path(path).expanduser().resolve()),
        "checkpoint_step": int(checkpoint.get("step", -1)),
        "checkpoint_epoch": float(checkpoint.get("epoch", -1.0)),
        "expanded_parameter": expanded_parameter,
        "new_parameters": new_parameters,
        "optimizer_restored": False,
        "scheduler_restored": False,
    }


def capture_environment() -> dict[str, Any]:
    packages: dict[str, str] = {}
    for module_name in (
        "torch",
        "transformers",
        "scipy",
        "decord",
        "av",
        "fla",
        "causal_conv1d",
        "tilelang",
    ):
        try:
            module = __import__(module_name)
            packages[module_name] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:
            packages[module_name] = f"unavailable: {type(exc).__name__}: {exc}"

    gpu = None
    if torch.cuda.is_available():
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            "cuda": torch.version.cuda,
        }
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_commit = None
    return {
        "python": sys.version,
        "executable": sys.executable,
        "packages": packages,
        "gpu": gpu,
        "git_commit": git_commit,
    }
