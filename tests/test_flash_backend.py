"""Training defaults must work without a CUDA device or a network in these tests."""
import sys
from pathlib import Path

import huggingface_hub as hub
import pytest
import torch
from huggingface_hub import constants

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gam"))
from vtg import flash_backend as flash


def test_training_default_is_job_wide(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: [(9, 0), (8, 0)][i])
    calls = []
    monkeypatch.setattr(flash, "_load_fa3", lambda *, download: calls.append(download))
    assert flash.default_training_attention([0, 1], download=True) == "sdpa"
    assert flash.default_training_attention([1]) == "sdpa"
    assert not calls
    assert flash.default_training_attention([0]) == "fa3"
    assert calls == [False]
    assert flash.resolve_kind("sdpa", 0) is None
    assert flash.resolve_kind("auto", 1) == "fa2"


def test_only_launcher_fetches_pinned_build(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.delenv("VTG_FA3_KERNEL_DIR", raising=False)
    downloads = []

    def unavailable(repo, **options):
        downloads.append((repo, options))
        raise OSError("offline")

    monkeypatch.setattr(hub, "snapshot_download", unavailable)
    assert flash.default_training_attention([0]) == "sdpa"
    with pytest.raises(FileNotFoundError):
        flash._load("fa3")  # An explicit request must still fail.
    assert not downloads
    assert flash.default_training_attention([0], download=True) == "sdpa"
    assert "using SDPA" in caplog.text
    [(repo, options)] = downloads
    assert repo == flash.FA3_REPO and options["revision"] == flash.FA3_REVISION
    assert options["allow_patterns"].startswith("build/torch") and "-cu128-" in options["allow_patterns"]
    monkeypatch.setenv("VTG_FA3_KERNEL_DIR", str(tmp_path))
    assert flash.default_training_attention([0], download=True) == "sdpa"
    monkeypatch.delenv("VTG_FA3_KERNEL_DIR")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert flash.default_training_attention([0], download=True) == "sdpa"
    assert len(downloads) == 1
