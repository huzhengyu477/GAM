"""Training defaults must work without a CUDA device or a network in these tests."""
import sys
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub as hub
import pytest
import torch
from huggingface_hub import constants

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gam"))
from vtg import flash_backend as flash


@pytest.mark.parametrize("requested", [None, "auto"])
def test_training_auto_is_job_wide(monkeypatch, requested):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: [(9, 0), (8, 0), (7, 5)][i])
    calls = []
    monkeypatch.setattr(flash, "_load", lambda kind, *, download: calls.append((kind, download)))
    assert flash.training_attention(requested, [0, 1], download=True) == "sdpa"
    assert flash.training_attention(requested, [2]) == "sdpa"
    for explicit in ("sdpa", "fa2", "fa3"):
        assert flash.training_attention(explicit, [0], download=True) == explicit
    assert not calls
    assert flash.training_attention(requested, [0]) == "fa3"
    assert flash.training_attention(requested, [1], download=True) == "fa2"
    assert calls == [("fa3", False), ("fa2", True)]


def test_use_installed_fa2(monkeypatch):
    monkeypatch.delenv("VTG_FA2_KERNEL_DIR", raising=False)
    local = SimpleNamespace(flash_attn_func=object(), __version__="2.8.0")
    monkeypatch.setitem(sys.modules, "flash_attn", local)
    assert flash._load("fa2", download=True) == (local.flash_attn_func, "flash_attn 2.8.0")


@pytest.mark.parametrize("major,kind", [(8, "fa2"), (9, "fa3")])
def test_only_launcher_fetches_pinned_build(monkeypatch, tmp_path, caplog, major, kind):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (major, 0))
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setitem(sys.modules, "flash_attn", None)
    override = f"VTG_{kind.upper()}_KERNEL_DIR"
    monkeypatch.delenv(override, raising=False)
    downloads = []

    def unavailable(repo, **options):
        downloads.append((repo, options))
        raise OSError("offline")

    monkeypatch.setattr(hub, "snapshot_download", unavailable)
    assert flash.training_attention("auto", [0]) == "sdpa"
    with pytest.raises(FileNotFoundError):
        flash._load(kind)  # An explicit request must still fail.
    assert not downloads
    assert flash.training_attention("auto", [0], download=True) == "sdpa"
    assert "using SDPA" in caplog.text
    [(repo, options)] = downloads
    kernel, revision = flash.FLASH_BUILDS[kind]
    assert repo == f"kernels-community/{kernel}" and options["revision"] == revision
    assert options["token"] is False
    assert options["allow_patterns"].startswith("build/torch") and "-cu128-" in options["allow_patterns"]
    monkeypatch.setenv(override, str(tmp_path))
    assert flash.training_attention("auto", [0], download=True) == "sdpa"
    monkeypatch.delenv(override)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert flash.training_attention("auto", [0], download=True) == "sdpa"
    assert len(downloads) == 1
