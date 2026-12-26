"""The checkout, launch directory and dataset staging directory can all differ."""
import sys
from pathlib import Path

from huggingface_hub import constants

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tools/build_data"))
import _common
import build_stage


def test_worker_paths_survive_directory_change(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", "hub cache")
    monkeypatch.setenv("VTG_FA2_KERNEL_DIR", "local/fa2")
    monkeypatch.setenv("VTG_FA3_KERNEL_DIR", "local/fa3")
    env = _common.child_env()
    monkeypatch.chdir(REPO)
    assert Path(env["HF_HUB_CACHE"]) == tmp_path / "hub cache"
    for kind in ("fa2", "fa3"):
        assert Path(env[f"VTG_{kind.upper()}_KERNEL_DIR"]) == tmp_path / "local" / kind


def test_release_paths_do_not_depend_on_mount(tmp_path):
    relative = "data/media/EG-VQA/part/clip.mp4"
    raw = str(tmp_path / "another mount" / relative)
    video = "videos/eg_vqa/part/clip.mp4"
    for source in (raw, relative):
        assert build_stage.L.release_plan({"raw_realpath": source}) == {"video": video}
    assert build_stage.L.canonical({"raw_path": "data/media/EG-VQA/../x"}) is None
    assert build_stage.L.canonical({"raw_path": "data/media/EG-VQA-other/x"}) is None
    record = {"video_path": raw, "feature_path": raw + ".npy", "url": "https://example.org/video"}
    cleaned, changed = build_stage.clean_annotation(record, video)
    assert changed and cleaned == {"video_path": video, "url": record["url"]}
