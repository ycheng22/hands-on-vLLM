"""Unit tests for Hugging Face cache configuration and model resolution."""

from __future__ import annotations

import os
from pathlib import Path

from app.hf_config import (
    DEFAULT_HF_HOME,
    get_cached_model_path,
    get_hf_home,
    is_model_cached,
)


def test_default_hf_home_path() -> None:
    """Verify DEFAULT_HF_HOME points to D:/huggingface_cache or /mnt/d mount."""
    expected_win = Path("D:/huggingface_cache")
    expected_wsl = Path("/mnt/d/huggingface_cache")
    assert DEFAULT_HF_HOME in (expected_win, expected_wsl)


def test_get_hf_home_exports_env(monkeypatch) -> None:
    """Test get_hf_home returns Path and sets HF_HOME in environment."""
    test_dir = "D:/custom_hf_cache"
    monkeypatch.setenv("HF_HOME", test_dir)

    home = get_hf_home()
    assert home == Path(test_dir)
    assert os.environ.get("HF_HOME") == test_dir


def test_get_cached_model_path_found(tmp_path: Path) -> None:
    """Test model path detection when snapshots exist in HF hub cache."""
    model_id = "test-org/test-model"
    snapshot_dir = tmp_path / "hub" / "models--test-org--test-model" / "snapshots" / "main_hash"
    snapshot_dir.mkdir(parents=True)
    (snapshot_dir / "config.json").write_text("{}", encoding="utf-8")

    cached_path = get_cached_model_path(model_id, hf_home=tmp_path)
    assert cached_path == snapshot_dir
    assert is_model_cached(model_id, hf_home=tmp_path) is True


def test_get_cached_model_path_not_found(tmp_path: Path) -> None:
    """Test model detection when model is not in cache."""
    model_id = "nonexistent/model"
    assert get_cached_model_path(model_id, hf_home=tmp_path) is None
    assert is_model_cached(model_id, hf_home=tmp_path) is False
