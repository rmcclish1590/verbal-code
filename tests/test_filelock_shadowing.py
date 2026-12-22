"""MCC-214: huggingface_hub's file locks must not leave broken FileLock
objects behind (the distro's older python3-filelock shadowed the venv's)."""

import gc
import inspect
import sys

import filelock


def test_filelock_accepts_fallback_to_soft():
    assert "fallback_to_soft" in inspect.signature(filelock.FileLock).parameters, (
        f"filelock {filelock.__version__} from {filelock.__file__} is too old; "
        "pyproject.toml pins >=3.24")


def test_hub_lock_leaves_no_unraisable_errors(tmp_path, monkeypatch):
    from huggingface_hub.utils import WeakFileLock

    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    with WeakFileLock(tmp_path / "x.lock"):
        pass
    gc.collect()
    assert unraisable == []
