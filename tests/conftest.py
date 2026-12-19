"""Shared test setup."""

from __future__ import annotations

import pytest

from verbal_code import gpu, rocm_sdk


@pytest.fixture(autouse=True)
def _ubuntu_release_is_noble(monkeypatch):
    """Which ROCm packages a message names depends on the host's Ubuntu
    release (MCC-218). Tests see Ubuntu 24.04 (Linux Mint 22) unless they
    say otherwise, whatever the machine running them."""
    monkeypatch.setattr(gpu, "read_os_release",
                        lambda path=gpu.OS_RELEASE: {"UBUNTU_CODENAME": "noble"})


@pytest.fixture(autouse=True)
def _no_host_rocm_sdk(monkeypatch, tmp_path_factory):
    """AMD's ROCm libraries (MCC-223) are looked up in an empty scratch
    directory, never the host's ~/.local/share/verbal-code/rocm-sdk, and
    every test starts with nothing preloaded."""
    monkeypatch.setattr(rocm_sdk, "SDK_ROOT",
                        str(tmp_path_factory.mktemp("rocm-sdk") / "rocm-sdk"))
    monkeypatch.setattr(rocm_sdk, "_preload_tried", False)
    monkeypatch.setattr(rocm_sdk, "_preloaded", None)
