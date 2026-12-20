"""Shared test setup."""

from __future__ import annotations

import pytest

from verbal_code import gguf_models, gpu, rocm_sdk, vulkan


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


@pytest.fixture(autouse=True)
def _no_host_vulkan(monkeypatch):
    """Whether a Vulkan driver is installed (MCC-231) is read from no
    directory, so tests see none unless they say otherwise."""
    monkeypatch.setattr(gpu, "VULKAN_ICD_DIRS", ())


@pytest.fixture(autouse=True)
def _no_host_gguf_cache(monkeypatch, tmp_path_factory):
    """transcribe.cpp model files (MCC-230) are looked up in an empty
    scratch directory, never the host's ~/.cache/verbal-code/gguf: a test
    must neither hash nor delete a real 730 MB model."""
    monkeypatch.setattr(gguf_models, "DEFAULT_GGUF_CACHE_DIR",
                        str(tmp_path_factory.mktemp("gguf")))


@pytest.fixture(autouse=True)
def _no_host_vulkan_probes(monkeypatch, tmp_path_factory):
    """Vulkan detection (MCC-232) runs no child process, no dpkg-query and
    reads no installed-version stamp of the host's: tests inject them."""
    def no_run(cmd, **kwargs):
        raise FileNotFoundError(f"test: {cmd[0]} not run")

    monkeypatch.setattr(vulkan, "_default_run", no_run)
    monkeypatch.setattr(vulkan, "SYSFS_ROOT",
                        str(tmp_path_factory.mktemp("sysfs")))
    monkeypatch.setattr(vulkan, "STAMP_FILE",
                        str(tmp_path_factory.mktemp("stamp") / "installed-version"))
