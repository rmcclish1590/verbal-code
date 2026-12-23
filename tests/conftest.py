"""Shared test setup."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys

import pytest

from verbal_code import gguf_models, vulkan


@pytest.fixture(autouse=True)
def _no_host_vulkan(monkeypatch):
    """Whether a Vulkan driver is installed (MCC-231) is read from no
    directory, so tests see none unless they say otherwise."""
    monkeypatch.setattr(vulkan, "VULKAN_ICD_DIRS", ())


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


@pytest.fixture(autouse=True)
def _transcribe_cpp_can_be_found(monkeypatch):
    """The app only looks for the package. Its wheels aren't on CI, so tests
    behave as if they were installed unless they say otherwise."""
    find_spec = importlib.util.find_spec

    def find(name, package=None):
        if name == "transcribe_cpp" and name not in sys.modules:
            return importlib.machinery.ModuleSpec(name, None)
        return find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", find)
