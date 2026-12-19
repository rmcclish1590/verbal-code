"""Shared test setup."""

from __future__ import annotations

import pytest

from verbal_code import gpu


@pytest.fixture(autouse=True)
def _ubuntu_release_is_noble(monkeypatch):
    """Which ROCm packages a message names depends on the host's Ubuntu
    release (MCC-218). Tests see Ubuntu 24.04 (Linux Mint 22) unless they
    say otherwise, whatever the machine running them."""
    monkeypatch.setattr(gpu, "read_os_release",
                        lambda path=gpu.OS_RELEASE: {"UBUNTU_CODENAME": "noble"})
