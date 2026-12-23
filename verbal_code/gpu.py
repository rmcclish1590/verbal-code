"""GPU facts the app, the tray and Whisper need, without a GPU library.

* Which engines can use a GPU here (``GPU_CAPABLE_ENGINES``), and what each
  needs: ``transcribe_cpp`` (Parakeet) a Vulkan driver, ``whisper`` an
  NVIDIA card. :mod:`verbal_code.vulkan` picks the Vulkan device.
* :func:`detect`: whether PyPI's CTranslate2, Whisper's runtime, can use an
  NVIDIA GPU: a working driver (``nvidia-smi``) and the CUDA 12 cuBLAS /
  cuDNN 9 libraries its wheel loads. It has no build for other GPUs.
* :func:`free_vram`: a device's free VRAM, re-read cheaply.

This module must stay cheap to import: it never imports ``ctranslate2``,
faster-whisper or any GPU library. Every probe is injectable (``sysfs_root``,
``run``, ``which``, ...) so tests drive it with a fake sysfs tree and fake
command output, and every subprocess call has a timeout of at most 5 s.
Detection never raises; a failure resolves to ``cpu`` with a reason.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

AMD_VENDOR = "0x1002"
NVIDIA_VENDOR = "0x10de"
PROBE_TIMEOUT_SECONDS = 5
# Where the cards are listed (tests point it away from the host's).
SYSFS_ROOT = "/sys"

# Engines that can run on the GPU here. Every other engine is CPU-only; the
# tray labels each model "(GPU)" or "(CPU)" from this (MCC-210).
# transcribe_cpp runs Parakeet on Vulkan (MCC-231).
GPU_CAPABLE_ENGINES = frozenset({"whisper", "transcribe_cpp"})
# The runtime each GPU engine needs: "cuda" (an NVIDIA GPU, through PyPI's
# CTranslate2) or "vulkan" (a Vulkan driver).
GPU_RUNTIME = {"whisper": "cuda", "transcribe_cpp": "vulkan"}

# Said wherever Whisper runs on the CPU of a machine with an AMD GPU
# (MCC-257): the log, the tray notification and gpu_required's error.
AMD_WHISPER_REASON = (
    "Whisper can't use an AMD GPU. To transcribe on the GPU, choose Parakeet "
    "on Vulkan (the transcribe_cpp engine) in the tray's Model menu"
)

# Where Vulkan loaders find installable client drivers (ICDs).
VULKAN_ICD_DIRS = ("/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d")


def vulkan_driver_present(icd_dirs: tuple[str, ...] | None = None) -> bool:
    """A Vulkan driver is installed (an ICD manifest exists). Reads files
    only: whether it drives a usable GPU is known once a model loads."""
    for directory in icd_dirs if icd_dirs is not None else VULKAN_ICD_DIRS:
        try:
            # lavapipe (lvp_icd) is Mesa's software rasterizer: the CPU.
            if any(name.endswith(".json") and not name.startswith("lvp_icd")
                   for name in os.listdir(directory)):
                return True
        except OSError:
            continue
    return False


# The installed-version stamp install.sh/update.sh write (scripts/install-lib.sh
# STAMP_FILE).
STAMP_FILE = os.path.expanduser("~/.local/share/verbal-code/installed-version")

RunFn = Callable[..., subprocess.CompletedProcess]


@dataclass
class GpuDevice:
    """One GPU as detection sees it."""

    vendor: str  # "amd" | "nvidia"
    name: str
    pci_id: str  # vendor:device, e.g. "10de:2786"
    pci_address: str = ""  # e.g. "0000:12:00.0"
    target: str = ""  # compute capability (NVIDIA)
    vram_total: int | None = None  # bytes
    vram_used: int | None = None  # bytes
    index: int | None = None  # CUDA device index
    supported: bool = False  # CTranslate2 can run on it

    @property
    def vram_free(self) -> int | None:
        if self.vram_total is None or self.vram_used is None:
            return None
        return max(self.vram_total - self.vram_used, 0)


@dataclass
class GpuReport:
    """What :func:`detect` found for Whisper."""

    vendor: str = "none"  # "nvidia" | "none"
    devices: list[GpuDevice] = field(default_factory=list)
    runtime_ok: bool = False
    runtime_detail: str = "no NVIDIA GPU found"
    recommended_backend: str = "cpu"  # "cuda" | "cpu"
    chosen: GpuDevice | None = None


# ── Small helpers ──

def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _read_int(path: str) -> int | None:
    value = _read(path)
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _probe(run: RunFn, cmd: list[str]) -> subprocess.CompletedProcess | None:
    """Run ``cmd``; None when it is missing, times out or fails to start."""
    try:
        return run(
            cmd, capture_output=True, text=True, timeout=PROBE_TIMEOUT_SECONDS
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _pci_cards(sysfs_root: str) -> list[tuple[str, str, str]]:
    """(vendor, pci_id, device_dir) per DRM card, one per PCI device."""
    seen: set[str] = set()
    cards = []
    for card in sorted(glob.glob(os.path.join(sysfs_root, "class/drm/card*"))):
        if not re.fullmatch(r"card\d+", os.path.basename(card)):
            continue  # connectors such as card1-DP-1
        device_dir = os.path.join(card, "device")
        vendor = (_read(os.path.join(device_dir, "vendor")) or "").lower()
        device = (_read(os.path.join(device_dir, "device")) or "").lower()
        if not vendor:
            continue
        address = os.path.basename(os.path.realpath(device_dir))
        if address in seen:
            continue
        seen.add(address)
        pci_id = f"{vendor.removeprefix('0x')}:{device.removeprefix('0x')}"
        cards.append((vendor, pci_id, device_dir))
    return cards


def _ld_cache(run: RunFn) -> str:
    result = _probe(run, ["ldconfig", "-p"])
    if result is None or result.returncode != 0:
        result = _probe(run, ["/sbin/ldconfig", "-p"])
    return result.stdout if result is not None and result.returncode == 0 else ""


_NVIDIA_LIBS = ("libcublas.so.12", "libcudnn.so.9")


def _nvidia_pip_lib_dirs() -> list[str]:
    """Library dirs of the nvidia-*-cu12 pip wheels, when installed."""
    dirs = []
    for site in sys.path:
        dirs += glob.glob(os.path.join(site, "nvidia", "*", "lib"))
    return dirs


def _detect_nvidia(
    cards: list[tuple[str, str, str]],
    run: RunFn,
    which: Callable[[str], str | None],
    exists: Callable[[str], bool],
    pip_lib_dirs: Callable[[], list[str]],
) -> GpuReport:
    devices = [
        GpuDevice(vendor="nvidia", name=f"NVIDIA GPU [{pci_id}]", pci_id=pci_id,
                  pci_address=os.path.basename(os.path.realpath(device_dir)))
        for _vendor, pci_id, device_dir in cards
    ]

    def failed(detail: str) -> GpuReport:
        return GpuReport("nvidia", devices, False, detail)

    smi = which("nvidia-smi")
    if smi is None:
        return failed("the NVIDIA driver is not installed (no nvidia-smi)")
    result = _probe(run, [
        smi,
        "--query-gpu=index,name,memory.total,memory.used,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    if result is None or result.returncode != 0:
        return failed("nvidia-smi failed (driver not loaded?)")

    smi_devices = []
    for line in result.stdout.strip().splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 5:
            continue
        try:
            index = int(cols[0])
            total = int(float(cols[2])) * 1024 * 1024
            used = int(float(cols[3])) * 1024 * 1024
        except ValueError:
            continue
        smi_devices.append(GpuDevice(
            vendor="nvidia", name=cols[1], pci_id=devices[0].pci_id if devices
            else "10de:?", target=cols[4], vram_total=total, vram_used=used,
            index=index, supported=True,
        ))
    if not smi_devices:
        return failed("nvidia-smi lists no GPU")

    ld_cache = _ld_cache(run)
    lib_dirs = pip_lib_dirs()
    missing = [
        lib for lib in _NVIDIA_LIBS
        if lib not in ld_cache
        and not any(exists(os.path.join(d, lib)) for d in lib_dirs)
    ]
    if missing:
        return GpuReport("nvidia", smi_devices, False,
                         f"CUDA libraries missing: {', '.join(missing)}")
    return GpuReport(
        "nvidia", smi_devices, True, "NVIDIA driver and CUDA 12 libraries found",
        "cuda", chosen=smi_devices[0],
    )


# ── Public entry points ──

def free_vram(
    device: GpuDevice,
    sysfs_root: str = "/sys",
    run: RunFn = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> int | None:
    """Free VRAM on a device detection already found, re-read now: two
    sysfs files on AMD, one ``nvidia-smi`` query on NVIDIA. Much cheaper
    than :func:`detect` (no library check), so the Whisper engine
    can re-check after every dictation (MCC-206). None when unknown."""
    try:
        if device.vendor == "amd" and device.pci_address:
            base = os.path.join(sysfs_root, "bus/pci/devices", device.pci_address)
            total = _read_int(os.path.join(base, "mem_info_vram_total"))
            used = _read_int(os.path.join(base, "mem_info_vram_used"))
        elif device.vendor == "nvidia" and device.index is not None:
            smi = which("nvidia-smi")
            result = smi and _probe(run, [
                smi, "--query-gpu=memory.total,memory.used",
                "--format=csv,noheader,nounits", "-i", str(device.index),
            ])
            if not result or result.returncode != 0:
                return None
            cols = [c.strip() for c in result.stdout.strip().split(",")]
            total, used = (int(float(c)) * 1024 * 1024 for c in cols[:2])
        else:
            return None
    except (ValueError, TypeError, OSError):
        return None
    if total is None or used is None:
        return None
    return max(total - used, 0)


def amd_gpu_present(sysfs_root: str | None = None) -> bool:
    """An AMD GPU is in the machine. Reads sysfs only; never raises."""
    try:
        return any(card[0] == AMD_VENDOR
                   for card in _pci_cards(sysfs_root or SYSFS_ROOT))
    except OSError:
        return False


def detect(
    sysfs_root: str | None = None,
    run: RunFn = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
    exists: Callable[[str], bool] = os.path.exists,
    nvidia_pip_lib_dirs: Callable[[], list[str]] = _nvidia_pip_lib_dirs,
) -> GpuReport:
    """Whether Whisper can use an NVIDIA GPU here. Never raises, and runs no
    command on a machine without an NVIDIA card."""
    try:
        cards = [c for c in _pci_cards(sysfs_root or SYSFS_ROOT)
                 if c[0] == NVIDIA_VENDOR]
        if not cards:
            return GpuReport()
        return _detect_nvidia(cards, run, which, exists, nvidia_pip_lib_dirs)
    except Exception as exc:  # noqa: BLE001 — detection must never break callers
        return GpuReport(runtime_detail=f"detection failed: {exc}")
