"""Which Vulkan device the transcribe_cpp engine uses (MCC-232).

transcribe.cpp left to itself picks a device and can quietly end up on the
CPU, on integrated graphics or on Mesa's llvmpipe software renderer. The
installer instead chooses one with :func:`choose` (a discrete GPU first,
never a CPU device or a software renderer) and records its UUID in the
installed-version stamp as ``vulkan_device=``. The engine then opens
exactly that device, or reports "Vulkan device <uuid> not found".

Listing devices needs the native library, which starts the Vulkan runtime.
:func:`detect` therefore runs ``python -m verbal_code.tcpp_engine
--list-devices`` in a child process with a timeout. It never raises, and every
probe is injectable. Nothing here imports ``transcribe_cpp``.

:func:`choose` works on anything with the attributes of
``transcribe_cpp.BackendDevice`` (``kind``, ``device_type``,
``description``, ``device_id``, ``device_uuid``, ``memory_total``): the
library's own objects in the engine, :class:`VulkanDevice` from detection.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

DETECT_TIMEOUT_S = 15.0
_PROBE_TIMEOUT_S = 5.0

#: The installed-version stamp install.sh and update.sh write
#: (scripts/install-lib.sh STAMP_FILE; tests point this at a scratch path).
STAMP_FILE = os.path.expanduser("~/.local/share/verbal-code/installed-version")
logger = logging.getLogger(__name__)
#: Where free_vram reads the card's memory counters (tests point it away).
SYSFS_ROOT = "/sys"
STAMP_KEY = "vulkan_device"

#: Debian packages the engine needs: the loader and Mesa's drivers (RADV).
REQUIRED_PACKAGES = ("libvulkan1", "mesa-vulkan-drivers")

# Where Vulkan loaders find installable client drivers (ICDs).
VULKAN_ICD_DIRS = ("/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d")

_SOFTWARE_RENDERERS = ("llvmpipe", "lavapipe", "softpipe", "swiftshader")


@dataclass(frozen=True)
class VulkanDevice:
    """One device as the native library lists it."""

    kind: str
    device_type: str
    description: str
    device_id: str | None = None  # PCI address
    device_uuid: str | None = None
    memory_total: int = 0
    memory_free: int = 0

    @classmethod
    def from_json(cls, item: dict) -> VulkanDevice:
        return cls(
            kind=str(item.get("kind", "")),
            device_type=str(item.get("device_type", "")),
            description=str(item.get("description", "")),
            device_id=item.get("device_id"),
            device_uuid=item.get("device_uuid"),
            memory_total=int(item.get("memory_total") or 0),
            memory_free=int(item.get("memory_free") or 0),
        )


def describe(device: Any) -> str:
    """Description, UUID and PCI address on one line."""
    parts = [device.description or "unnamed device"]
    if device.device_uuid:
        parts.append(f"UUID {device.device_uuid}")
    if device.device_id:
        parts.append(f"PCI {device.device_id}")
    return ", ".join(parts)


def is_software(device: Any) -> bool:
    """A CPU device or a software renderer: never chosen."""
    if device.device_type == "cpu":
        return True
    name = (device.description or "").lower()
    return any(renderer in name for renderer in _SOFTWARE_RENDERERS)


def choose(devices: Iterable[Any], uuid: str | None = None) -> Any | None:
    """The device the engine should open.

    With ``uuid`` (the stamp's): the Vulkan device with that UUID, or None.
    Without: the best hardware Vulkan GPU, discrete before integrated, then
    the one with the most memory; None when there is none.
    """
    vulkan = [d for d in devices if d.kind == "vulkan"]
    if uuid:
        return next((d for d in vulkan if d.device_uuid == uuid), None)
    candidates = [d for d in vulkan if not is_software(d)
                  and d.device_type in ("gpu", "igpu")]
    if not candidates:
        return None
    return min(candidates,
               key=lambda d: (d.device_type != "gpu",
                              -(getattr(d, "memory_total", 0) or 0)))


@dataclass
class VulkanReport:
    """What detection found. ``error`` says why nothing was listed."""

    devices: list[VulkanDevice] = field(default_factory=list)
    error: str | None = None

    @property
    def chosen(self) -> VulkanDevice | None:
        return choose(self.devices)


Runner = Callable[..., Any]


def _default_run(cmd: list[str], **kwargs: Any) -> Any:
    return subprocess.run(cmd, **kwargs)


def detect(run: Runner | None = None, timeout: float = DETECT_TIMEOUT_S,
           python: str | None = None) -> VulkanReport:
    """List the Vulkan devices from a child process. Never raises."""
    run = run or _default_run
    cmd = [python or sys.executable, "-m", "verbal_code.tcpp_engine",
           "--list-devices"]
    try:
        result = run(cmd, capture_output=True, text=True, timeout=timeout,
                     cwd="/")
    except subprocess.TimeoutExpired:
        return VulkanReport(error=f"device listing timed out after {timeout:.0f} s")
    except OSError as exc:
        return VulkanReport(error=f"device listing failed: {exc}")
    if result.returncode != 0:
        lines = (result.stderr or "").strip().splitlines()
        why = lines[-1] if lines else f"exit {result.returncode}"
        return VulkanReport(error=f"device listing failed: {why}")
    try:
        items = json.loads(result.stdout)
        devices = [VulkanDevice.from_json(i) for i in items]
    except (ValueError, TypeError, AttributeError) as exc:
        return VulkanReport(error=f"device listing unreadable: {exc}")
    return VulkanReport(devices=devices)


def _dpkg_lines(package: str, fmt: str, run: Runner | None) -> list[str]:
    """One line per installed architecture of ``package``: with i386 enabled
    (Steam pulls in ``libvulkan1:i386``), dpkg-query prints the format once
    per architecture, so the format ends in a newline and each line counts."""
    run = run or _default_run
    try:
        result = run(["dpkg-query", "-W", "-f", fmt + "\n", package],
                     capture_output=True, text=True, timeout=_PROBE_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    return [line.strip() for line in (result.stdout or "").splitlines()
            if line.strip()]


def mesa_version(run: Runner | None = None) -> str | None:
    """The installed mesa-vulkan-drivers version, or None."""
    lines = _dpkg_lines("mesa-vulkan-drivers", "${Version}", run)
    return lines[0] if lines else None


def missing_packages(run: Runner | None = None) -> list[str]:
    """Which of :data:`REQUIRED_PACKAGES` dpkg doesn't list as installed.
    Empty when dpkg itself can't be asked (not a Debian system)."""
    run = run or _default_run
    try:
        run(["dpkg-query", "--version"], capture_output=True,
            timeout=_PROBE_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return []
    return [p for p in REQUIRED_PACKAGES
            if "install ok installed" not in _dpkg_lines(p, "${Status}", run)]


def driver_present(icd_dirs: tuple[str, ...] | None = None) -> bool:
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


def free_vram(pci_address: str | None,
              sysfs_root: str | None = None) -> int | None:
    """Free VRAM on the card at ``pci_address`` (``0000:12:00.0``) from the
    amdgpu driver's sysfs counters (MCC-241). It counts every process's use, Ollama's
    included. None when the address is unknown or the card isn't amdgpu."""
    if not pci_address:
        return None
    base = os.path.join(sysfs_root or SYSFS_ROOT, "bus/pci/devices", pci_address)
    try:
        with open(os.path.join(base, "mem_info_vram_total")) as f:
            total = int(f.read().strip())
        with open(os.path.join(base, "mem_info_vram_used")) as f:
            used = int(f.read().strip())
    except (OSError, ValueError):
        return None
    return max(total - used, 0)


def stamp_device(stamp_file: str | None = None) -> str | None:
    """The UUID the installer recorded (``vulkan_device=``), or None."""
    value = stamp_field(STAMP_KEY, stamp_file)
    return value if value != "none" else None


def no_gpu_recorded(stamp_file: str | None = None) -> bool:
    """The installer looked for a Vulkan GPU and there was none. False when
    it found one, or couldn't tell (:func:`machine_field`)."""
    return stamp_field(STAMP_KEY, stamp_file) == "none"


def stamp_field(name: str, stamp_file: str | None = None) -> str | None:
    """A ``name=value`` line of the installed-version stamp, or None."""
    try:
        with open(stamp_file or STAMP_FILE) as f:
            for line in f:
                key, _, value = line.strip().partition("=")
                if key == name and value:
                    return value
    except OSError:
        return None
    return None


def set_stamp_field(name: str, value: str, stamp_file: str | None = None) -> bool:
    """Write ``name=value`` into an existing stamp, replacing the line if
    there is one; atomic (a temp file, then rename). False when there is no
    stamp (a run from a source checkout) or it can't be written."""
    import tempfile

    path = stamp_file or STAMP_FILE
    try:
        with open(path) as f:
            lines = [line for line in f.read().splitlines()
                     if line.partition("=")[0] != name]
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".stamp-")
        with os.fdopen(fd, "w") as f:
            f.write("\n".join([*lines, f"{name}={value}"]) + "\n")
        os.replace(tmp, path)
    except OSError as exc:
        logger.debug("Could not update %s: %s", path, exc)
        return False
    return True


def machine_field(report: VulkanReport, missing: list[str]) -> str:
    """``vulkan_device=…`` for :func:`main`'s line: the GPU's UUID, ``none``
    when there is no GPU, or ``unknown`` when that can't be told: the listing
    failed, a driver package is missing, or the GPU has no UUID."""
    chosen = report.chosen
    if chosen is not None:
        value = chosen.device_uuid or "unknown"
    else:
        value = "unknown" if report.error or missing else "none"
    return f"{STAMP_KEY}={value}"


def install_hint(missing: list[str]) -> str:
    """One line naming the missing packages and the command."""
    names = " ".join(missing)
    return (f"Parakeet on the GPU needs {names}: sudo apt install {names}")


def main(argv: list[str] | None = None) -> int:
    """``python -m verbal_code.vulkan``: one line for the install scripts,
    ``vulkan_device=<uuid|none|unknown> missing=<packages|none>``. Exits 0 even
    when nothing is found."""
    del argv
    missing = missing_packages()
    print(machine_field(detect(), missing), f"missing={','.join(missing) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
