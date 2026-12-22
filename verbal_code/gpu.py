"""GPU detection for Whisper acceleration (MCC-194).

Answers one question for the installer, ``--doctor`` and the Whisper engine:
which CTranslate2 *backend* can this machine use?

* ``rocm``: an AMD GPU whose gfx target the pinned ROCm wheel was built for,
  with a working ROCm 7 runtime (``rocminfo``, ``/dev/kfd``) and every
  shared library the wheel loads, followed through their own dependencies
  (``libamdhip64.so.7``, ``libhipblas.so.3``, ``libhiprand.so.1``,
  ``librocrand.so.1``, ...; MCC-201).
* ``cuda``: an NVIDIA GPU with a working driver (``nvidia-smi``) and the CUDA
  12 cuBLAS / cuDNN 9 libraries the PyPI ``ctranslate2`` wheel loads.
* ``cpu``: everything else, including any probe that fails or times out.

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
import sysconfig
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

AMD_VENDOR = "0x1002"
NVIDIA_VENDOR = "0x10de"
BACKENDS = ("rocm", "cuda", "cpu")
OVERRIDE_ENV = "VERBAL_CODE_GPU_BACKEND"
PROBE_TIMEOUT_SECONDS = 5

# gfx targets the pinned CTranslate2 ROCm wheel is compiled for
# (python/tools/prepare_build_environment_linux_rocm.sh at the pinned tag;
# see verbal_code/ct2_backend.py). Anything else, such as a Ryzen 5600G's
# gfx90c iGPU, cannot run it.
ROCM_BUILT_TARGETS = (
    "gfx1030", "gfx1031", "gfx1032", "gfx1035",
    "gfx1100", "gfx1101", "gfx1102", "gfx1103",
    "gfx1150", "gfx1151",
    "gfx1200", "gfx1201",
)
# The subset AMD's ROCm 7.2 support matrix lists for Radeon cards.
ROCM_OFFICIAL_TARGETS = ("gfx1100", "gfx1101", "gfx1200", "gfx1201")

ROCM_LIB_DIR = "/opt/rocm/lib"
LD_SO_CONF = "/etc/ld.so.conf"
# Where the loader still looks after its cache (glibc's built-in path on
# Debian/Ubuntu x86-64): a library here loads even when the cache is stale.
# Ubuntu's own ROCm packages (26.04+, Linux Mint 27) install here (MCC-218).
SYSTEM_LIB_DIRS = (
    "/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu",
    "/lib64", "/usr/lib64", "/lib", "/usr/lib",
)
OS_RELEASE = "/etc/os-release"
# Ubuntu releases whose ROCm 7 comes only from AMD's repository
# (repo.radeon.com, under /opt/rocm): Linux Mint 21 and 22. Later ones ship
# it in their own archive, under other package names (MCC-218).
AMD_REPO_CODENAMES = frozenset({"jammy", "noble"})
# The libraries the pinned wheel needs, and their packages, live beside the
# pin: verbal_code.ct2_backend.ROCM_WHEEL_NEEDS / ROCM_LIBRARIES (MCC-201).
# glibc and the compiler runtime are always present; never walked.
_BASE_LIBS = frozenset({
    "libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1",
    "ld-linux-x86-64.so.2", "libgcc_s.so.1", "libstdc++.so.6",
})
ROCMINFO_FALLBACK = "/opt/rocm/bin/rocminfo"
GROUPS_HINT = (
    "add your user to the 'render' and 'video' groups "
    "(sudo usermod -aG render,video $USER), then log out and in"
)

# Engines that can run on the GPU here. Every other engine is CPU-only; the
# tray labels each model "(GPU)" or "(CPU)" from this (MCC-210).
# transcribe_cpp runs Parakeet on Vulkan (MCC-231).
GPU_CAPABLE_ENGINES = frozenset({"whisper", "transcribe_cpp"})
# The runtime each GPU engine needs: "ct2" (the CTranslate2 GPU build the
# install chose) or "vulkan" (a Vulkan driver).
GPU_RUNTIME = {"whisper": "ct2", "transcribe_cpp": "vulkan"}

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

# The Whisper model a GPU install defaults to (MCC-210), from the MCC-207
# baseline: large-v3-turbo and distil-large-v3.5 both had 0% WER on the
# clips; distil-large-v3.5 was 13-19% faster (304/415 vs 362/469 ms on
# 3.8/15.4 s clips; Parakeet on CPU 174/483 ms) and is English-only.
# large-v3-turbo stays the default because it is multilingual; it peaks at
# ~2.8 GiB VRAM. A card with less than 4 GiB free gets distil-small.en
# (~1.3 GiB peak).
GPU_WHISPER_MODEL = "large-v3-turbo"
GPU_WHISPER_SMALL_MODEL = "distil-small.en"
GPU_WHISPER_LARGE_MIN_FREE = 4 * 1024 ** 3

# The installed-version stamp install.sh/update.sh write (scripts/install-lib.sh
# STAMP_FILE); its gpu_backend= line is the backend marker (MCC-195).
STAMP_FILE = os.path.expanduser("~/.local/share/verbal-code/installed-version")

RunFn = Callable[..., subprocess.CompletedProcess]

# LibraryStatus.status values
LIB_OK = "ok"  # in the loader cache
LIB_LD_PATH = "ld_path"  # under ROCM_LIB_DIR, which the loader isn't configured for
LIB_STALE = "stale"  # under ROCM_LIB_DIR, configured, but the cache predates it
LIB_MISSING = "missing"


@dataclass
class LibraryStatus:
    """One shared library the ROCm wheel needs, directly or indirectly."""

    name: str
    status: str
    package: str = ""  # apt package that ships it, when known
    path: str = ""
    needed_by: str = ""  # "" when the wheel itself needs it

    def describe(self) -> str:
        """The doctor's status column."""
        package = f" (package {self.package})" if self.package else ""
        if self.status == LIB_OK:
            return "ok" + package
        if self.status == LIB_LD_PATH:
            return f"ok via LD_LIBRARY_PATH={os.path.dirname(self.path)}" + package
        if self.status == LIB_STALE:
            return "on disk but not in the loader cache: run sudo ldconfig"
        by = f", needed by {self.needed_by}" if self.needed_by else ""
        if self.package:
            return f"missing{by}: sudo apt install {self.package}"
        return f"missing{by}: find its package with apt-file search {self.name}"


@dataclass
class GpuDevice:
    """One GPU as detection sees it."""

    vendor: str  # "amd" | "nvidia"
    name: str
    pci_id: str  # vendor:device, e.g. "1002:7590"
    pci_address: str = ""  # e.g. "0000:12:00.0"
    target: str = ""  # gfx target (AMD) or compute capability (NVIDIA)
    vram_total: int | None = None  # bytes
    vram_used: int | None = None  # bytes
    index: int | None = None  # HIP / CUDA device index
    supported: bool = False  # the backend's build can run on it
    official: bool = False  # vendor-certified (AMD: ROCm 7.2 support list)

    @property
    def vram_free(self) -> int | None:
        if self.vram_total is None or self.vram_used is None:
            return None
        return max(self.vram_total - self.vram_used, 0)

    def support_note(self) -> str:
        if self.vendor != "amd":
            return ""
        if self.official:
            return "officially supported by ROCm 7.2"
        if self.supported:
            return "built but not AMD-certified; may work"
        return "not supported by the ROCm wheel"


@dataclass
class GpuReport:
    """What detection found. ``recommended_backend`` is the answer."""

    vendor: str = "none"  # "amd" | "nvidia" | "both" | "none"
    devices: list[GpuDevice] = field(default_factory=list)
    runtime_ok: bool = False
    runtime_detail: str = "no GPU found"
    recommended_backend: str = "cpu"
    chosen: GpuDevice | None = None
    # True when the ROCm libraries resolve only from /opt/rocm/lib, not from
    # the dynamic linker cache: the launcher must then add it to
    # LD_LIBRARY_PATH (MCC-198).
    needs_ld_library_path: bool = False
    # One actionable line when a GPU exists but can't be used, and its fix
    # alone (a command or a pointer) for --doctor's verdict.
    hint: str = ""
    fix: str = ""
    # Every library the ROCm wheel would load, when an AMD GPU got as far
    # as the library check (MCC-201).
    libraries: list[LibraryStatus] = field(default_factory=list)
    # Information that needs no action to keep working, e.g. a slower
    # rocBLAS build or stale loader-cache entries (MCC-218).
    notes: list[str] = field(default_factory=list)
    # Whether the system's rocBLAS links hipBLASLt; None when no rocBLAS was
    # checked. False selects AMD's own libraries (rocm_sdk, MCC-223).
    rocblas_hipblaslt: bool | None = None

    def library_problems(self) -> list[LibraryStatus]:
        """The libraries that would stop the ROCm wheel from importing."""
        return [lib for lib in self.libraries
                if lib.status in (LIB_MISSING, LIB_STALE)]

    def machine_line(self, python: str | None = None) -> str:
        """``backend=rocm gfx=gfx1200 index=0 python=cp312 ld_path=0``: the
        line install-lib.sh parses."""
        chosen = self.chosen
        parts = [f"backend={self.recommended_backend}"]
        if chosen is not None and chosen.vendor == "amd":
            parts.append(f"gfx={chosen.target}")
        elif chosen is not None:
            parts.append(f"cc={chosen.target or 'unknown'}")
        if chosen is not None and chosen.index is not None:
            parts.append(f"index={chosen.index}")
        parts.append(f"python={python or python_tag()}")
        parts.append(f"ld_path={int(self.needs_ld_library_path)}")
        whisper_model = gpu_whisper_model(self)
        if whisper_model:
            parts.append(f"whisper_model={whisper_model}")
        return " ".join(parts)

    def summary(self) -> str:
        """One human line, e.g. for install.sh's [OK] message."""
        chosen = self.chosen
        if self.recommended_backend == "cpu":
            return f"no usable GPU ({self.runtime_detail}) → backend: cpu"
        assert chosen is not None
        return (
            f"{chosen.name} ({chosen.target}), {self.runtime_detail} "
            f"→ GPU backend: {self.recommended_backend}"
        )


@dataclass
class _VendorResult:
    devices: list[GpuDevice]
    runtime_ok: bool
    detail: str
    chosen: GpuDevice | None = None
    needs_ld_library_path: bool = False
    hint: str = ""
    fix: str = ""
    libraries: list[LibraryStatus] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    rocblas_hipblaslt: bool | None = None


_README_FIX = "see README → GPU acceleration"


def _rocm_fix(source: str) -> str:
    """How to install the ROCm runtime the wheel needs, for its source."""
    if source == "amd":
        return "install ROCm 7 from AMD's repository (" + _README_FIX + ")"
    from verbal_code.ct2_backend import ROCM_UBUNTU_PACKAGES

    return "sudo apt install " + " ".join(ROCM_UBUNTU_PACKAGES)


def read_os_release(path: str = OS_RELEASE) -> dict[str, str]:
    """/etc/os-release as a dict ({} when unreadable)."""
    return parse_os_release(_read(path) or "")


def parse_os_release(text: str) -> dict[str, str]:
    release: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip():
            release[key.strip()] = value.strip().strip('"').strip("'")
    return release


def rocm_package_source(
    hip_path: str = "", release: Mapping[str, str] | None = None
) -> str:
    """Where this machine's ROCm comes from: "amd" (AMD's repository, under
    /opt/rocm) or "ubuntu" (the distribution's archive). From where
    libamdhip64 loads when it does; else from the Ubuntu release Mint is
    based on (MCC-218)."""
    if hip_path:
        real = os.path.realpath(hip_path)
        return "amd" if real.startswith("/opt/rocm") or \
            hip_path.startswith("/opt/rocm") else "ubuntu"
    release = read_os_release() if release is None else release
    codename = release.get("UBUNTU_CODENAME") or release.get("VERSION_CODENAME", "")
    return "amd" if codename in AMD_REPO_CODENAMES else "ubuntu"


# ── Small helpers ──

def gpu_whisper_model(report: GpuReport) -> str | None:
    """The Whisper model to recommend for this GPU, or None without a usable
    one: large-v3-turbo with at least 4 GiB of VRAM free (or, when used
    VRAM can't be read, 4 GiB in total), else distil-small.en."""
    if report.recommended_backend == "cpu":
        return None
    device = report.chosen
    free = None
    if device is not None:
        free = device.vram_free
        if free is None:
            free = device.vram_total
    if free is not None and free >= GPU_WHISPER_LARGE_MIN_FREE:
        return GPU_WHISPER_MODEL
    return GPU_WHISPER_SMALL_MODEL


def python_tag(
    version: tuple[int, int] | None = None, free_threaded: bool | None = None
) -> str:
    """The CPython wheel tag of this interpreter: ``cp312``, or ``cp314t``
    for a free-threaded (no-GIL) build."""
    major, minor = version or sys.version_info[:2]
    if free_threaded is None:
        free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    return f"cp{major}{minor}{'t' if free_threaded else ''}"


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


def _parse_ld_cache(text: str) -> dict[str, str]:
    """``ldconfig -p`` as {soname: path}, 64-bit entries first."""
    cache: dict[str, str] = {}
    for line in text.splitlines():
        match = re.match(r"^\s*(\S+)\s+\(([^)]*)\)\s+=>\s+(\S+)", line)
        if match is None:
            continue
        name, flags, path = match.groups()
        if "x86-64" in flags or name not in cache:
            cache[name] = path
    return cache


def ld_conf_dirs(conf: str = LD_SO_CONF) -> list[str]:
    """The directories the dynamic loader is configured to cache:
    ``/etc/ld.so.conf`` and the files it includes."""
    dirs: list[str] = []

    def parse(path: str, depth: int) -> None:
        for raw in (_read(path) or "").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("include") and len(line.split(None, 1)) == 2:
                pattern = line.split(None, 1)[1]
                if not os.path.isabs(pattern):
                    pattern = os.path.join(os.path.dirname(path), pattern)
                if depth < 3:
                    for included in sorted(glob.glob(pattern)):
                        parse(included, depth + 1)
            else:
                dirs.append(line)

    parse(conf, 0)
    return dirs


def _same_dir(a: str, b: str) -> bool:
    def norm(path: str) -> str:
        return os.path.realpath(path.rstrip("/") or "/")
    return norm(a) == norm(b)


def _check_rocm_libraries(
    ld_cache: str,
    exists: Callable[[str], bool],
    rocm_lib_dir: str,
    needed: Callable[[str], list[str]],
    conf_dirs: list[str],
    roots: tuple[str, ...],
    table: Mapping[str, tuple[str, tuple[str, ...]]],
    system_dirs: tuple[str, ...] = SYSTEM_LIB_DIRS,
) -> tuple[list[LibraryStatus], set[str]]:
    """Every library the ROCm wheel would load, in one pass, and the
    directories of loader-cache entries that point at deleted files.

    Starts from the wheel's own needs (``roots``) and follows the real
    DT_NEEDED entries of each ROCm library it finds, wherever it is
    (/opt/rocm/lib for AMD's packages, the multiarch directory for
    Ubuntu's; MCC-218); ``ldd`` on the wheel can't do that for a library
    that is itself missing. For a missing library, ``table``'s known
    dependencies are checked instead, so hiprand and the rocrand behind it
    show up together. Distribution libraries are checked but not walked.

    A cache entry whose file is gone (left by a removed ROCm, e.g. after an
    OS upgrade) doesn't count: like the loader, the check then looks in the
    system directories.
    """
    from verbal_code.ct2_backend import DISTRIBUTION_LIBRARIES

    cache = _parse_ld_cache(ld_cache)
    # The cache can lag the disk only when the loader is configured for the
    # ROCm directory: then `sudo ldconfig` is the fix. Otherwise the launcher
    # puts the directory on LD_LIBRARY_PATH (MCC-198).
    configured = any(_same_dir(d, rocm_lib_dir) for d in conf_dirs) or any(
        _same_dir(os.path.dirname(p), rocm_lib_dir) for p in cache.values()
    )
    results: list[LibraryStatus] = []
    stale_cache_dirs: set[str] = set()
    seen: set[str] = set()
    queue = [(name, "") for name in roots]
    while queue:
        name, parent = queue.pop(0)
        if name in seen or name in _BASE_LIBS:
            continue
        seen.add(name)
        package, known_needs = table.get(name, ("", ()))
        on_disk = os.path.join(rocm_lib_dir, name)
        cached = cache.get(name, "")
        if cached and not exists(cached):
            stale_cache_dirs.add(os.path.dirname(cached))
            cached = ""
        system = next((os.path.join(d, name) for d in system_dirs
                       if exists(os.path.join(d, name))), "")
        if cached:
            status, path = LIB_OK, cached
        elif system:
            status, path = LIB_OK, system
        elif exists(on_disk):
            status, path = (LIB_STALE if configured else LIB_LD_PATH), on_disk
        else:
            status, path = LIB_MISSING, ""
        results.append(LibraryStatus(name, status, package, path, parent))
        if status == LIB_MISSING:
            children = known_needs
        elif _same_dir(os.path.dirname(path), rocm_lib_dir) or (
            name in table and name not in DISTRIBUTION_LIBRARIES
        ):
            children = tuple(needed(path))
        else:
            children = ()
        queue.extend((child, name) for child in children)
    return results, stale_cache_dirs


def _library_failure(
    problems: list[LibraryStatus], source: str = "amd"
) -> tuple[str, str, str]:
    """(detail, fix, hint) naming every problem library, the packages to
    install and whether ``sudo ldconfig`` is needed. Never runs either."""
    missing = [lib for lib in problems if lib.status == LIB_MISSING]
    stale = [lib for lib in problems if lib.status == LIB_STALE]
    parts, commands = [], []
    if missing:
        parts.append("ROCm libraries missing: " + ", ".join(
            f"{lib.name} ({lib.package or 'package unknown'})" for lib in missing))
        packages = list(dict.fromkeys(lib.package for lib in missing if lib.package))
        if packages:
            commands.append("sudo apt install " + " ".join(packages))
        unknown = [lib.name for lib in missing if not lib.package]
        if unknown:
            commands.append("apt-file search " + unknown[0])
    if stale:
        parts.append("installed but not in the loader cache: "
                     + ", ".join(lib.name for lib in stale))
    if missing or stale:
        commands.append("sudo ldconfig")
    detail = "; ".join(parts)
    fix = " && ".join(commands)
    hint = (
        f"AMD GPU and ROCm runtime found, but CTranslate2 can't load until "
        f"you fix this. {detail}. Run: {fix}"
        + ((" (packages from AMD's ROCm repository)" if source == "amd"
            else " (packages from Ubuntu's archive)") if missing else "")
        + ", then rerun ./install.sh or verbal-code --doctor --fix. "
        "See README → GPU acceleration."
    )
    return detail, fix, hint


# ── AMD ──

def _parse_rocminfo(text: str) -> list[dict[str, str]]:
    """GPU agents in rocminfo order, each {name, marketing, bdfid}."""
    agents: list[dict[str, str]] = []
    for block in re.split(r"^\*+\s*\nAgent \d+\s*\n\*+\s*$", text, flags=re.M)[1:]:
        fields: dict[str, str] = {}
        for line in block.splitlines():
            # Top-level agent fields are indented two spaces; the nested ISA
            # section repeats "Name:" deeper.
            match = re.match(r"^  (\S[^:]*):\s*(.*?)\s*$", line)
            if match and match.group(1) not in fields:
                fields[match.group(1)] = match.group(2)
        if fields.get("Device Type") != "GPU":
            continue
        name = fields.get("Name", "")
        if not re.fullmatch(r"gfx[0-9a-f]+", name):
            continue
        agents.append({
            "name": name,
            "marketing": fields.get("Marketing Name", ""),
            "bdfid": fields.get("BDFID", ""),
        })
    return agents


def _bdfid_to_address(bdfid: str) -> str:
    """rocminfo's BDFID (bus<<8 | device<<3 | function) as a PCI address."""
    try:
        value = int(bdfid)
    except ValueError:
        return ""
    return f"{value >> 8:02x}:{(value >> 3) & 0x1f:02x}.{value & 0x7}"


def _detect_amd(
    cards: list[tuple[str, str, str]],
    run: RunFn,
    which: Callable[[str], str | None],
    kfd_path: str,
    access: Callable[[str, int], bool],
    exists: Callable[[str], bool],
    rocm_lib_dir: str,
    needed: Callable[[str], list[str]],
    conf_dirs: Callable[[], list[str]],
    release: Mapping[str, str],
    system_dirs: tuple[str, ...] = SYSTEM_LIB_DIRS,
) -> _VendorResult:
    by_address: dict[str, GpuDevice] = {}
    for _vendor, pci_id, device_dir in cards:
        address = os.path.basename(os.path.realpath(device_dir))
        by_address[address] = GpuDevice(
            vendor="amd",
            name=f"AMD GPU [{pci_id}]",
            pci_id=pci_id,
            pci_address=address,
            vram_total=_read_int(os.path.join(device_dir, "mem_info_vram_total")),
            vram_used=_read_int(os.path.join(device_dir, "mem_info_vram_used")),
        )
    devices = list(by_address.values())

    # Before libamdhip64 is found, the release decides which packages to
    # name (MCC-218).
    source = rocm_package_source(release=release)

    def failed(detail: str, fix: str = "", hint: str = "") -> _VendorResult:
        fix = fix or _rocm_fix(source)
        return _VendorResult(devices, False, detail, fix=fix, hint=hint or (
            f"AMD GPU found but {detail}. To fix: {fix}."
        ))

    rocminfo = which("rocminfo") or (
        ROCMINFO_FALLBACK if exists(ROCMINFO_FALLBACK) else None
    )
    if rocminfo is None:
        return failed("ROCm 7 runtime not detected (no rocminfo)")
    result = _probe(run, [rocminfo])
    if result is None:
        return failed("rocminfo did not run (timed out or failed to start)")
    if result.returncode != 0:
        if "permission" in (result.stdout + result.stderr).lower():
            return failed("no permission to use the GPU", GROUPS_HINT,
                          f"ROCm: {GROUPS_HINT}.")
        return failed(f"rocminfo exited with status {result.returncode}",
                      "run rocminfo to see the error")
    agents = _parse_rocminfo(result.stdout)
    if not agents:
        return failed("rocminfo lists no GPU agent")

    if not exists(kfd_path) or not access(kfd_path, os.R_OK | os.W_OK):
        return failed(
            f"{kfd_path} is not accessible", GROUPS_HINT,
            f"AMD GPU found but {kfd_path} is not accessible: {GROUPS_HINT}.",
        )

    ld_cache = _ld_cache(run)
    cache = _parse_ld_cache(ld_cache)

    def locate(lib: str) -> str:
        """Where the loader (or LD_LIBRARY_PATH=rocm_lib_dir) finds ``lib``,
        anywhere: a live cache entry, a system directory, or the ROCm
        directory; "" when nowhere."""
        candidates = [cache.get(lib, ""),
                      *(os.path.join(d, lib) for d in system_dirs),
                      os.path.join(rocm_lib_dir, lib)]
        return next((c for c in candidates if c and exists(c)), "")

    hip = locate("libamdhip64.so.7")
    if not hip:
        if locate("libamdhip64.so.6"):
            return failed("ROCm 6.x found; ROCm 7 required")
        return failed("ROCm 7 runtime not detected (no libamdhip64.so.7)")
    source = rocm_package_source(hip)
    # The wheel needs far more than the HIP runtime package
    # (rocm-hip-runtime) ships: check the whole chain before anyone swaps
    # the wheel in (MCC-201).
    from verbal_code.ct2_backend import ROCM_WHEEL_NEEDS, rocm_libraries

    libraries, stale_dirs = _check_rocm_libraries(
        ld_cache, exists, rocm_lib_dir, needed, conf_dirs(), ROCM_WHEEL_NEEDS,
        rocm_libraries(source), system_dirs)
    notes = _library_notes(libraries, stale_dirs)
    rocblas = next((lib for lib in libraries
                    if lib.name == "librocblas.so.5" and lib.path), None)
    hipblaslt = (None if rocblas is None
                 else "libhipblaslt.so.1" in needed(rocblas.path))
    problems = [lib for lib in libraries if lib.status in (LIB_MISSING, LIB_STALE)]
    if problems:
        detail, fix, hint = _library_failure(problems, source)
        result = failed(detail, fix, hint)
        result.libraries = libraries
        result.notes = notes
        return result
    in_rocm_dir = any(lib.status == LIB_LD_PATH for lib in libraries)

    # HIP numbers the GPU agents in rocminfo's order, unsupported iGPUs
    # included, so the HIP index is the position among *all* GPU agents.
    chosen: GpuDevice | None = None
    for index, agent in enumerate(agents):
        address = _bdfid_to_address(agent["bdfid"])
        device = next(
            (d for a, d in by_address.items() if address and a.endswith(address)),
            None,
        )
        if device is None:
            device = GpuDevice(vendor="amd", name="AMD GPU", pci_id="1002:?")
            devices.append(device)
        device.target = agent["name"]
        device.index = index
        if agent["marketing"] and agent["marketing"] != "AMD Radeon Graphics":
            device.name = agent["marketing"]
        elif agent["marketing"]:
            device.name = f"{agent['marketing']} [{device.pci_id}]"
        device.supported = device.target in ROCM_BUILT_TARGETS
        device.official = device.target in ROCM_OFFICIAL_TARGETS
        if chosen is None and device.supported:
            chosen = device

    if hipblaslt is False:
        notes.insert(0, _hipblaslt_note(chosen))
    if chosen is None:
        found = ", ".join(a["name"] for a in agents)
        result = failed(f"no GPU target the ROCm wheel supports (found {found})",
                        _README_FIX)
        result.libraries = libraries
        result.notes = notes
        return result
    return _VendorResult(
        devices,
        True,
        "ROCm 7 runtime and libraries found"
        + (" (Ubuntu's packages)" if source == "ubuntu" else ""),
        chosen=chosen,
        needs_ld_library_path=in_rocm_dir,
        libraries=libraries,
        notes=notes,
        rocblas_hipblaslt=hipblaslt,
    )


def _hipblaslt_note(chosen: GpuDevice | None) -> str:
    """The system's rocBLAS has no hipBLASLt (Ubuntu's ROCm packages): what
    that means for this GPU, and whether AMD's own libraries cover it."""
    from verbal_code import rocm_sdk

    base = "This rocBLAS (Ubuntu's ROCm packages) is built without hipBLASLt"
    family = rocm_sdk.family_for(chosen.target) if chosen else None
    if family is None:
        return (f"{base}, so Whisper on the GPU may be slower than with AMD's "
                "ROCm. See README → GPU acceleration.")
    generic = f"{base} and has only generic kernels for {chosen.target}"
    sdk = rocm_sdk.installed()
    if sdk is not None and sdk.family == family and not rocm_sdk.disabled():
        return (f"{generic}. Whisper uses AMD's ROCm {rocm_sdk.VERSION} "
                f"libraries instead ({sdk.path}).")
    return (f"{generic}, so Whisper on the GPU is about 2x slower. ./update.sh or "
            f"verbal-code --doctor --fix downloads AMD's ROCm {rocm_sdk.VERSION} "
            f"libraries (~{family.download_size // 1_000_000_000 + 1} GB) to fix "
            "that.")


def _library_notes(
    libraries: list[LibraryStatus],
    stale_dirs: set[str],
) -> list[str]:
    """Things about the ROCm libraries worth knowing that need no fix."""
    notes = []
    gone = sorted(d for d in stale_dirs if d)
    if gone:
        notes.append(
            "The loader cache still lists ROCm libraries in "
            + ", ".join(gone) + ", which no longer exist (an earlier ROCm "
            "install); they load from elsewhere. sudo ldconfig clears them."
        )
    return notes


# ── NVIDIA ──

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
) -> _VendorResult:
    devices = [
        GpuDevice(vendor="nvidia", name=f"NVIDIA GPU [{pci_id}]", pci_id=pci_id,
                  pci_address=os.path.basename(os.path.realpath(device_dir)))
        for _vendor, pci_id, device_dir in cards
    ]

    def failed(detail: str) -> _VendorResult:
        return _VendorResult(devices, False, detail, fix=_README_FIX, hint=(
            f"NVIDIA GPU found but {detail}. See README → GPU acceleration."
        ))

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
            index=index, supported=True, official=True,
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
        return _VendorResult(
            smi_devices, False, f"CUDA libraries missing: {', '.join(missing)}",
            fix="install the CUDA 12 cuBLAS and cuDNN 9 libraries (" + _README_FIX
            + ")",
            hint=(
                "NVIDIA GPU found but the CUDA 12 cuBLAS / cuDNN 9 libraries are "
                f"missing ({', '.join(missing)}). See README → GPU acceleration."
            ),
        )
    return _VendorResult(
        smi_devices, True, "NVIDIA driver and CUDA 12 libraries found",
        chosen=smi_devices[0],
    )


# ── Public entry point ──

def free_vram(
    device: GpuDevice,
    sysfs_root: str = "/sys",
    run: RunFn = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> int | None:
    """Free VRAM on a device detection already found, re-read now: two
    sysfs files on AMD, one ``nvidia-smi`` query on NVIDIA. Much cheaper
    than :func:`detect` (no rocminfo, no library walk), so the Whisper
    engine can re-check after every dictation (MCC-206). None when unknown."""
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


def detect(
    sysfs_root: str = "/sys",
    run: RunFn = subprocess.run,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    kfd_path: str = "/dev/kfd",
    access: Callable[[str, int], bool] = os.access,
    exists: Callable[[str], bool] = os.path.exists,
    rocm_lib_dir: str = ROCM_LIB_DIR,
    nvidia_pip_lib_dirs: Callable[[], list[str]] = _nvidia_pip_lib_dirs,
    needed: Callable[[str], list[str]] | None = None,
    conf_dirs: Callable[[], list[str]] = ld_conf_dirs,
    os_release: Callable[[], Mapping[str, str]] | None = None,
    system_lib_dirs: tuple[str, ...] = SYSTEM_LIB_DIRS,
) -> GpuReport:
    """Detect the GPU and recommend a CTranslate2 backend. Never raises.
    ``needed`` reads a library's DT_NEEDED entries (default: elf_needed);
    ``conf_dirs`` lists the directories the loader is configured for;
    ``os_release`` and ``system_lib_dirs`` say which release's ROCm
    packages apply and where they install (MCC-218)."""
    env = os.environ if env is None else env
    try:
        return _detect(sysfs_root, run, env, which, kfd_path, access, exists,
                       rocm_lib_dir, nvidia_pip_lib_dirs, needed or elf_needed,
                       conf_dirs, os_release or read_os_release, system_lib_dirs)
    except Exception as exc:  # noqa: BLE001 — detection must never break callers
        return GpuReport(runtime_detail=f"detection failed: {exc}")


def _detect(sysfs_root, run, env, which, kfd_path, access, exists,
            rocm_lib_dir, nvidia_pip_lib_dirs, needed, conf_dirs,
            os_release=None, system_lib_dirs=SYSTEM_LIB_DIRS) -> GpuReport:
    os_release = os_release or read_os_release
    cards = _pci_cards(sysfs_root)
    amd_cards = [c for c in cards if c[0] == AMD_VENDOR]
    nvidia_cards = [c for c in cards if c[0] == NVIDIA_VENDOR]

    results: dict[str, _VendorResult] = {}
    if amd_cards:
        results["rocm"] = _detect_amd(amd_cards, run, which, kfd_path, access,
                                      exists, rocm_lib_dir, needed, conf_dirs,
                                      os_release(), system_lib_dirs)
    if nvidia_cards:
        results["cuda"] = _detect_nvidia(nvidia_cards, run, which, exists,
                                         nvidia_pip_lib_dirs)
    if not results:
        return GpuReport()

    vendor = "both" if len(results) == 2 else (
        "amd" if "rocm" in results else "nvidia"
    )
    devices = [d for r in results.values() for d in r.devices]
    libraries = results["rocm"].libraries if "rocm" in results else []
    notes = results["rocm"].notes if "rocm" in results else []
    working = {b: r for b, r in results.items() if r.runtime_ok}

    override = (env.get(OVERRIDE_ENV) or "").strip().lower()
    if override == "cpu":
        return GpuReport(vendor, devices, False,
                         f"{OVERRIDE_ENV}=cpu forces the CPU backend", "cpu",
                         libraries=libraries, notes=notes)
    if override in ("rocm", "cuda"):
        if override not in working:
            detail = (results[override].detail if override in results
                      else f"no {override} GPU found")
            failure = results.get(override, _VendorResult([], False, ""))
            return GpuReport(vendor, devices, False,
                             f"{OVERRIDE_ENV}={override}, but {detail}", "cpu",
                             hint=failure.hint, fix=failure.fix or _README_FIX,
                             libraries=libraries, notes=notes)
        backend = override
    elif working:
        # Both usable: the one with more VRAM wins.
        backend = max(
            working,
            key=lambda b: (working[b].chosen.vram_total or 0)
            if working[b].chosen else 0,
        )
    else:
        # A GPU exists but nothing works: report the first failure's hint.
        first = next(iter(results.values()))
        return GpuReport(vendor, devices, False, first.detail, "cpu",
                         hint=first.hint, fix=first.fix, libraries=libraries,
                         notes=notes)

    chosen_result = working[backend]
    return GpuReport(
        vendor=vendor,
        devices=devices,
        runtime_ok=True,
        runtime_detail=chosen_result.detail,
        recommended_backend=backend,
        chosen=chosen_result.chosen,
        needs_ld_library_path=chosen_result.needs_ld_library_path,
        libraries=libraries,
        notes=notes,
        rocblas_hipblaslt=chosen_result.rocblas_hipblaslt,
    )


# ── What is installed (no ctranslate2 import) ──

def read_marker(stamp_file: str | None = None) -> str | None:
    """The backend recorded at install time (``gpu_backend=`` in the stamp),
    or None when the stamp predates GPU support."""
    text = _read(stamp_file or STAMP_FILE)
    if text is None:
        return None
    for line in text.splitlines():
        if line.startswith("gpu_backend="):
            value = line.partition("=")[2].strip()
            return value if value in BACKENDS else None
    return None


def write_marker(
    backend: str,
    wheel: str | None = None,
    ld_library_path: bool = False,
    stamp_file: str | None = None,
) -> bool:
    """Record ``backend`` in the stamp, keeping its other lines (version,
    commit, ...). Same keys install-lib.sh's write_stamp writes. Returns
    False when there is no stamp, i.e. no install to record it for."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}")
    stamp_file = stamp_file or STAMP_FILE
    text = _read(stamp_file)
    if text is None:
        return False
    keys = {"gpu_backend", "ct2_wheel", "rocm_ld_path"}
    lines = [ln for ln in text.splitlines() if ln.partition("=")[0] not in keys]
    lines.append(f"gpu_backend={backend}")
    if backend == "rocm" and wheel:
        lines.append(f"ct2_wheel={wheel}")
    if backend == "rocm" and ld_library_path:
        lines.append("rocm_ld_path=1")
    tmp = f"{stamp_file}.new"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, stamp_file)
    return True


def installed_ct2_flavor() -> tuple[str, str | None]:
    """(flavor, version) of the venv's ctranslate2 without importing it:
    ``rocm`` when its bundled ``libctranslate2`` links ``libamdhip64``,
    ``pypi`` otherwise, ``missing`` when it isn't installed."""
    from importlib import metadata

    try:
        dist = metadata.distribution("ctranslate2")
    except metadata.PackageNotFoundError:
        return "missing", None
    libs = [
        str(dist.locate_file(f)) for f in (dist.files or [])
        if re.search(r"libctranslate2[^/]*\.so", str(f))
    ]
    for lib in libs:
        if any(n.startswith("libamdhip64.so") for n in elf_needed(lib)):
            return "rocm", dist.version
    return "pypi", dist.version


def installed_gpu_backend() -> str | None:
    """``rocm`` or ``cuda`` when the install recorded a GPU backend that is
    still in place (a pip upgrade can swap the ROCm build of CTranslate2 for
    PyPI's), else None. Reads files only; imports no GPU library."""
    marker = read_marker()
    if marker not in ("rocm", "cuda"):
        return None
    if marker == "rocm" and installed_ct2_flavor()[0] != "rocm":
        return None
    return marker


def elf_needed(path: str) -> list[str]:
    """The DT_NEEDED entries of a 64-bit little-endian ELF shared library
    (what ``readelf -d`` lists), or [] when it can't be read. Reads only the
    headers and the dynamic section, not the whole (large) library."""
    import struct

    try:
        with open(path, "rb") as f:
            header = f.read(64)
            if header[:4] != b"\x7fELF" or header[4] != 2 or header[5] != 1:
                return []
            phoff, = struct.unpack_from("<Q", header, 32)
            phentsize, phnum = struct.unpack_from("<HH", header, 54)
            f.seek(phoff)
            table = f.read(phentsize * phnum)
            loads, dynamic = [], None
            for i in range(phnum):
                p_type, _flags, offset, vaddr, _paddr, filesz, _memsz, _align = (
                    struct.unpack_from("<IIQQQQQQ", table, i * phentsize)
                )
                if p_type == 1:  # PT_LOAD
                    loads.append((vaddr, offset, filesz))
                elif p_type == 2:  # PT_DYNAMIC
                    dynamic = (offset, filesz)
            if dynamic is None:
                return []
            f.seek(dynamic[0])
            dyn = f.read(dynamic[1])
            needed, strtab, strsz = [], None, 0
            for i in range(0, len(dyn) - 15, 16):
                tag, value = struct.unpack_from("<qQ", dyn, i)
                if tag == 0:  # DT_NULL
                    break
                if tag == 1:  # DT_NEEDED
                    needed.append(value)
                elif tag == 5:  # DT_STRTAB (a virtual address)
                    strtab = value
                elif tag == 10:  # DT_STRSZ
                    strsz = value
            if strtab is None:
                return []
            start = next(
                (off + strtab - va for va, off, size in loads
                 if va <= strtab < va + size),
                None,
            )
            if start is None:
                return []
            f.seek(start)
            strings = f.read(strsz)
    except (OSError, struct.error):
        return []
    return [
        strings[n:strings.index(b"\0", n)].decode(errors="replace")
        for n in needed if n < len(strings) and b"\0" in strings[n:]
    ]


def runtime_report(config: dict, **probes) -> GpuReport | None:
    """Detection for the running app: only when Whisper is the engine and
    ``stt.whisper.device`` may use a GPU (``auto`` or ``cuda``). None
    otherwise, so CPU-only engines pay nothing at startup. Sysfs plus one
    ``rocminfo`` run (tens of milliseconds; each probe is capped at 5 s)."""
    from verbal_code.transcriber import selected_engine

    stt = config.get("stt") or {}
    if selected_engine(config) != "whisper":
        return None
    if (stt.get("whisper") or {}).get("device", "auto") not in ("auto", "cuda"):
        return None
    return detect(**probes)
