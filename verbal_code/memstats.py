"""How much host RAM and VRAM a process uses (MCC-205).

* Host memory: RSS and PSS from ``/proc/<pid>/smaps_rollup``, falling back
  to ``VmRSS`` in ``/proc/<pid>/status`` (no PSS there) when the rollup is
  unreadable.
* VRAM on AMD (and any DRM driver that follows the fdinfo spec): the
  ``drm-resident-vram`` / ``drm-memory-vram`` values in
  ``/proc/<pid>/fdinfo/*``, counted once per DRM client: a dup'd file
  descriptor reports the same ``drm-client-id`` again.
* VRAM on NVIDIA: ``nvidia-smi --query-compute-apps``.

Like :mod:`verbal_code.gpu`, this module imports no GPU library, never
raises, and takes every probe as an argument (``proc_root``, ``run``,
``which``) so tests drive it with a fake ``/proc`` tree. A value that
cannot be read is ``None`` and prints as "unknown".
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass

PROBE_TIMEOUT_SECONDS = 5
PROC_ROOT = "/proc"

RunFn = Callable[..., subprocess.CompletedProcess]

# fdinfo keys holding a DRM client's VRAM, newest name first. Kernels since
# 6.x report drm-resident-vram; amdgpu also keeps the older drm-memory-vram.
_VRAM_KEYS = ("drm-resident-vram", "drm-memory-vram")
_UNITS = {"": 1, "B": 1, "KiB": 1024, "kB": 1024, "MiB": 1024 ** 2,
          "GiB": 1024 ** 3}

# Arguments the running app may have. Anything else (--doctor, --test-*,
# --list-*, ...) is a one-shot diagnostic run, not the app.
_APP_OPTIONS_WITH_VALUE = ("-c", "--config")


@dataclass
class MemorySnapshot:
    """One process's memory. Every field is bytes, or None when unknown."""

    rss: int | None = None
    pss: int | None = None
    vram: int | None = None

    def describe(self) -> str:
        """``pss=275 MiB rss=289 MiB vram=2287 MiB`` for the log."""
        return (f"pss={format_bytes(self.pss)} rss={format_bytes(self.rss)} "
                f"vram={format_bytes(self.vram)}")


def format_bytes(value: int | None) -> str:
    if value is None:
        return "unknown"
    return f"{value / 1024 ** 2:.0f} MiB"


def _parse_size(text: str) -> int | None:
    """``"2341852 KiB"`` / ``"8 MiB"`` / ``"0"`` -> bytes."""
    parts = text.split()
    if not parts:
        return None
    try:
        number = int(parts[0])
    except ValueError:
        return None
    unit = parts[1] if len(parts) > 1 else ""
    if unit not in _UNITS:
        return None
    return number * _UNITS[unit]


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _fields(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            out[key.strip()] = value.strip()
    return out


def host_memory(pid: int, proc_root: str = PROC_ROOT) -> tuple[int | None, int | None]:
    """(RSS, PSS) in bytes. PSS needs ``smaps_rollup``; without it only RSS
    is known, from ``status``."""
    rollup = _read(f"{proc_root}/{pid}/smaps_rollup")
    if rollup is not None:
        fields = _fields(rollup)
        rss = _parse_size(fields.get("Rss", ""))
        pss = _parse_size(fields.get("Pss", ""))
        if rss is not None or pss is not None:
            return rss, pss
    status = _read(f"{proc_root}/{pid}/status")
    if status is None:
        return None, None
    return _parse_size(_fields(status).get("VmRSS", "")), None


_Clients = dict[tuple[str, str], dict[str, str]]


def _drm_clients(pid: int, proc_root: str) -> _Clients | None:
    """Every DRM client the process has open, keyed by (device, client id).
    None when its fdinfo can't be listed (another user's process, no /proc)."""
    fdinfo = f"{proc_root}/{pid}/fdinfo"
    try:
        names = os.listdir(fdinfo)
    except OSError:
        return None
    clients: _Clients = {}
    for name in names:
        text = _read(os.path.join(fdinfo, name))
        if not text or "drm-client-id" not in text:
            continue
        fields = _fields(text)
        key = (fields.get("drm-pdev", ""), fields.get("drm-client-id", ""))
        clients.setdefault(key, fields)
    return clients


def _drm_vram(clients: _Clients) -> int | None:
    """Total VRAM across the clients that report it; None when none do."""
    total = None
    for fields in clients.values():
        for key in _VRAM_KEYS:
            size = _parse_size(fields.get(key, ""))
            if size is not None:
                total = (total or 0) + size
                break
    return total


WhichFn = Callable[[str], "str | None"]


def _nvidia_vram(pid: int, run: RunFn, which: WhichFn) -> int | None:
    """The process's VRAM summed over every NVIDIA GPU; 0 when it isn't
    listed, None when nvidia-smi is missing or fails."""
    if not which("nvidia-smi"):
        return None
    try:
        result = run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=PROBE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    total = 0
    for line in result.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2 or parts[0] != str(pid):
            continue
        try:
            total += int(parts[1]) * 1024 ** 2  # MiB
        except ValueError:
            return None
    return total


def process_vram(
    pid: int,
    proc_root: str = PROC_ROOT,
    run: RunFn = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> int | None:
    """VRAM the process holds, in bytes, or None when it can't be told.

    0 means the process has no GPU memory: its fdinfo is readable, no DRM
    client in it is unaccounted for, and nvidia-smi (if present) doesn't
    list it.
    """
    clients = _drm_clients(pid, proc_root)
    drm = _drm_vram(clients) if clients else None
    if drm is not None:
        return drm
    nvidia = _nvidia_vram(pid, run, which)
    if nvidia is not None:
        return nvidia
    if clients is None:
        return None
    # DRM clients without VRAM keys (e.g. the NVIDIA driver) can't be
    # measured here; a process with none holds no GPU memory.
    return None if clients else 0


def snapshot(
    pid: int | None = None,
    proc_root: str = PROC_ROOT,
    run: RunFn = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> MemorySnapshot:
    """Host RSS/PSS and VRAM of ``pid`` (default: this process). Never raises."""
    pid = os.getpid() if pid is None else pid
    try:
        rss, pss = host_memory(pid, proc_root)
    except Exception:  # noqa: BLE001 — reporting must never fail the caller
        rss = pss = None
    try:
        vram = process_vram(pid, proc_root, run, which)
    except Exception:  # noqa: BLE001
        vram = None
    return MemorySnapshot(rss=rss, pss=pss, vram=vram)


def mem_available(meminfo: str = f"{PROC_ROOT}/meminfo") -> int | None:
    """``MemAvailable`` from /proc/meminfo in bytes: what the kernel says can
    be allocated without swapping (MCC-209). None when unreadable."""
    text = _read(meminfo)
    if text is None:
        return None
    return _parse_size(_fields(text).get("MemAvailable", ""))


def trim_heap() -> bool:
    """Return freed heap to the OS with glibc's ``malloc_trim(0)``. Python
    and the inference libraries free a model's memory into the allocator,
    which keeps it, so RSS stays near its peak after an unload until this
    runs (measured: ~810 MB back after unloading large-v3-turbo int8).
    False, silently, where ``malloc_trim`` doesn't exist (musl, macOS)."""
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        return bool(libc.malloc_trim(0))
    except (OSError, AttributeError):
        return False


_M_MMAP_THRESHOLD = -3  # glibc mallopt parameter
_DEFAULT_MMAP_THRESHOLD = 128 * 1024


def pin_mmap_threshold(env: dict[str, str] | None = None) -> bool:
    """Put glibc's mmap threshold back to its 128 KiB default and stop it
    from adapting. Freeing a large model raises the threshold (up to
    32 MiB), so the next model's multi-MiB load buffers come from the heap
    and stay there after they are freed: a GPU load after a CPU model kept
    ~1.6 GB of host RAM (1890 vs 315 MiB PSS, MCC-206). An exported
    ``MALLOC_MMAP_THRESHOLD_`` wins. False where mallopt isn't available."""
    env = os.environ if env is None else env
    if "MALLOC_MMAP_THRESHOLD_" in env:
        return False
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        return bool(libc.mallopt(_M_MMAP_THRESHOLD, _DEFAULT_MMAP_THRESHOLD))
    except (OSError, AttributeError):
        return False


def is_app_cmdline(argv: list[str]) -> bool:
    """True for the running app: ``python -m verbal_code`` or the
    ``verbal-code`` console script, with at most a ``-c``/``--config``
    argument. A diagnostic run (``--doctor``, ``--test-*``, ...) is not it."""
    if len(argv) >= 3 and os.path.basename(argv[0]).startswith("python") \
            and argv[1:3] == ["-m", "verbal_code"]:
        rest = argv[3:]
    elif len(argv) >= 2 and os.path.basename(argv[1]) == "verbal-code" \
            and os.path.basename(argv[0]).startswith("python"):
        rest = argv[2:]
    elif argv and os.path.basename(argv[0]) == "verbal-code":
        rest = argv[1:]
    else:
        return False
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg in _APP_OPTIONS_WITH_VALUE:
            i += 2
        elif arg.startswith("--config="):
            i += 1
        else:
            return False
    return True


def find_app_pids(
    proc_root: str = PROC_ROOT,
    uid: int | None = None,
    exclude: int | None = None,
) -> list[int]:
    """Pids of this user's running Verbal Code apps, lowest first.
    ``exclude`` defaults to the calling process."""
    uid = os.getuid() if uid is None else uid
    exclude = os.getpid() if exclude is None else exclude
    pids = []
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return []
    for entry in entries:
        if not entry.isdigit() or int(entry) == exclude:
            continue
        path = os.path.join(proc_root, entry)
        try:
            if os.stat(path).st_uid != uid:
                continue
            with open(os.path.join(path, "cmdline"), "rb") as f:
                raw = f.read()
        except OSError:
            continue
        argv = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
        if is_app_cmdline(argv):
            pids.append(int(entry))
    return sorted(pids)
