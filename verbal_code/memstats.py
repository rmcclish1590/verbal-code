"""How much host RAM and VRAM a process uses (MCC-205).

* Host memory: RSS and PSS from ``/proc/<pid>/smaps_rollup``, falling back
  to ``VmRSS`` in ``/proc/<pid>/status`` (no PSS there) when the rollup is
  unreadable.
* VRAM on AMD (and any DRM driver that follows the fdinfo spec): the
  ``drm-resident-vram`` / ``drm-memory-vram`` values in
  ``/proc/<pid>/fdinfo/*``, counted once per DRM client: a dup'd file
  descriptor reports the same ``drm-client-id`` again.
* VRAM on NVIDIA: ``nvidia-smi --query-compute-apps``.
* CPU time (MCC-224): user plus system ticks from ``/proc/<pid>/stat``.
* GPU time (MCC-224): the ``drm-engine-gfx`` / ``drm-engine-compute``
  counters in the same fdinfo entries. ROCm work never reaches them (see
  :func:`gpu_engine_ns`); for that, amdgpu's device-wide
  ``gpu_busy_percent`` is what can be sampled.

Like :mod:`verbal_code.gpu`, this module imports no GPU library, never
raises, and takes every probe as an argument (``proc_root``, ``sys_root``,
``run``, ``which``) so tests drive it with a fake ``/proc`` tree. A value that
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


def descendants(pid: int | None = None, proc_root: str = PROC_ROOT) -> list[int]:
    """Every live child of ``pid``, recursively (the transcribe.cpp worker,
    MCC-235), from each thread's ``task/<tid>/children``. Never raises."""
    pid = os.getpid() if pid is None else pid
    found: list[int] = []
    todo = [pid]
    while todo:
        parent = todo.pop()
        try:
            tids = os.listdir(f"{proc_root}/{parent}/task")
        except OSError:
            continue
        for tid in tids:
            text = _read(f"{proc_root}/{parent}/task/{tid}/children") or ""
            for child in text.split():
                if child.isdigit() and int(child) not in found:
                    found.append(int(child))
                    todo.append(int(child))
    return found


def _sum(values: list[int | None]) -> int | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def tree_snapshot(pid: int | None = None, proc_root: str = PROC_ROOT,
                  **kwargs) -> MemorySnapshot:
    """:func:`snapshot` summed over ``pid`` and its descendants: what the
    app costs with its worker (MCC-235). Never raises."""
    pid = os.getpid() if pid is None else pid
    snaps = [snapshot(p, proc_root, **kwargs)
             for p in [pid, *descendants(pid, proc_root)]]
    return MemorySnapshot(rss=_sum([s.rss for s in snaps]),
                          pss=_sum([s.pss for s in snaps]),
                          vram=_sum([s.vram for s in snaps]))


# --- CPU and GPU time (MCC-224) ---------------------------------------------

SYS_ROOT = "/sys"

# fdinfo engine counters that hold shader work, in nanoseconds per DRM
# client. amdgpu reports gfx and compute separately; Vulkan compute work
# can land on either queue, so both are summed.
_GPU_ENGINE_KEYS = ("drm-engine-gfx", "drm-engine-compute")


def cpu_seconds(pid: int | None = None, proc_root: str = PROC_ROOT,
                clock_ticks: int | None = None) -> float | None:
    """User plus system CPU time of every thread of ``pid`` so far, from
    ``/proc/<pid>/stat``, in seconds (clock-tick resolution, 10 ms on a
    usual kernel). None when unreadable."""
    pid = os.getpid() if pid is None else pid
    text = _read(f"{proc_root}/{pid}/stat")
    if not text:
        return None
    # The command name (field 2) is in parentheses and may contain spaces
    # or ')', so split after the last ')'. utime and stime are fields 14
    # and 15; the rest starts at field 3.
    rest = text.rpartition(")")[2].split()
    try:
        ticks = int(rest[11]) + int(rest[12])
    except (IndexError, ValueError):
        return None
    if clock_ticks is None:
        try:
            clock_ticks = os.sysconf("SC_CLK_TCK")
        except (OSError, ValueError):
            clock_ticks = 100
    return ticks / clock_ticks


def _parse_ns(text: str) -> int | None:
    parts = text.split()
    if len(parts) != 2 or parts[1] != "ns":
        return None
    try:
        return int(parts[0])
    except ValueError:
        return None


def uses_kfd(pid: int | None = None, sys_root: str = SYS_ROOT) -> bool:
    """True when the process has opened ``/dev/kfd``, the ROCm/HIP compute
    interface: the kernel lists it under ``/sys/class/kfd/kfd/proc``."""
    pid = os.getpid() if pid is None else pid
    return os.path.isdir(f"{sys_root}/class/kfd/kfd/proc/{pid}")


def gpu_engine_ns(pid: int | None = None, proc_root: str = PROC_ROOT,
                  sys_root: str = SYS_ROOT) -> int | None:
    """Shader engine time (gfx plus compute) the process's DRM clients have
    used so far, in nanoseconds; 0 for a process with no GPU work, such as
    a CPU-only engine (amdgpu leaves an engine out of fdinfo until it has
    been used).

    None when it can't be told: fdinfo isn't readable, a counter doesn't
    parse, or the process uses ROCm. HIP submits work through ``/dev/kfd``
    user queues, which the DRM scheduler never sees, so a ROCm process's
    fdinfo shows its memory but none of its GPU time.
    """
    pid = os.getpid() if pid is None else pid
    clients = _drm_clients(pid, proc_root)
    if clients is None or uses_kfd(pid, sys_root):
        return None
    total = 0
    for fields in clients.values():
        for key in _GPU_ENGINE_KEYS:
            if key in fields:
                value = _parse_ns(fields[key])
                if value is None:
                    return None
                total += value
    return total


def gpu_devices(pid: int | None = None, proc_root: str = PROC_ROOT) -> list[str]:
    """PCI addresses (``drm-pdev``) of the GPUs the process has open, in
    order of first appearance; empty when none or unreadable."""
    pid = os.getpid() if pid is None else pid
    clients = _drm_clients(pid, proc_root) or {}
    return list(dict.fromkeys(pdev for pdev, _client in clients if pdev))


def device_busy_percent(pdev: str, sys_root: str = SYS_ROOT) -> int | None:
    """The whole GPU's current load from amdgpu's ``gpu_busy_percent``
    (0-100), for every process together. None when the driver doesn't
    provide it."""
    text = _read(f"{sys_root}/bus/pci/devices/{pdev}/gpu_busy_percent")
    try:
        value = int(text.strip()) if text else None
    except ValueError:
        return None
    return value if value is not None and 0 <= value <= 100 else None


def tree_cpu_seconds(pid: int | None = None,
                     proc_root: str = PROC_ROOT) -> float | None:
    """:func:`cpu_seconds` of ``pid`` plus its live descendants."""
    pid = os.getpid() if pid is None else pid
    values = [cpu_seconds(p, proc_root)
              for p in [pid, *descendants(pid, proc_root)]]
    return None if values[0] is None else sum(v for v in values if v is not None)


def tree_gpu_engine_ns(pid: int | None = None, proc_root: str = PROC_ROOT,
                       sys_root: str = SYS_ROOT) -> int | None:
    """:func:`gpu_engine_ns` of ``pid`` plus its live descendants; None
    when any of them can't be read."""
    pid = os.getpid() if pid is None else pid
    total = 0
    for p in [pid, *descendants(pid, proc_root)]:
        value = gpu_engine_ns(p, proc_root, sys_root)
        if value is None:
            return None
        total += value
    return total


def tree_gpu_devices(pid: int | None = None,
                     proc_root: str = PROC_ROOT) -> list[str]:
    """:func:`gpu_devices` of ``pid`` and its live descendants."""
    pid = os.getpid() if pid is None else pid
    found: list[str] = []
    for p in [pid, *descendants(pid, proc_root)]:
        found += [d for d in gpu_devices(p, proc_root) if d not in found]
    return found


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


_WORKER_MODULE = "verbal_code.tcpp_worker"


def worker_parent(argv: list[str]) -> int | None:
    """The daemon pid a speech worker's command line names
    (``python -m verbal_code.tcpp_worker --parent PID …``, MCC-235), or
    None when ``argv`` isn't a worker."""
    if len(argv) < 3 or not os.path.basename(argv[0]).startswith("python") \
            or argv[1:3] != ["-m", _WORKER_MODULE]:
        return None
    try:
        return int(argv[argv.index("--parent", 3) + 1])
    except (ValueError, IndexError):
        return None


def find_worker_pids(app_pid: int, proc_root: str = PROC_ROOT,
                     uid: int | None = None) -> list[int]:
    """Pids of the speech workers the app ``app_pid`` started, lowest
    first (MCC-240). Never raises."""
    uid = os.getuid() if uid is None else uid
    return sorted(pid for pid, argv in _user_cmdlines(proc_root, uid)
                  if worker_parent(argv) == app_pid)


def describe_workers(pids: list[int], proc_root: str = PROC_ROOT,
                     measure: Callable[[int], MemorySnapshot] | None = None) -> str:
    """``worker pid 812 pss=131 MiB rss=… vram=…`` per worker, or
    ``worker none`` when none runs, for the "Memory …" line."""
    if not pids:
        return "worker none"
    measure = measure or (lambda pid: snapshot(pid, proc_root))
    return "; ".join(f"worker pid {pid} {measure(pid).describe()}"
                     for pid in pids)


def _user_cmdlines(proc_root: str, uid: int):
    """(pid, argv) of every process of ``uid``."""
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return
    for entry in entries:
        if not entry.isdigit():
            continue
        path = os.path.join(proc_root, entry)
        try:
            if os.stat(path).st_uid != uid:
                continue
            with open(os.path.join(path, "cmdline"), "rb") as f:
                raw = f.read()
        except OSError:
            continue
        yield int(entry), [a.decode("utf-8", "replace")
                           for a in raw.split(b"\0") if a]


def find_app_pids(
    proc_root: str = PROC_ROOT,
    uid: int | None = None,
    exclude: int | None = None,
) -> list[int]:
    """Pids of this user's running Verbal Code apps, lowest first.
    ``exclude`` defaults to the calling process."""
    uid = os.getuid() if uid is None else uid
    exclude = os.getpid() if exclude is None else exclude
    return sorted(pid for pid, argv in _user_cmdlines(proc_root, uid)
                  if pid != exclude and is_app_cmdline(argv))
