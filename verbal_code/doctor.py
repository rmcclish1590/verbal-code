"""``verbal-code --doctor``: is GPU transcription working, and if not, why
(MCC-194). Needs no audio hardware and no valid config, and imports no GPU
library: the Vulkan devices come from a child interpreter with a timeout.
"""

from __future__ import annotations

import os
import platform
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import TextIO

from verbal_code import (
    __version__,
    gguf_models,
    memstats,
    vulkan,
    vulkan_workarounds,
)
from verbal_code.transcriber import (
    DEFAULT_ENGINE,
    current_selection,
    selected_engine,
    tcpp_device,
)

# Allocator variables (MCC-211), printed with what applies when unset.
MEMORY_ENV_VARS = (
    ("MALLOC_ARENA_MAX", "unset: glibc default, 8 arenas per core"),
    ("MALLOC_MMAP_THRESHOLD_", "unset: Verbal Code pins 128 KiB at startup"),
)


@dataclass
class Verdict:
    gpu_ok: bool
    text: str
    exit_code: int


def verdict(config: dict, report: vulkan.VulkanReport,
            missing: list[str]) -> Verdict:
    """The final line. The recorded device counts, as it does for the
    engine; running on the CPU is a problem only when a GPU was wanted."""
    engine = selected_engine(config)
    if engine != DEFAULT_ENGINE:
        return Verdict(False, f"not running (unknown stt.engine {engine!r}, "
                       f"fix: set it to {DEFAULT_ENGINE})", 1)
    section = (config.get("stt") or {}).get("transcribe_cpp") or {}
    if section.get("device") == "cpu":
        return Verdict(False, "CPU (stt.transcribe_cpp.device is cpu)", 0)
    if tcpp_device(config) == "cpu":
        if report.chosen is None:
            return Verdict(False, "CPU (no Vulkan GPU on this machine)", 0)
        return Verdict(False, "CPU (GPU problem: found since the install, "
                       "fix: ./update.sh records it)", 1)
    recorded = vulkan.stamp_device()
    if missing:
        reason, fix = f"{' '.join(missing)} not installed", vulkan.install_hint(missing)
    elif report.error:
        reason, fix = report.error, "./update.sh"
    elif recorded and vulkan.choose(report.devices, recorded) is None:
        reason = f"Vulkan device {recorded} not found"
        fix = "./update.sh records the GPU again"
    elif report.chosen is None:
        reason, fix = "no Vulkan GPU found", "see README → GPU acceleration"
    else:
        return Verdict(True, "GPU OK", 0)
    return Verdict(False, f"CPU (GPU problem: {reason}, fix: {fix})", 1)


def _stamp_value(key: str) -> str | None:
    try:
        with open(vulkan.STAMP_FILE) as f:
            for line in f:
                if line.startswith(f"{key}="):
                    return line.partition("=")[2].strip()
    except OSError:
        pass
    return None


def run_doctor(
    config: dict,
    out: TextIO | None = None,
    env: dict[str, str] | None = None,
    find_app: Callable[[], list[int]] = memstats.find_app_pids,
    measure: Callable[[int], memstats.MemorySnapshot] = memstats.snapshot,
    find_workers: Callable[[int], list[int]] = memstats.find_worker_pids,
    vulkan_report: vulkan.VulkanReport | None = None,
    vulkan_run: vulkan.Runner | None = None,
    workarounds: list | None = None,
) -> int:
    """Print the report and return the exit code (R9.5)."""
    out = out or sys.stdout
    env = dict(os.environ) if env is None else env

    def line(label: str, value: object) -> None:
        print(f"  {label:<26}{value}", file=out)

    print("Verbal Code doctor", file=out)
    line("Version", f"{__version__} (installed commit "
         f"{_stamp_value('commit') or 'unknown'})")
    line("Python", f"{platform.python_version()} ({platform.machine()})")

    vulkan_report = vulkan_report or vulkan.detect(run=vulkan_run)
    _print_vulkan(line, out, vulkan_report, vulkan_run, env, workarounds)
    _print_gguf_models(line, out)
    _print_app_memory(line, out, find_app, measure,
                      show_vram=bool(vulkan_report.devices),
                      find_workers=find_workers)

    print("\nEnvironment", file=out)
    for name, default in MEMORY_ENV_VARS:
        line(name, env.get(name, f"({default})"))

    engine, model = current_selection(config)
    print("\nSpeech engine", file=out)
    line("Selected", f"{engine} ({model})")
    missing = vulkan.missing_packages(vulkan_run)
    result = verdict(config, vulkan_report, missing)
    print(f"\nVerdict: {result.text}", file=out)
    return result.exit_code


def _print_vulkan(line: Callable[[str, object], None], out: TextIO,
                  report: vulkan.VulkanReport,
                  run: vulkan.Runner | None,
                  env: dict[str, str] | None = None,
                  workarounds: list | None = None) -> None:
    """The Vulkan devices and the one transcribe_cpp opens (MCC-232).
    Informational: never changes the exit code."""
    print("\nGPU (Vulkan, transcribe_cpp)", file=out)
    if report.error:
        line("Devices", report.error)
    elif not report.devices:
        line("Devices", "none listed")
    for device in report.devices:
        note = " (never used: not a GPU)" if vulkan.is_software(device) else ""
        line(f"{device.kind} {device.device_type}", vulkan.describe(device) + note)
    recorded = vulkan.stamp_device()
    if recorded:
        in_use = vulkan.choose(report.devices, recorded)
        line("Device in use", vulkan.describe(in_use) if in_use else
             f"Vulkan device {recorded} not found (recorded at install)")
    else:
        chosen = report.chosen
        line("Device in use", (vulkan.describe(chosen) + " (chosen at load; "
                               "none recorded at install)") if chosen
             else "none: no Vulkan GPU")
    line("Mesa Vulkan drivers", vulkan.mesa_version(run) or "not installed")
    if any("RADV GFX12" in (d.description or "") for d in report.devices):
        line("Note", "Mesa prints \"radv is not a conformant Vulkan "
             "implementation\" for GFX12 cards; it is informational and "
             "harmless here")
    no_mmap = (env if env is not None else os.environ).get("TRANSCRIBE_NO_MMAP", "")
    if no_mmap not in ("", "0"):
        line("Warning", f"TRANSCRIBE_NO_MMAP={no_mmap} is set: the model is "
             "copied into RAM (~730 MB more) instead of memory-mapped; unset it")
    settings = vulkan_workarounds.plan(env, workarounds)
    if not settings:
        line("ggml settings", "none (no workaround needed for this GPU and "
             "Mesa)")
    for name, (value, source) in sorted(settings.items()):
        line(name, f"{value} (from {source})")
    missing = vulkan.missing_packages(run)
    if missing:
        line("Fix", vulkan.install_hint(missing))


def _print_gguf_models(line: Callable[[str, object], None], out: TextIO) -> None:
    """Each allow-listed transcribe.cpp model file: not downloaded,
    verified, or failing its size/SHA-256 check (MCC-230). Reports only;
    the engine removes a failing file on its next load."""
    print("\ntranscribe.cpp models", file=out)
    for name in gguf_models.GGUF_MODELS:
        if not os.path.exists(gguf_models.model_path(name)):
            line(name, "not downloaded")
            continue
        problem = gguf_models.check_file(name)
        line(name, "verified (size and SHA-256)" if problem is None
             else f"FAILED its check: {problem}; it is removed and downloaded "
                  "again on the next load")


def _print_app_memory(
    line: Callable[[str, object], None],
    out: TextIO,
    find_app: Callable[[], list[int]],
    measure: Callable[[int], memstats.MemorySnapshot],
    show_vram: bool,
    find_workers: Callable[[int], list[int]] = memstats.find_worker_pids,
) -> None:
    """The running app's host RAM and VRAM (MCC-205), the daemon and its
    speech worker apart (MCC-240). Informational: a failure here prints
    "unknown" and never changes the exit code."""
    print("\nRunning app", file=out)
    try:
        pids = find_app()
    except Exception:  # noqa: BLE001 — memory reporting must never fail --doctor
        line("Process", "unknown (could not list processes)")
        return
    if not pids:
        line("Process", "not running")
        return
    def show(label: str, pid: int) -> None:
        try:
            snap = measure(pid)
        except Exception:  # noqa: BLE001
            snap = memstats.MemorySnapshot()
        line(label, f"pid {pid}")
        line("  Host RSS", memstats.format_bytes(snap.rss))
        line("  Host PSS", memstats.format_bytes(snap.pss))
        if show_vram:
            line("  Process VRAM", memstats.format_bytes(snap.vram))

    for pid in pids:
        show("Process", pid)
        try:
            workers = find_workers(pid)
        except Exception:  # noqa: BLE001
            line("Speech worker", "unknown (could not list processes)")
            continue
        if not workers:
            line("Speech worker", "not running (none, or the model is released)")
        for worker in workers:
            show("Speech worker", worker)
