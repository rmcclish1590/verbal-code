"""``verbal-code --doctor``: is GPU transcription working, and if not, why
(MCC-194). Needs no audio hardware and no valid config, and never imports
ctranslate2 in-process: a broken GPU wheel can fail to import or crash, so
the device count comes from a child interpreter with a timeout.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import TextIO

from verbal_code import (
    __version__,
    gguf_models,
    gpu,
    memstats,
    rocm_sdk,
    vulkan,
    vulkan_workarounds,
)
from verbal_code.transcriber import current_selection

# Variables that change which GPU CTranslate2 sees or how it allocates
# (README → GPU acceleration).
GPU_ENV_VARS = (
    "VERBAL_CODE_GPU_BACKEND",
    "CT2_CUDA_ALLOCATOR",
    "HSA_OVERRIDE_GFX_VERSION",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
    "ROCBLAS_USE_HIPBLASLT",
)
# Allocator variables (MCC-211), printed with what applies when unset.
MEMORY_ENV_VARS = (
    ("MALLOC_ARENA_MAX", "unset: glibc default, 8 arenas per core"),
    ("MALLOC_MMAP_THRESHOLD_", "unset: Verbal Code pins 128 KiB at startup"),
)
_CT2_PROBE_TIMEOUT_SECONDS = 60  # first import of a ROCm build can be slow
_CT2_PROBE = (
    "from verbal_code import rocm_sdk; rocm_sdk.preload(); "
    "import ctranslate2; print(ctranslate2.__version__); "
    "print(ctranslate2.get_cuda_device_count())"
)
FIX_HINT = "verbal-code --doctor --fix"
_UNSET = object()  # run_doctor(marker=None) means "no marker", not "read it"


@dataclass
class Ct2Probe:
    """``ctranslate2`` as a fresh interpreter sees it."""

    imported: bool
    device_count: int = 0
    error: str = ""


def probe_ctranslate2(
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    python: str = sys.executable,
) -> Ct2Probe:
    try:
        result = run(
            [python, "-c", _CT2_PROBE],
            capture_output=True,
            text=True,
            timeout=_CT2_PROBE_TIMEOUT_SECONDS,
            cwd="/",  # never import a checkout's modules by accident
        )
    except subprocess.TimeoutExpired:
        return Ct2Probe(False, error="import ctranslate2 timed out")
    except OSError as exc:
        return Ct2Probe(False, error=str(exc))
    if result.returncode != 0:
        lines = [ln for ln in result.stderr.strip().splitlines() if ln.strip()]
        return Ct2Probe(False, error=lines[-1] if lines else
                        f"exit status {result.returncode}")
    lines = result.stdout.strip().splitlines()
    try:
        return Ct2Probe(True, int(lines[-1]))
    except (IndexError, ValueError):
        return Ct2Probe(True, error="unexpected output from ctranslate2")


def effective_whisper_device(
    device: str, compute_type: str, cuda_devices: int
) -> tuple[str, str]:
    """The (device, compute_type) Whisper runs with for a config's
    ``stt.whisper.device`` / ``compute_type`` and the visible GPU count.
    ``auto`` compute picks float16 on GPU, int8 on CPU; an explicit compute
    type is always respected."""
    on_gpu = device != "cpu" and cuda_devices >= 1
    resolved = "cuda" if on_gpu else "cpu"
    if compute_type in ("auto", "", None):
        compute_type = "float16" if on_gpu else "int8"
    return resolved, compute_type


@dataclass
class Verdict:
    gpu_ok: bool
    text: str
    exit_code: int


def verdict(
    report: gpu.GpuReport,
    marker: str | None,
    flavor: str,
    probe: Ct2Probe,
) -> Verdict:
    """The final line, and the exit code: 0 when the result matches the
    marker (GPU expected and working, or CPU expected), 1 otherwise."""
    expects_gpu = marker in ("rocm", "cuda")
    wheel_matches = (
        flavor == "rocm" if report.recommended_backend == "rocm"
        else flavor == "pypi"
    )
    if (report.recommended_backend != "cpu" and wheel_matches
            and probe.imported and probe.device_count >= 1):
        return Verdict(True, "GPU OK", 0)

    code = 1 if expects_gpu else 0
    if report.recommended_backend == "cpu":
        if report.vendor == "none" and not expects_gpu:
            return Verdict(False, "CPU (no GPU)", code)
        reason = report.runtime_detail
        fix = report.fix or "see README → GPU acceleration"
    elif flavor == "missing":
        reason = "ctranslate2 is not installed"
        fix = "./install.sh"
    elif not wheel_matches and marker == "rocm":
        reason = "GPU backend was replaced by a pip upgrade"
        fix = FIX_HINT
    elif not wheel_matches and report.recommended_backend == "rocm":
        reason = "the ROCm build of CTranslate2 is not installed"
        fix = f"./install.sh or {FIX_HINT}"
    elif not wheel_matches:
        reason = "the ROCm build of CTranslate2 is installed on a non-AMD setup"
        fix = FIX_HINT
    elif not probe.imported:
        from verbal_code.ct2_backend import missing_library_note

        reason = f"ctranslate2 does not import ({probe.error})"
        fix = missing_library_note(probe.error) or FIX_HINT
    else:
        reason = "ctranslate2 sees no GPU device"
        fix = "check the runtime with rocminfo / nvidia-smi"
    return Verdict(False, f"CPU (GPU problem: {reason}, fix: {fix})", code)


def vulkan_verdict(report: vulkan.VulkanReport, missing: list[str]) -> Verdict:
    """The final line when Parakeet on Vulkan is the engine (MCC-252): its
    GPU is the Vulkan device, and Whisper's ROCm or CUDA setup says nothing
    about it. The recorded device counts, as it does for the engine."""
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


def _gib(value: int | None) -> str:
    return "?" if value is None else f"{value / 1024 ** 3:.1f} GiB"


def _stamp_value(key: str) -> str | None:
    try:
        with open(gpu.STAMP_FILE) as f:
            for line in f:
                if line.startswith(f"{key}="):
                    return line.partition("=")[2].strip()
    except OSError:
        pass
    return None


def run_doctor(
    config: dict,
    out: TextIO | None = None,
    report: gpu.GpuReport | None = None,
    probe: Ct2Probe | None = None,
    flavor: tuple[str, str | None] | None = None,
    marker: str | None | object = _UNSET,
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
    report = report or gpu.detect()
    flavor_name, flavor_version = flavor or gpu.installed_ct2_flavor()
    marker = gpu.read_marker() if marker is _UNSET else marker
    probe = probe or probe_ctranslate2()

    def line(label: str, value: object) -> None:
        print(f"  {label:<26}{value}", file=out)

    print("Verbal Code doctor", file=out)
    line("Version", f"{__version__} (installed commit "
         f"{_stamp_value('commit') or 'unknown'})")
    line("Python", f"{platform.python_version()} ({gpu.python_tag()}, "
         f"{platform.machine()})")

    print("\nGPU", file=out)
    if not report.devices:
        line("Devices", "none found")
    for device in report.devices:
        details = [device.target or "target unknown"]
        if device.index is not None:
            details.append(f"index {device.index}")
        if device.support_note():
            details.append(device.support_note())
        line(device.vendor.upper(), f"{device.name}: {', '.join(details)}")
        line("  VRAM used/total",
             f"{_gib(device.vram_used)} / {_gib(device.vram_total)}")
    line("Runtime", ("OK: " if report.runtime_ok else "not usable: ")
         + report.runtime_detail)
    if report.libraries:
        print("  ROCm libraries the GPU build loads:", file=out)
        width = max(len(lib.name) for lib in report.libraries) + 2
        for lib in report.libraries:
            print(f"    {lib.name:<{width}}{lib.describe()}", file=out)
    if report.hint:
        line("Hint", report.hint)
    for note in report.notes:
        line("Note", note)
    if report.fix and report.library_problems():
        line("Fix", report.fix)
    line("Recommended backend", report.recommended_backend)

    _print_app_memory(line, out, find_app, measure, show_vram=bool(report.devices),
                      find_workers=find_workers)

    print("\nCTranslate2", file=out)
    line("Backend marker", marker or "none (installed before GPU support)")
    line("Installed build", flavor_name + (f" {flavor_version}"
                                           if flavor_version else ""))
    if report.recommended_backend == "rocm" or rocm_sdk.installed():
        line("AMD ROCm libraries", rocm_sdk.describe(env=env))
    if probe.imported:
        line("CUDA/HIP devices", probe.device_count)
    else:
        line("Import", f"failed: {probe.error}")

    print("\nEnvironment", file=out)
    for name in GPU_ENV_VARS:
        line(name, env.get(name, "(unset)"))
    for name, default in MEMORY_ENV_VARS:
        line(name, env.get(name, f"({default})"))

    vulkan_report = vulkan_report or vulkan.detect(run=vulkan_run)
    _print_vulkan(line, out, vulkan_report, vulkan_run, env, workarounds)
    _print_gguf_models(line, out)

    whisper_cfg = (config.get("stt") or {}).get("whisper") or {}
    device = whisper_cfg.get("device", "auto")
    compute = whisper_cfg.get("compute_type", "auto")
    eff_device, eff_compute = effective_whisper_device(
        device, compute, probe.device_count if probe.imported else 0
    )
    engine, model = current_selection(config)
    print("\nSpeech engine", file=out)
    line("Selected", f"{engine} ({model})")
    print("\nWhisper", file=out)
    line("Configured", f"device={device} compute_type={compute}"
         + ("" if engine == "whisper" else f" (not in use: the engine is "
            f"{engine})"))
    line("Effective", f"device={eff_device} compute_type={eff_compute}")

    if engine == "transcribe_cpp":
        result = vulkan_verdict(vulkan_report, vulkan.missing_packages(vulkan_run))
    else:
        result = verdict(report, marker, flavor_name, probe)
    print(f"\nVerdict: {result.text}", file=out)
    suggestion = gpu_suggestion(config, report, result)
    if suggestion:
        print(f"Suggestion: {suggestion}", file=out)
    return result.exit_code


def _print_vulkan(line: Callable[[str, object], None], out: TextIO,
                  report: vulkan.VulkanReport,
                  run: vulkan.Runner | None,
                  env: dict[str, str] | None = None,
                  workarounds: list | None = None) -> None:
    """The Vulkan devices and the one transcribe_cpp opens (MCC-232).
    Informational: never changes the exit code."""
    print("\nVulkan (transcribe_cpp)", file=out)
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


def gpu_suggestion(config: dict, report: gpu.GpuReport, result: Verdict) -> str | None:
    """With a working GPU and a CPU-only engine selected, the switch to
    suggest (MCC-210). Existing installs are never changed silently, so this
    only says how; it never alters the exit code."""
    engine, _ = current_selection(config)
    if not result.gpu_ok or engine in gpu.GPU_CAPABLE_ENGINES:
        return None
    model = gpu.gpu_whisper_model(report) or gpu.GPU_WHISPER_MODEL
    return (f"the {engine} engine runs on the CPU only, but your GPU can run "
            f"Whisper. To switch: verbal-code --set-model whisper {model} "
            "--whisper-gpu (or pick a model marked (GPU) in the tray's "
            "Model menu)")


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


def _fix_rocm_sdk(report: gpu.GpuReport, out: TextIO,
                  ask: Callable[[str], str]) -> None:
    """AMD's own ROCm libraries (MCC-223): install them when this GPU needs
    them, after asking; remove them when nothing does."""
    family = rocm_sdk.wanted(report)
    current = rocm_sdk.installed()
    if family is None:
        if current is not None:
            rocm_sdk.remove()
            print("Removed AMD's ROCm libraries: this setup doesn't need them.",
                  file=out)
        return
    if current is not None and current.family == family:
        print(f"AMD's ROCm {rocm_sdk.VERSION} libraries are already installed.",
              file=out)
        return
    if not _ask(f"Download AMD's ROCm {rocm_sdk.VERSION} libraries for "
                f"{family.name} (~{family.download_size // 1_000_000} MB, "
                f"~{rocm_sdk.UNPACKED_BYTES // 1_000_000_000} GB on disk) to make "
                "Whisper on the GPU about 2x faster?", ask):
        return
    code, message = rocm_sdk.ensure(report)
    print(message, file=out)


def _ask(question: str, ask: Callable[[str], str]) -> bool:
    try:
        return ask(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def run_fix(
    config: dict,
    out: TextIO | None = None,
    ask: Callable[[str], str] = input,
    report: gpu.GpuReport | None = None,
) -> int:
    """``--doctor --fix``: put the CTranslate2 build that matches the
    detected GPU into the venv and record it, then rerun the doctor.

    Uses the same pinned, hash-verified install as install.sh
    (verbal_code.ct2_backend). Runs in the venv, never needs root, and asks
    before downloading or replacing anything.
    """
    from verbal_code import ct2_backend

    out = out or sys.stdout
    # A fresh detection re-checks every ROCm library, so packages installed
    # since the last run are picked up and missing ones stop the reinstall
    # before anything is downloaded (MCC-201).
    report = report or gpu.detect()
    flavor, version = gpu.installed_ct2_flavor()
    print(f"Detected: {report.summary()}", file=out)
    if report.library_problems():
        print("Not installing the ROCm build of CTranslate2: its libraries "
              f"aren't ready. Run: {report.fix}, then rerun {FIX_HINT}.", file=out)

    backend = "cpu"
    wheel = None
    if report.recommended_backend == "rocm":
        if (flavor, version) == ("rocm", ct2_backend.ROCM_VERSION):
            print("The pinned ROCm build of CTranslate2 is already installed.",
                  file=out)
            backend = "rocm"
        elif _ask(
            f"Install the ROCm build of CTranslate2 {ct2_backend.ROCM_VERSION} "
            f"(a ~{ct2_backend.ROCM_ZIP_SIZE // 1_000_000} MB download unless "
            "cached)?", ask,
        ):
            env = None
            if report.needs_ld_library_path:
                env = dict(os.environ)
                env["LD_LIBRARY_PATH"] = gpu.ROCM_LIB_DIR
            try:
                wheel = ct2_backend.install_rocm(env=env)
                backend = "rocm"
                print(f"Installed {wheel}.", file=out)
            except ct2_backend.BackendError as exc:
                print(f"ROCm backend not installed: {exc}", file=out)
        else:
            print("Nothing changed.", file=out)
            return run_doctor(config, out=out, report=report)
    elif flavor == "rocm":
        if not _ask("No usable AMD GPU now; reinstall PyPI's CTranslate2?", ask):
            print("Nothing changed.", file=out)
            return run_doctor(config, out=out, report=report)
        try:
            ct2_backend.install_pypi(version=ct2_backend.ROCM_VERSION)
        except ct2_backend.BackendError as exc:
            print(str(exc), file=out)
            return 1
    if report.recommended_backend == "cuda":
        ok, why = ct2_backend.gpu_visible()
        backend = "cuda" if ok else "cpu"
        if not ok:
            print(f"CUDA backend not usable: {why}", file=out)
    if (report.recommended_backend == "cpu" and report.hint
            and not report.library_problems()):
        print(report.hint, file=out)

    if backend == "rocm" or rocm_sdk.installed():
        _fix_rocm_sdk(report if backend == "rocm" else gpu.GpuReport(), out, ask)
    if gpu.write_marker(backend, wheel,
                        report.needs_ld_library_path and backend == "rocm"):
        print(f"Recorded backend: {backend}", file=out)
    print("", file=out)
    return run_doctor(config, out=out, report=report)
