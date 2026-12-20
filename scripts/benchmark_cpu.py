#!/usr/bin/env python3
"""On-device STT benchmark: latency, real-time factor, memory, and accuracy.

Runs every installed engine/model from the tray's model catalog over one or
more WAV clips and prints a comparison table.  Each engine/model runs in its
own subprocess, so peak RSS is per model and an engine that is missing, fails
to load, or crashes is reported and skipped instead of aborting the run.

Memory (MCC-207): peak RSS, peak host PSS and peak process VRAM are sampled
through the whole run. Idle PSS/VRAM are read twice: once the model has
loaded and warmed up, and again after the timed runs ("after use"), which is
what a running app sits at between dictations: the first real GPU decode
makes the ROCm/CUDA stack allocate ~650 MB of host memory it keeps.
``--device cuda`` (or ``cpu,cuda``) also runs Whisper on the GPU; the other
engines are CPU-only and run only when ``cpu`` is among the devices. A GPU
row whose model fell back to the CPU is reported as skipped, never as a GPU
result.

CPU and GPU time (MCC-224): every timed run also records the CPU seconds the
child used (``/proc/self/stat``, all threads) and the GPU busy time. GPU time
comes from the process's own DRM fdinfo engine counters (Vulkan; 0 for a
CPU-only engine). ROCm work bypasses those counters, so for a ROCm process it
is amdgpu's device-wide ``gpu_busy_percent`` integrated over the run above
its idle level, marked ``*`` in the table. ``--app-idle-cpu`` measures a
running app's idle CPU use instead of benchmarking.

Idle gap (MCC-225): in real use the GPU idles while you speak, then gets one
short job, so every timed run waits ``--idle-gap`` seconds (default 5) first,
outside every measured window. ``--idle-gap 0`` runs back to back, as before.
``--soak`` dictations keep their own cadence unless ``--idle-gap`` is given.

Batch engines (parakeet, whisper, moonshine) are timed on ``transcribe_batch``
— the work done after hotkey release.  Live engines (sherpa, vosk) are fed
the clip in capture-sized chunks like a real dictation; ``latency`` is then
the ``stream_finalize`` flush at release and ``RTF`` covers all streaming
compute.

Examples::

    # Record a 5s and a 15s clip from the mic, then benchmark everything:
    python scripts/benchmark_cpu.py --record

    # Existing clips; a reference transcript gives a WER column:
    python scripts/benchmark_cpu.py --wav five.wav --wav fifteen.wav \\
        --reference "first clip text" --reference "second clip text"

    # Just two engines:
    python scripts/benchmark_cpu.py --wav five.wav --engines parakeet,whisper

    # Memory soak (MCC-209): 50 dictations on one model, PSS/VRAM before
    # and after:
    python scripts/benchmark_cpu.py --wav five.wav --engines whisper \
        --models large-v3-turbo --device cuda --soak 50

    # Idle CPU use of the running app over 60 s, as % of one core:
    python scripts/benchmark_cpu.py --app-idle-cpu

    # Whisper on the GPU and the CPU, raw numbers saved as JSON:
    python scripts/benchmark_cpu.py --wav five.wav --engines whisper \
        --device cpu,cuda --json results.json

A ``<clip>.txt`` file next to a WAV is used as its reference automatically.
Models download on first use, so the first run of a model is slow.
"""

import argparse
import dataclasses
import json
import logging
import multiprocessing as mp
import os
import re
import resource
import statistics
import sys
import threading
import time
import traceback
import wave
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1024  # AudioCapture's default chunk size
RECORD_SECONDS = (5, 15)
DEVICES = ("cpu", "cuda")
GPU_ENGINES = frozenset({"whisper"})  # engines that can run on "cuda"
SAMPLE_INTERVAL_S = 0.05  # memory sampler period
SETTLE_S = 0.5  # pause before the idle-memory reading
DEVICE_SAMPLE_S = 0.005  # gpu_busy_percent sampler period (ROCm rows)
DEVICE_BASELINE_READS = 5  # idle gpu_busy_percent reads before each run
APP_IDLE_SECONDS = 60
IDLE_GAP_S = 5.0  # default --idle-gap: the pause before every timed run
MiB = 1024 * 1024


@dataclass
class Clip:
    name: str
    audio: np.ndarray
    reference: str | None = None

    @property
    def seconds(self) -> float:
        return len(self.audio) / SAMPLE_RATE


@dataclass
class ClipResult:
    clip: str
    latency_ms: float
    rtf: float
    text: str
    wer: float | None
    # MCC-224, medians over the timed runs like latency. cpu_s is every
    # thread of the child; gpu_ms is None when it couldn't be read.
    cpu_s: float | None = None
    gpu_ms: float | None = None


@dataclass
class ModelResult:
    engine: str
    model: str
    device: str = "cpu"
    compute_type: str | None = None  # Whisper only: what actually ran
    live: bool = False
    load_s: float | None = None
    peak_rss_mb: float | None = None
    peak_pss_mb: float | None = None
    idle_pss_mb: float | None = None  # after load and warm-up, before timing
    idle_vram_mb: float | None = None
    used_pss_mb: float | None = None  # idle again after the timed runs
    used_vram_mb: float | None = None
    # --soak: idle memory after the timed runs (before) and after N more
    # dictations cycling through the clips (after).
    soak_runs: int = 0
    soak_before_pss_mb: float | None = None
    soak_after_pss_mb: float | None = None
    soak_before_vram_mb: float | None = None
    soak_after_vram_mb: float | None = None
    peak_vram_mb: float | None = None
    # Where gpu_ms comes from: "process" (own fdinfo counters), "device"
    # (ROCm: the whole GPU's gpu_busy_percent) or None (unreadable).
    gpu_busy_source: str | None = None
    clips: list[ClipResult] = field(default_factory=list)
    error: str | None = None


# --- Audio ----------------------------------------------------------------


def load_wav(path: str) -> np.ndarray:
    """Read a PCM WAV as mono float32 at 16 kHz.

    Multi-channel audio is averaged to mono; other rates are linearly
    resampled, which is plenty for benchmarking (not for production audio).
    """
    with wave.open(path, "rb") as wf:
        width = wf.getsampwidth()
        channels = wf.getnchannels()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if width == 2:
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2**31
    elif width == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128) / 128
    else:
        raise ValueError(f"{path}: unsupported {8 * width}-bit WAV")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE and len(audio):
        n = int(round(len(audio) * SAMPLE_RATE / rate))
        audio = np.interp(
            np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio
        )
    return audio.astype(np.float32)


def record_clips(seconds_list=RECORD_SECONDS) -> list[Clip]:
    """Record one clip per duration from the default microphone."""
    from verbal_code.audio import AudioCapture

    clips = []
    for seconds in seconds_list:
        input(f"Press Enter, then speak for {seconds}s... ")
        capture = AudioCapture(sample_rate=SAMPLE_RATE)
        capture.start()
        time.sleep(seconds)
        clips.append(Clip(f"rec-{seconds}s", capture.stop()))
    return clips


# --- Accuracy -------------------------------------------------------------


def _words(text: str) -> list[str]:
    """Lowercase words with punctuation dropped, so engines that punctuate
    and capitalise aren't penalised against plain references."""
    return re.sub(r"[^\w\s']", " ", text.lower()).split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """(substitutions + deletions + insertions) / reference word count."""
    ref, hyp = _words(reference), _words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        current = [i] + [0] * len(hyp)
        for j, hyp_word in enumerate(hyp, 1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_word != hyp_word),
            )
        previous = current
    return previous[-1] / len(ref)


# --- Benchmark (runs inside a child process) -------------------------------


def _peak_rss_mb() -> float:
    # ru_maxrss is in KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _mb(value: int | None) -> float | None:
    return None if value is None else value / MiB


class MemorySampler:
    """Polls this process's host PSS and VRAM on a thread and keeps the
    peaks. ``snapshot`` is injectable so tests need no /proc or GPU."""

    def __init__(self, snapshot=None, interval: float | None = None):
        if snapshot is None:
            from verbal_code.memstats import snapshot
        self._snapshot = snapshot
        self._interval = SAMPLE_INTERVAL_S if interval is None else interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_pss: int | None = None
        self.peak_vram: int | None = None

    def sample(self):
        snap = self._snapshot()
        if snap.pss is not None:
            self.peak_pss = max(self.peak_pss or 0, snap.pss)
        if snap.vram is not None:
            self.peak_vram = max(self.peak_vram or 0, snap.vram)
        return snap

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.sample()


class UsageMeter:
    """CPU seconds and GPU busy time of this process over one timed run
    (MCC-224). Every probe is injectable, so tests need no /proc or GPU.

    :meth:`select_source` runs once the model has loaded and picks where
    GPU time comes from:

    * ``"process"``: the process's own fdinfo engine counters. Vulkan
      work shows there, and a CPU-only engine reads 0.
    * ``"device"``: a ROCm process, whose work the counters never see.
      amdgpu's ``gpu_busy_percent`` for its GPU is sampled through the run
      and integrated above the idle level read just before it. It covers
      every process on that GPU, so keep the GPU otherwise idle.
    * ``None``: neither can be read; the run still completes.
    """

    def __init__(self, cpu=None, engine_ns=None, devices=None, busy=None,
                 interval: float | None = None):
        from verbal_code import memstats

        self._cpu = cpu or memstats.cpu_seconds
        self._engine_ns = engine_ns or memstats.gpu_engine_ns
        self._devices = devices or memstats.gpu_devices
        self._busy = busy or memstats.device_busy_percent
        self._interval = DEVICE_SAMPLE_S if interval is None else interval
        self.source: str | None = None
        self._pdev: str | None = None

    def select_source(self) -> str | None:
        if self._engine_ns() is not None:
            self.source = "process"
        else:
            readable = [d for d in self._devices() if self._busy(d) is not None]
            self._pdev = readable[0] if readable else None
            self.source = "device" if self._pdev else None
        return self.source

    def _device_baseline(self) -> float:
        reads = []
        for _ in range(DEVICE_BASELINE_READS):
            value = self._busy(self._pdev)
            if value is not None:
                reads.append(value)
            time.sleep(self._interval)
        return statistics.median(reads) if reads else 0.0

    def measure(self, fn):
        """``(fn(), cpu seconds, GPU busy ms)`` for one call; a value that
        can't be read is None. Only ``fn`` itself is inside the window."""
        sampler = None
        if self.source == "device":
            sampler = _BusyIntegrator(self._busy, self._pdev, self._interval,
                                      self._device_baseline())
        ns0 = self._engine_ns() if self.source == "process" else None
        cpu0 = self._cpu()
        if sampler:
            sampler.start()
        value = fn()
        if sampler:
            sampler.stop()
        cpu1 = self._cpu()
        ns1 = self._engine_ns() if self.source == "process" else None
        cpu_s = None if cpu0 is None or cpu1 is None else cpu1 - cpu0
        if self.source == "process":
            gpu_ms = None if ns0 is None or ns1 is None else (ns1 - ns0) / 1e6
        else:
            gpu_ms = sampler.busy_ms if sampler else None
        return value, cpu_s, gpu_ms


class _BusyIntegrator:
    """Integrates a 0-100 busy reading above ``baseline`` over time, on a
    thread, into milliseconds of fully busy GPU."""

    def __init__(self, busy, pdev, interval, baseline):
        self._busy, self._pdev, self._interval = busy, pdev, interval
        self._baseline = baseline
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last = 0.0
        self.busy_ms: float | None = 0.0

    def _sample(self) -> None:
        value = self._busy(self._pdev)
        now = time.perf_counter()
        if value is None:
            self.busy_ms = None
        elif self.busy_ms is not None:
            above = max(value - self._baseline, 0) / 100
            self.busy_ms += above * (now - self._last) * 1000
        self._last = now

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._sample()

    def start(self) -> None:
        self._last = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()


def _median(values: list) -> float | None:
    known = [v for v in values if v is not None]
    return statistics.median(known) if known and len(known) == len(values) else None


def _idle(gap: float) -> None:
    """The pause before a timed run (MCC-225): GPU clocks drop back as they
    do while the user speaks. Called outside every measured window."""
    if gap > 0:
        time.sleep(gap)


def _call(meter: UsageMeter | None, fn):
    return meter.measure(fn) if meter else (fn(), None, None)


def _time_batch(transcriber, clip: Clip, runs: int, meter: UsageMeter | None = None,
                gap: float = 0.0):
    """``(latency ms, RTF, text, CPU s, GPU ms)``, medians over ``runs``.
    Each timed run starts after ``gap`` idle seconds, outside its window."""
    transcriber.transcribe_batch(clip.audio)  # untimed warm-up pass
    times, cpus, gpus, text = [], [], [], ""
    def transcribe():
        # Timed in here, so the meter's own reads stay outside the latency.
        t0 = time.perf_counter()
        out = transcriber.transcribe_batch(clip.audio)
        times.append(time.perf_counter() - t0)
        return out

    for _ in range(runs):
        _idle(gap)
        text, cpu_s, gpu_ms = _call(meter, transcribe)
        cpus.append(cpu_s)
        gpus.append(gpu_ms)
    latency = statistics.median(times)
    return latency * 1000, latency / clip.seconds, text, _median(cpus), _median(gpus)


def _stream_once(transcriber, clip: Clip) -> str:
    """One live dictation: feed the clip in capture-sized chunks, flush."""
    transcriber.reset()
    parts: list[str] = []
    for start in range(0, len(clip.audio), CHUNK_SAMPLES):
        chunk = clip.audio[start : start + CHUNK_SAMPLES]
        parts.extend(transcriber.transcribe_stream(chunk))
    parts.append(transcriber.stream_finalize())
    return " ".join(p for p in parts if p)


def _time_live(transcriber, clip: Clip, runs: int, meter: UsageMeter | None = None,
               gap: float = 0.0):
    """Like :func:`_time_batch`; CPU and GPU time cover the whole streamed
    dictation, not just the final flush."""
    def dictate():
        """(parts, [start, last chunk fed, flushed]) for one dictation."""
        transcriber.reset()
        parts: list[str] = []
        marks = [time.perf_counter()]
        for start in range(0, len(clip.audio), CHUNK_SAMPLES):
            parts.extend(transcriber.transcribe_stream(
                clip.audio[start : start + CHUNK_SAMPLES]))
        marks.append(time.perf_counter())
        parts.append(transcriber.stream_finalize())
        marks.append(time.perf_counter())
        return parts, marks

    finalize_times, compute_times, cpus, gpus, text = [], [], [], [], ""
    for i in range(runs + 1):  # first pass is an untimed warm-up
        if i:
            _idle(gap)
        (parts, (t0, t1, t2)), cpu_s, gpu_ms = _call(meter, dictate)
        compute_times.append(t2 - t0)
        finalize_times.append(t2 - t1)
        cpus.append(cpu_s)
        gpus.append(gpu_ms)
        text = " ".join(p for p in parts if p)
    finalize = statistics.median(finalize_times[1:])
    rtf = statistics.median(compute_times[1:]) / clip.seconds
    return finalize * 1000, rtf, text, _median(cpus[1:]), _median(gpus[1:])


def apply_overrides(config: dict, overrides: list[str]) -> dict:
    """``--set stt.onnx.cpu_mem_arena=false``: dotted key = YAML value, the
    way an A/B tuning run sets one config option (MCC-211)."""
    import yaml

    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--set wants KEY=VALUE, got {item!r}")
        *parents, leaf = key.split(".")
        section = config
        for part in parents:
            section = section.setdefault(part, {})
        section[leaf] = yaml.safe_load(raw)
    return config


def benchmark_config(
    engine: str, model: str, device: str, cpu_threads: int | None,
    overrides: list[str] | None = None,
) -> dict:
    """The app config one benchmark row runs with."""
    from verbal_code.transcriber import apply_selection

    config: dict = {"audio": {"sample_rate": SAMPLE_RATE}, "stt": {}}
    if cpu_threads:
        config["stt"]["cpu_threads"] = cpu_threads
    apply_selection(config, engine, model)
    if engine == "whisper":
        # compute_type auto: float16 on the GPU, int8 on the CPU.
        config["stt"]["whisper"].update(device=device, compute_type="auto")
    return apply_overrides(config, overrides or [])


def _settle_snapshot(sampler: MemorySampler):
    """Idle memory after load: collect garbage, let allocator threads
    settle, then read once."""
    import gc

    gc.collect()
    time.sleep(SETTLE_S)
    return sampler.sample()


def soak_growth(before: float | None, after: float | None) -> float | None:
    """Relative growth, e.g. 0.031 for +3.1%; None when unknown."""
    if not before or after is None:
        return None
    return (after - before) / before


def _soak(transcriber, clips: list[Clip], n: int, sampler, result,
          gap: float = 0.0) -> None:
    """MCC-209: n more dictations, cycling through the clips, with idle
    memory read before (after the timed runs, so the first-decode runtime
    allocation is already counted) and after."""
    before = _settle_snapshot(sampler)
    for i in range(n):
        clip = clips[i % len(clips)]
        _idle(gap)
        if transcriber.supports_live_streaming:
            _stream_once(transcriber, clip)
        else:
            transcriber.transcribe_batch(clip.audio)
    after = _settle_snapshot(sampler)
    result.soak_runs = n
    result.soak_before_pss_mb = _mb(before.pss)
    result.soak_after_pss_mb = _mb(after.pss)
    result.soak_before_vram_mb = _mb(before.vram)
    result.soak_after_vram_mb = _mb(after.vram)


def benchmark_model(
    engine: str,
    model: str,
    clips: list[Clip],
    runs: int,
    cpu_threads: int | None,
    device: str = "cpu",
    snapshot=None,
    soak: int = 0,
    overrides: list[str] | None = None,
    meter: UsageMeter | None = None,
    idle_gap: float = 0.0,
    soak_gap: float = 0.0,
) -> ModelResult:
    from verbal_code.transcriber import create_transcriber

    result = ModelResult(engine, model, device=device)
    sampler = MemorySampler(snapshot)
    try:
        with sampler:
            transcriber = create_transcriber(
                benchmark_config(engine, model, device, cpu_threads, overrides))
            result.live = transcriber.supports_live_streaming

            t0 = time.perf_counter()
            transcriber.load_model()
            result.load_s = time.perf_counter() - t0
            ran_on = getattr(transcriber, "device", "cpu")
            result.compute_type = getattr(transcriber, "compute_type", None)
            if device == "cuda" and ran_on != "cuda":
                reason = getattr(transcriber, "fallback_reason", None) or "unknown"
                raise RuntimeError(f"fell back to the CPU ({reason})")
            idle = _settle_snapshot(sampler)
            result.idle_pss_mb, result.idle_vram_mb = _mb(idle.pss), _mb(idle.vram)
            meter = meter or UsageMeter()
            result.gpu_busy_source = meter.select_source()

            timer = _time_live if result.live else _time_batch
            for clip in clips:
                latency_ms, rtf, text, cpu_s, gpu_ms = timer(transcriber, clip, runs,
                                                             meter, idle_gap)
                wer = word_error_rate(clip.reference, text) if clip.reference else None
                result.clips.append(ClipResult(clip.name, latency_ms, rtf, text, wer,
                                               cpu_s, gpu_ms))
            used = _settle_snapshot(sampler)
            result.used_pss_mb, result.used_vram_mb = _mb(used.pss), _mb(used.vram)
            if soak:
                _soak(transcriber, clips, soak, sampler, result, soak_gap)
    except Exception as exc:  # noqa: BLE001 — report and move on
        result.error = f"{type(exc).__name__}: {exc}".splitlines()[0][:120]
        logging.debug("%s", traceback.format_exc())
    result.peak_rss_mb = _peak_rss_mb()
    result.peak_pss_mb = _mb(sampler.peak_pss)
    result.peak_vram_mb = _mb(sampler.peak_vram)
    return result


def _child(queue, *args) -> None:
    logging.getLogger("verbal_code").setLevel(logging.WARNING)
    # Measure what the app runs with: its allocator setting (MCC-211) and
    # its GPU environment for this row's config.
    from verbal_code.app import apply_ct2_environment
    from verbal_code.memstats import pin_mmap_threshold

    pin_mmap_threshold()
    (engine, model, _clips, _runs, cpu_threads, device, _snap, _soak, overrides,
     idle_gap, soak_gap) = args
    apply_ct2_environment(benchmark_config(engine, model, device, cpu_threads,
                                           overrides))
    queue.put(benchmark_model(*args[:9], idle_gap=idle_gap, soak_gap=soak_gap))


def run_isolated(
    engine: str,
    model: str,
    clips: list[Clip],
    runs: int,
    cpu_threads: int | None,
    device: str = "cpu",
    soak: int = 0,
    overrides: list[str] | None = None,
    idle_gap: float = 0.0,
    soak_gap: float = 0.0,
) -> ModelResult:
    """Benchmark one model in a fresh process (true per-model peak memory;
    a crash in native code can't take the whole run down)."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(
        target=_child,
        args=(queue, engine, model, clips, runs, cpu_threads, device, None, soak,
              overrides, idle_gap, soak_gap),
    )
    proc.start()
    try:
        result = queue.get()
    except Exception as exc:  # noqa: BLE001
        result = ModelResult(engine, model, device=device, error=f"no result: {exc}")
    proc.join()
    if proc.exitcode not in (0, None) and result.error is None and not result.clips:
        result.error = f"process exited with code {proc.exitcode}"
    return result


# --- Report ---------------------------------------------------------------


HEADER = (
    "engine", "model", "device", "mode", "load s", "clip", "latency ms", "RTF",
    "CPU s", "GPU ms", "peak RSS MB", "peak PSS MB", "idle PSS MB", "used PSS MB",
    "peak VRAM MB", "WER", "text",
)


def _num(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}"


DEVICE_BUSY_NOTE = (
    "* GPU ms of a ROCm row: the whole GPU's gpu_busy_percent integrated over "
    "the run, above its idle level.\n  ROCm work has no per-process counters.")


def _cpu_cell(c: ClipResult) -> str:
    return "unread" if c.cpu_s is None else f"{c.cpu_s:.2f}"


def _gpu_cell(r: ModelResult, c: ClipResult) -> str:
    if c.gpu_ms is None:
        return "unread"
    return f"{c.gpu_ms:.0f}" + ("*" if r.gpu_busy_source == "device" else "")


def _device_label(r: ModelResult) -> str:
    if r.compute_type and r.engine == "whisper":
        return f"{r.device} {r.compute_type}"
    return r.device


def format_table(results: list[ModelResult]) -> str:
    rows: list[tuple[str, ...]] = []
    for r in results:
        mode = "live" if r.live else "batch"
        if r.error:
            rows.append((r.engine, r.model, r.device) + ("-",) * (len(HEADER) - 4)
                        + (f"SKIPPED: {r.error}",))
            continue
        for i, c in enumerate(r.clips):
            first = i == 0
            text = c.text if len(c.text) <= 48 else c.text[:45] + "..."
            rows.append((
                r.engine if first else "",
                r.model if first else "",
                _device_label(r) if first else "",
                mode if first else "",
                f"{r.load_s:.1f}" if first and r.load_s is not None else "",
                c.clip,
                f"{c.latency_ms:.0f}",
                f"{c.rtf:.3f}",
                _cpu_cell(c),
                _gpu_cell(r, c),
                _num(r.peak_rss_mb) if first else "",
                _num(r.peak_pss_mb) if first else "",
                _num(r.idle_pss_mb) if first else "",
                _num(r.used_pss_mb) if first else "",
                _num(r.peak_vram_mb) if first else "",
                f"{c.wer:.1%}" if c.wer is not None else "-",
                text,
            ))
    n = len(HEADER)
    widths = [max(len(str(row[i])) for row in (HEADER, *rows)) for i in range(n)]
    line = "  ".join
    out = [line(h.ljust(w) for h, w in zip(HEADER, widths, strict=True))]
    out.append(line("-" * w for w in widths))
    out += [line(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in rows]
    if any(r.gpu_busy_source == "device" and not r.error for r in results):
        out += ["", DEVICE_BUSY_NOTE]
    return "\n".join(out)


def format_soak_table(results: list[ModelResult]) -> str:
    """Before/after idle memory for --soak (MCC-209). Growth over 5% is
    flagged: the requirements target is under 5% after 50 dictations."""
    header = ("engine", "model", "device", "dictations", "PSS before MB",
              "PSS after MB", "PSS growth", "VRAM before MB", "VRAM after MB")
    rows = []
    for r in results:
        if r.error or not r.soak_runs:
            continue
        growth = soak_growth(r.soak_before_pss_mb, r.soak_after_pss_mb)
        flag = "" if growth is None or growth < 0.05 else "  OVER 5%"
        rows.append((r.engine, r.model, _device_label(r), str(r.soak_runs),
                     _num(r.soak_before_pss_mb), _num(r.soak_after_pss_mb),
                     ("-" if growth is None else f"{growth:+.1%}") + flag,
                     _num(r.soak_before_vram_mb), _num(r.soak_after_vram_mb)))
    if not rows:
        return ""
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(len(header))]
    line = "  ".join
    out = [line(h.ljust(w) for h, w in zip(header, widths, strict=True)),
           line("-" * w for w in widths)]
    out += [line(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in rows]
    return "\n".join(out)


def results_json(results: list[ModelResult], clips: list[Clip],
                 idle_gap: float | None = None) -> str:
    """Every raw number, for the README table and later comparisons."""
    return json.dumps({
        "idle_gap_s": idle_gap,
        "clips": [{"name": c.name, "seconds": round(c.seconds, 3)} for c in clips],
        "results": [dataclasses.asdict(r) for r in results],
    }, indent=2)


# --- Idle app --------------------------------------------------------------


def app_idle_cpu(seconds: float, find=None, cpu=None, sleep=time.sleep):
    """``(pid, % of one core)`` the running app used over ``seconds``, or
    None when no app is running or its CPU time can't be read (MCC-224).
    With several apps running, the first (lowest pid) is measured."""
    from verbal_code import memstats

    find = find or memstats.find_app_pids
    cpu = cpu or memstats.cpu_seconds
    pids = find()
    if not pids:
        return None
    pid = pids[0]
    before, t0 = cpu(pid), time.monotonic()
    sleep(seconds)
    after, elapsed = cpu(pid), time.monotonic() - t0
    if before is None or after is None or elapsed <= 0:
        return None
    return pid, 100 * (after - before) / elapsed


# --- CLI ------------------------------------------------------------------


def gpu_status() -> tuple[bool, str]:
    """(usable, why not) for ``--device cuda`` rows. Detection only reads
    sysfs and runs short probes; it imports no GPU library."""
    from verbal_code import gpu

    report = gpu.detect()
    if report.recommended_backend == "cpu":
        return False, f"no usable GPU ({report.runtime_detail})"
    if report.recommended_backend == "rocm" and gpu.installed_ct2_flavor()[0] != "rocm":
        return False, "the ROCm build of CTranslate2 is not installed"
    if report.needs_ld_library_path and gpu.ROCM_LIB_DIR not in os.environ.get(
            "LD_LIBRARY_PATH", ""):
        # Children are spawned fresh, so they pick this up (like the launcher).
        os.environ["LD_LIBRARY_PATH"] = gpu.ROCM_LIB_DIR + (
            ":" + os.environ["LD_LIBRARY_PATH"]
            if os.environ.get("LD_LIBRARY_PATH") else "")
    return True, ""


def _model_plan(
    engines_arg: str | None,
    models_arg: str | None,
    devices: tuple[str, ...] = ("cpu",),
    gpu_check=gpu_status,
):
    """[(engine, model, device)] to run, and ModelResults for what is skipped."""
    from verbal_code.transcriber import AVAILABLE_MODELS, installed_engines

    wanted = engines_arg.split(",") if engines_arg else list(AVAILABLE_MODELS)
    only_models = set(models_arg.split(",")) if models_arg else None
    installed = set(installed_engines())
    gpu_ok, gpu_why = (gpu_check() if "cuda" in devices else (False, ""))
    plan, skipped = [], []
    for engine in wanted:
        if engine not in AVAILABLE_MODELS:
            skipped.append(ModelResult(engine, "-", error="unknown engine"))
            continue
        engine_devices = [d for d in devices
                          if d == "cpu" or engine in GPU_ENGINES]
        for model in AVAILABLE_MODELS[engine]:
            if only_models and model not in only_models:
                continue
            for device in engine_devices:
                if engine not in installed:
                    skipped.append(ModelResult(engine, model, device=device,
                                               error="not installed"))
                elif device == "cuda" and not gpu_ok:
                    skipped.append(ModelResult(engine, model, device=device,
                                               error=gpu_why))
                else:
                    plan.append((engine, model, device))
    return plan, skipped


def _devices(value: str) -> tuple[str, ...]:
    devices = tuple(dict.fromkeys(d.strip() for d in value.split(",") if d.strip()))
    bad = [d for d in devices if d not in DEVICES]
    if bad or not devices:
        raise argparse.ArgumentTypeError(
            f"devices are {', '.join(DEVICES)} (comma-separated), not {value!r}")
    return devices


def _seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        seconds = -1.0
    if not seconds >= 0 or seconds == float("inf"):
        raise argparse.ArgumentTypeError(
            f"want a number of seconds >= 0, not {value!r}")
    return seconds


def _load_clips(args) -> list[Clip]:
    clips = record_clips() if args.record else []
    for path in args.wav or []:
        sidecar = os.path.splitext(path)[0] + ".txt"
        reference = None
        if os.path.isfile(sidecar):
            with open(sidecar) as f:
                reference = f.read().strip()
        clips.append(Clip(os.path.basename(path), load_wav(path), reference))
    # Explicit --reference values win, matched to clips in order.
    for clip, reference in zip(clips, args.reference or [], strict=False):
        clip.reference = reference
    return clips


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wav", action="append", help="WAV clip (repeatable)")
    parser.add_argument(
        "--record", action="store_true", help="record a 5s and a 15s clip"
    )
    parser.add_argument(
        "--reference", action="append", help="reference text per clip, in order"
    )
    parser.add_argument("--engines", help="comma-separated engines (default: all)")
    parser.add_argument("--models", help="comma-separated models to restrict to")
    parser.add_argument("--runs", type=int, default=3, help="timed runs per clip")
    parser.add_argument("--cpu-threads", type=int, help="override stt.cpu_threads")
    parser.add_argument(
        "--device", type=_devices, default=("cpu",),
        help="cpu, cuda, or cpu,cuda (default cpu). cuda runs Whisper on the "
             "GPU (NVIDIA or ROCm); other engines are CPU-only",
    )
    parser.add_argument("--json", metavar="PATH", help="also write raw results here")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
        help="config override for every row, e.g. stt.onnx.cpu_mem_arena=false "
             "(repeatable)",
    )
    parser.add_argument(
        "--soak", type=int, default=0, metavar="N",
        help="after the timed runs, N more dictations per model, reporting "
             "idle PSS/VRAM before and after (memory-growth check)",
    )
    parser.add_argument(
        "--app-idle-cpu", type=float, nargs="?", const=APP_IDLE_SECONDS,
        metavar="SECONDS",
        help="measure the running app's CPU use while idle (default "
             f"{APP_IDLE_SECONDS} s) as a percentage of one core, then exit",
    )
    parser.add_argument(
        "--idle-gap", type=_seconds, default=None, metavar="SECONDS",
        help=f"idle pause before every timed run (default {IDLE_GAP_S:g}; 0 = "
             "back to back). Not counted in any measurement. Applies to --soak "
             "dictations only when given explicitly",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    idle_gap = IDLE_GAP_S if args.idle_gap is None else args.idle_gap
    soak_gap = 0.0 if args.idle_gap is None else args.idle_gap
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)

    if args.app_idle_cpu is not None:
        print(f"Measuring the running app's idle CPU for {args.app_idle_cpu:g} s; "
              "don't dictate ...", flush=True)
        measured = app_idle_cpu(args.app_idle_cpu)
        if measured is None:
            print("No running Verbal Code app found (or its CPU time is unreadable).")
            return 1
        pid, percent = measured
        print(f"App pid {pid}: {percent:.2f}% of one core over "
              f"{args.app_idle_cpu:g} s")
        return 0
    if not args.wav and not args.record:
        parser.error("give at least one --wav, or --record")
    clips = _load_clips(args)
    plan, results = _model_plan(args.engines, args.models, args.device)
    for r in results:
        if r.device == "cuda" and r.error:
            print(f"Skipping GPU rows: {r.error}")
            break

    print(f"{os.cpu_count()} logical CPUs; clips: " + ", ".join(
        f"{c.name} ({c.seconds:.1f}s)" for c in clips
    ))
    for engine, model, device in plan:
        print(f"  benchmarking {engine} / {model} on {device} ...", flush=True)
        results.append(run_isolated(engine, model, clips, args.runs,
                                    args.cpu_threads, device, args.soak,
                                    args.overrides, idle_gap, soak_gap))

    order = {key: i for i, key in enumerate(plan)}
    results.sort(key=lambda r: (r.error is not None,
                                order.get((r.engine, r.model, r.device), 99)))
    print()
    print(f"Idle gap before each timed run: {idle_gap:g} s")
    print(format_table(results))
    soak_table = format_soak_table(results)
    if soak_table:
        print(f"\nMemory soak ({args.soak} dictations per model):")
        print(soak_table)
    if args.json:
        with open(args.json, "w") as f:
            f.write(results_json(results, clips, idle_gap) + "\n")
        print(f"\nRaw results written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
