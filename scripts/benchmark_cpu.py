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
engines are CPU-only and run only when ``cpu`` is among the devices, except
transcribe_cpp, which always runs once, on its Vulkan GPU (MCC-231). A GPU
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

Personal dictation set (MCC-226): ``--record-set [DIR]`` walks through the 50
prompts in ``scripts/dictation_prompts.json`` and records each from the
configured microphone; ``--set-dir DIR`` scores engines on those recordings,
on raw engine output and after Verbal Code's own text processing.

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

    # Record the personal dictation set, then score engines on it:
    python scripts/benchmark_cpu.py --record-set
    python scripts/benchmark_cpu.py --set-dir ~/.local/share/verbal-code-dictation-set \
        --engines parakeet,whisper --device cpu,cuda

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
# Engines with one device of their own, run once whatever --device says
# (MCC-231: transcribe_cpp on a Vulkan GPU).
FIXED_DEVICE_ENGINES = {"transcribe_cpp": "vulkan"}
SAMPLE_INTERVAL_S = 0.05  # memory sampler period
SETTLE_S = 0.5  # pause before the idle-memory reading
DEVICE_SAMPLE_S = 0.005  # gpu_busy_percent sampler period (ROCm rows)
DEVICE_BASELINE_READS = 5  # idle gpu_busy_percent reads before each run
APP_IDLE_SECONDS = 60
IDLE_GAP_S = 5.0  # default --idle-gap: the pause before every timed run
PROMPTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "dictation_prompts.json")
# Outside the repository, and outside ~/.local/share/verbal-code/ so that
# uninstall.sh and update.sh never touch the recordings.
DEFAULT_SET_DIR = os.path.expanduser("~/.local/share/verbal-code-dictation-set")
MiB = 1024 * 1024


@dataclass
class Clip:
    name: str
    audio: np.ndarray
    reference: str | None = None
    expect: str | None = None  # the typed text, for the processed WER (MCC-226)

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
    # --from-released (MCC-237): latency from the end of speech to text when
    # the model was released and reloads while the clip "is spoken", and
    # the warm latency it is compared with; medians over the runs.
    released_ms: float | None = None
    warm_ms: float | None = None
    # The first dictation after the model loaded (the untimed warm-up
    # pass), in ms: what a fresh shader cache costs (MCC-238).
    first_ms: float | None = None


#: The most a dictation from the released state may add (MCC-237).
FROM_RELEASED_BUDGET_MS = 300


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


def record_audio(wait, device=None) -> np.ndarray:
    """Record 16 kHz mono from ``device`` (default: the system's) until
    ``wait()`` returns."""
    from verbal_code.audio import AudioCapture

    capture = AudioCapture(sample_rate=SAMPLE_RATE, device_index=device)
    capture.start()
    try:
        wait()
    finally:
        audio = capture.stop()
    return audio


def record_clips(seconds_list=RECORD_SECONDS) -> list[Clip]:
    """Record one clip per duration from the default microphone."""
    clips = []
    for seconds in seconds_list:
        input(f"Press Enter, then speak for {seconds}s... ")
        clips.append(Clip(f"rec-{seconds}s",
                          record_audio(lambda s=seconds: time.sleep(s))))
    return clips


def write_wav(path: str, audio: np.ndarray) -> None:
    """16-bit 16 kHz mono WAV, written to a temporary file and renamed, so
    an interrupted take never leaves a half-written file that looks done."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    tmp = path + ".part"
    with wave.open(tmp, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    os.replace(tmp, path)


# --- Accuracy -------------------------------------------------------------


def _words(text: str) -> list[str]:
    """Lowercase words with punctuation dropped, so engines that punctuate
    and capitalise aren't penalised against plain references."""
    return re.sub(r"[^\w\s']", " ", text.lower()).split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """(substitutions + deletions + insertions) / reference word count."""
    errors, words = word_errors(reference, hypothesis)
    if not words:
        return 0.0 if not errors else 1.0
    return errors / words


_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
         "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
         "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety"]


def number_words(n: int) -> list[str]:
    """``30`` -> ``["thirty"]``, ``1250`` -> ``["one", "thousand", "two",
    "hundred", "fifty"]``; below a million."""
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        return [_ONES[n // 100], "hundred"] + (number_words(n % 100) if n % 100
                                               else [])
    return number_words(n // 1000) + ["thousand"] + (number_words(n % 1000)
                                                     if n % 1000 else [])


def _spelled(words: list[str]) -> list[str]:
    out: list[str] = []
    for w in words:
        out += number_words(int(w)) if w.isdigit() and int(w) < 10**6 else [w]
    return out


def word_errors(reference: str, hypothesis: str,
                spell_numbers: bool = False) -> tuple[int, int]:
    """(substitutions + deletions + insertions, reference word count), so a
    set's WER can be pooled over every word rather than averaged per clip.
    ``spell_numbers`` writes digits as words on both sides first, so an
    engine typing "30 seconds" for "thirty seconds" isn't counted wrong."""
    ref, hyp = _words(reference), _words(hypothesis)
    if spell_numbers:
        ref, hyp = _spelled(ref), _spelled(hyp)
    if not ref:
        return len(hyp), 0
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
    return previous[-1], len(ref)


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
            # This process and its children: transcribe_cpp's model lives in
            # a worker process (MCC-235).
            from verbal_code.memstats import tree_snapshot as snapshot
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

        # Counted over this process and its children (the worker, MCC-235).
        self._cpu = cpu or memstats.tree_cpu_seconds
        self._engine_ns = engine_ns or memstats.tree_gpu_engine_ns
        self._devices = devices or memstats.tree_gpu_devices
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
                gap: float = 0.0, first: list[float] | None = None):
    """``(latency ms, RTF, text, CPU s, GPU ms)``, medians over ``runs``.
    Each timed run starts after ``gap`` idle seconds, outside its window.
    ``first`` receives the warm-up pass's latency in ms: the first
    dictation after the load (MCC-238)."""
    t0 = time.perf_counter()
    transcriber.transcribe_batch(clip.audio)  # warm-up pass: not in the medians
    if first is not None:
        first.append((time.perf_counter() - t0) * 1000)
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


def _time_from_released(transcriber, clip: Clip, runs: int,
                        gap: float = 0.0) -> tuple[float, float]:
    """``(released ms, warm ms)``, medians over ``runs`` (MCC-237).

    A released run does what the app does on a hotkey press while the model
    is released: unload, then start the load on a thread while the clip
    plays in real time (the user speaking), then transcribe once speech
    ends, after waiting for whatever is left of the load. Latency runs from
    the end of speech to the text. A warm run follows each, on the model
    just loaded, so both see the same GPU state.
    """
    import threading

    released, warm = [], []
    for _ in range(runs):
        _idle(gap)
        transcriber.unload_model()
        loader = threading.Thread(target=transcriber.load_model)
        loader.start()  # the hotkey press
        time.sleep(clip.seconds)  # recording while the user speaks
        t0 = time.perf_counter()  # the release
        loader.join()
        transcriber.transcribe_batch(clip.audio)
        released.append(time.perf_counter() - t0)
        _idle(gap)
        t0 = time.perf_counter()
        transcriber.transcribe_batch(clip.audio)
        warm.append(time.perf_counter() - t0)
    return statistics.median(released) * 1000, statistics.median(warm) * 1000


def format_from_released(results: list[ModelResult]) -> str:
    """One line per clip: released and warm latency, and the difference
    against FROM_RELEASED_BUDGET_MS."""
    lines = []
    for r in results:
        for c in r.clips:
            if c.released_ms is None or c.warm_ms is None:
                continue
            extra = c.released_ms - c.warm_ms
            verdict = "pass" if extra <= FROM_RELEASED_BUDGET_MS else "OVER"
            lines.append(f"{r.engine} / {r.model} {c.clip}: released "
                         f"{c.released_ms:.0f} ms, warm {c.warm_ms:.0f} ms, "
                         f"+{extra:.0f} ms (budget {FROM_RELEASED_BUDGET_MS}): "
                         f"{verdict}")
    return "\n".join(lines)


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
    from_released: bool = False,
) -> ModelResult:
    # Imported up front, as the app does at startup: otherwise the first
    # transcribe_batch pays sounddevice's ~0.3 s import (MCC-238).
    import verbal_code.audio  # noqa: F401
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
            if device in ("cuda", "vulkan") and ran_on != device:
                reason = getattr(transcriber, "fallback_reason", None) or "unknown"
                raise RuntimeError(f"fell back to the CPU ({reason})")
            idle = _settle_snapshot(sampler)
            result.idle_pss_mb, result.idle_vram_mb = _mb(idle.pss), _mb(idle.vram)
            meter = meter or UsageMeter()
            result.gpu_busy_source = meter.select_source()

            for clip in clips:
                first: list[float] = []
                if result.live:
                    timed = _time_live(transcriber, clip, runs, meter, idle_gap)
                else:
                    timed = _time_batch(transcriber, clip, runs, meter, idle_gap,
                                        first=first)
                latency_ms, rtf, text, cpu_s, gpu_ms = timed
                wer = word_error_rate(clip.reference, text) if clip.reference else None
                result.clips.append(ClipResult(clip.name, latency_ms, rtf, text, wer,
                                               cpu_s, gpu_ms,
                                               first_ms=first[0] if first else None))
            used = _settle_snapshot(sampler)
            result.used_pss_mb, result.used_vram_mb = _mb(used.pss), _mb(used.vram)
            if from_released and not result.live:
                for clip, clip_result in zip(clips, result.clips, strict=True):
                    clip_result.released_ms, clip_result.warm_ms = \
                        _time_from_released(transcriber, clip, runs, idle_gap)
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
     idle_gap, soak_gap, from_released) = args
    apply_ct2_environment(benchmark_config(engine, model, device, cpu_threads,
                                           overrides))
    queue.put(benchmark_model(*args[:9], idle_gap=idle_gap, soak_gap=soak_gap,
                              from_released=from_released))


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
    from_released: bool = False,
) -> ModelResult:
    """Benchmark one model in a fresh process (true per-model peak memory;
    a crash in native code can't take the whole run down)."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(
        target=_child,
        args=(queue, engine, model, clips, runs, cpu_threads, device, None, soak,
              overrides, idle_gap, soak_gap, from_released),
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


MARKDOWN_HEADER = (
    "| Engine / model | Device | Load s | Latency ms | CPU s | GPU ms | Peak PSS "
    "| Idle PSS | Used PSS | Used VRAM | Peak VRAM | WER |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|")


def _pair(values: list[str]) -> str:
    return " / ".join(values)


def format_markdown(results: list[ModelResult]) -> str:
    """The README's baseline table (MCC-243): one row per model, the clips'
    numbers joined with " / ", memory in MB, so the table is pasted from
    this output rather than typed."""
    rows = [MARKDOWN_HEADER]
    for r in results:
        if r.error:
            continue
        cells = [
            f"{r.engine} `{r.model}`", _device_label(r),
            "-" if r.load_s is None else f"{r.load_s:.1f}",
            _pair([f"{c.latency_ms:.0f}" for c in r.clips]),
            _pair([_cpu_cell(c) for c in r.clips]),
            _pair([_gpu_cell(r, c) for c in r.clips]),
            _num(r.peak_pss_mb), _num(r.idle_pss_mb), _num(r.used_pss_mb),
            _num(r.used_vram_mb), _num(r.peak_vram_mb),
            _pair(["-" if c.wer is None else f"{c.wer:.0%}" for c in r.clips]),
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def format_set_markdown(scores: list) -> str:
    """The README's personal-set table (MCC-243), from score_set."""
    rows = ["| Engine / model | Device | Raw WER | Typed WER | Typed wrong |",
            "|---|---|---|---|---|"]
    for s in scores:
        if s.error:
            continue
        rows.append(f"| {s.engine} `{s.model}` | {s.device} | {s.raw_wer:.1%} | "
                    f"{s.processed_wer:.1%} | {len(s.misses)} of {s.utterances} |")
    return "\n".join(rows)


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


DEFAULT_SWITCH_PAIR = (("transcribe_cpp", "parakeet-tdt-0.6b-v2"),
                       ("parakeet", "nemo-parakeet-tdt-0.6b-v2"))


@dataclass
class SwitchSoakResult:
    """--switch-soak (MCC-241): memory with no model loaded after one warm
    round of both models (before) and after N more switches (after)."""

    pair: tuple[tuple[str, str], ...]
    switches: int
    before_pss_mb: float | None = None
    after_pss_mb: float | None = None
    before_vram_mb: float | None = None
    after_vram_mb: float | None = None
    peak_pss_mb: float | None = None
    error: str | None = None

    def passed(self) -> bool:
        """PSS growth under 5% and VRAM back to where it started."""
        growth = soak_growth(self.before_pss_mb, self.after_pss_mb)
        return (self.error is None and growth is not None and growth < 0.05
                and (self.after_vram_mb or 0) <= (self.before_vram_mb or 0))


def switch_soak(pair, n: int, clip: Clip, cpu_threads: int | None,
                snapshot=None, create=None) -> SwitchSoakResult:
    """Switch between the two models ``n`` times the way a tray switch to
    or from transcribe_cpp does: unload the old model, load the new one,
    then one dictation on it."""
    from verbal_code.memstats import trim_heap

    if create is None:
        from verbal_code.transcriber import create_transcriber as create
    result = SwitchSoakResult(tuple(pair), n)
    sampler = MemorySampler(snapshot)
    configs = [benchmark_config(engine, model,
                                FIXED_DEVICE_ENGINES.get(engine, "cpu"),
                                cpu_threads)
               for engine, model in pair]
    try:
        with sampler:
            def switch_to(i: int) -> None:
                transcriber = create(configs[i % len(configs)])
                transcriber.load_model()
                transcriber.transcribe_batch(clip.audio)
                transcriber.unload_model()
                trim_heap()

            for i in range(len(configs)):  # warm: first loads allocate once
                switch_to(i)
            before = _settle_snapshot(sampler)
            for i in range(n):
                switch_to(i)
            after = _settle_snapshot(sampler)
        result.before_pss_mb, result.after_pss_mb = _mb(before.pss), _mb(after.pss)
        result.before_vram_mb = _mb(before.vram)
        result.after_vram_mb = _mb(after.vram)
    except Exception as exc:  # noqa: BLE001 — report and move on
        result.error = f"{type(exc).__name__}: {exc}".splitlines()[0][:120]
    result.peak_pss_mb = _mb(sampler.peak_pss)
    return result


def _switch_child(queue, pair, n, clip, cpu_threads) -> None:
    logging.getLogger("verbal_code").setLevel(logging.WARNING)
    from verbal_code.memstats import pin_mmap_threshold

    pin_mmap_threshold()
    queue.put(switch_soak(pair, n, clip, cpu_threads))


def run_switch_soak(pair, n: int, clip: Clip,
                    cpu_threads: int | None) -> SwitchSoakResult:
    """switch_soak in a fresh process, like every benchmark row."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_switch_child,
                       args=(queue, pair, n, clip, cpu_threads))
    proc.start()
    try:
        result = queue.get()
    except Exception as exc:  # noqa: BLE001
        result = SwitchSoakResult(tuple(pair), n, error=f"no result: {exc}")
    proc.join()
    return result


def format_switch_soak(r: SwitchSoakResult) -> str:
    names = " <-> ".join(f"{engine} ({model})" for engine, model in r.pair)
    if r.error:
        return f"Switch soak {names}: {r.error}"
    growth = soak_growth(r.before_pss_mb, r.after_pss_mb)
    verdict = "pass" if r.passed() else "FAIL"
    return (f"Switch soak, {r.switches} switches {names}, nothing loaded: "
            f"PSS {_num(r.before_pss_mb)} -> {_num(r.after_pss_mb)} MB "
            f"({'-' if growth is None else f'{growth:+.1%}'}), VRAM "
            f"{_num(r.before_vram_mb)} -> {_num(r.after_vram_mb)} MB, peak PSS "
            f"{_num(r.peak_pss_mb)} MB: {verdict}")


def results_json(results: list[ModelResult], clips: list[Clip],
                 idle_gap: float | None = None,
                 set_scores: list | None = None) -> str:
    """Every raw number, for the README table and later comparisons."""
    extra = ({"set_scores": [dataclasses.asdict(s) for s in set_scores]}
             if set_scores is not None else {})
    return json.dumps({
        **extra,
        "idle_gap_s": idle_gap,
        "clips": [{"name": c.name, "seconds": round(c.seconds, 3)} for c in clips],
        "results": [dataclasses.asdict(r) for r in results],
    }, indent=2)


# --- Personal dictation set (MCC-226) ---------------------------------------


@dataclass
class Prompt:
    id: str
    category: str
    say: str  # what to read aloud, spoken commands included
    expect: str  # what Verbal Code should type


def load_prompts(path: str = PROMPTS_PATH) -> list[Prompt]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [Prompt(p["id"], p["category"], p["say"], p["expect"])
            for p in data["prompts"]]


def _take_warning(audio: np.ndarray) -> str | None:
    if len(audio) < SAMPLE_RATE // 2:
        return "under half a second: was Enter pressed twice?"
    peak = float(np.max(np.abs(audio)))
    if peak < 0.01:
        return "almost silent: check the microphone"
    if peak >= 0.999:
        return "clipped: move back from the microphone or lower its gain"
    return None


def record_set(directory: str, prompts: list[Prompt], record, ask=input,
               play=None, out=print) -> int:
    """Walk through ``prompts`` and record each one not yet in ``directory``
    as ``<id>.wav``, with what was read in ``<id>.txt``. A take can be
    played back and redone before it is kept; quitting keeps every take
    saved so far, and the next run resumes at the first missing prompt.
    ``record(wait)`` returns the audio captured until ``wait()`` returns.
    Returns the number of takes saved."""
    os.makedirs(directory, exist_ok=True)
    have = sum(os.path.exists(os.path.join(directory, f"{p.id}.wav"))
               for p in prompts)
    out(f"{have} of {len(prompts)} prompts already recorded in {directory}")
    saved = 0
    for n, prompt in enumerate(prompts, 1):
        wav = os.path.join(directory, f"{prompt.id}.wav")
        if os.path.exists(wav):
            continue
        while True:
            out(f"\n[{n}/{len(prompts)}] {prompt.category}. Read this aloud, "
                f"spoken commands included:\n\n    {prompt.say}\n")
            if ask("Enter to start recording, q to stop for now: ").strip() == "q":
                return saved
            audio = record(lambda: ask("Recording... Enter to stop: "))
            warning = _take_warning(audio)
            out(f"  {len(audio) / SAMPLE_RATE:.1f} s"
                + (f"  ({warning})" if warning else ""))
            choice = "p"
            while choice == "p":
                choice = ask("Enter = keep, r = redo, p = play back, "
                             "q = quit without keeping it: ").strip().lower()
                if choice == "p" and play is not None:
                    play(audio)
            if choice == "q":
                return saved
            if choice == "r":
                continue
            write_wav(wav, audio)
            with open(os.path.join(directory, f"{prompt.id}.txt"), "w",
                      encoding="utf-8") as f:
                f.write(prompt.say + "\n")
            saved += 1
            break
    out(f"\nAll {len(prompts)} prompts are recorded in {directory}.")
    return saved


def load_set(directory: str, prompts: list[Prompt]) -> tuple[list[Clip], int]:
    """The recorded prompts as clips, in prompt order, and how many prompts
    have no recording yet."""
    clips, missing = [], 0
    for prompt in prompts:
        wav = os.path.join(directory, f"{prompt.id}.wav")
        if not os.path.exists(wav):
            missing += 1
            continue
        clips.append(Clip(prompt.id, load_wav(wav), prompt.say, prompt.expect))
    return clips, missing


class TextPipeline:
    """Verbal Code's own text processing, in the order of
    ``VerbalCode._postprocess``: dictionary, then address rules, then the
    punctuation commands and capitals. Built from the user's config; it only
    reads the dictionary (no spelled-term suggestions are saved)."""

    def __init__(self, config: dict):
        from verbal_code.app import _create_address_normalizer
        from verbal_code.dictionary import DictionaryStore, default_dictionary_path
        from verbal_code.dictionary_corrector import (
            DEFAULT_FUZZY_THRESHOLD,
            DictionaryCorrector,
        )
        from verbal_code.injector import DEFAULT_BULLET_MARKER, TextProcessor

        dictionary = config.get("dictionary") or {}
        self._corrector = None
        if dictionary.get("enabled", True):
            self._corrector = DictionaryCorrector(
                DictionaryStore(dictionary.get("path") or default_dictionary_path()),
                fuzzy_threshold=dictionary.get("fuzzy_threshold",
                                               DEFAULT_FUZZY_THRESHOLD))
        self._address = _create_address_normalizer(config, on_spelled=None)
        self._punctuation = (config.get("injection") or {}).get(
            "punctuation_commands", True)
        self._bullet_marker = (config.get("injection") or {}).get(
            "bullet_marker", DEFAULT_BULLET_MARKER)
        self._text_processor_cls = TextProcessor

    def __call__(self, text: str) -> str:
        if self._corrector is not None:
            text = self._corrector.correct(text)
        if self._address is not None:
            text = self._address.normalize(text)
        # A fresh processor per utterance: each recording is one dictation.
        processor = self._text_processor_cls(
            punctuation_commands=self._punctuation,
            bullet_marker=self._bullet_marker)
        return processor.process(text).strip()


@dataclass
class SetMiss:
    id: str
    expect: str
    raw: str
    processed: str


@dataclass
class SetScore:
    engine: str
    model: str
    device: str
    utterances: int = 0
    raw_wer: float | None = None  # raw output against what was read
    processed_wer: float | None = None  # typed text against the expected text
    misses: list[SetMiss] = field(default_factory=list)
    error: str | None = None


_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|"
                      r"\b[\w-]+(?:\.[\w-]+)+(?:/[\w./-]*)?")


def _addresses(text: str) -> list[str]:
    """Email addresses, domains and URLs in typed text, without sentence
    punctuation. WER can't see them: ``doe@example.com`` and
    ``jane.doe@example.com`` normalise to the same words."""
    return [m.rstrip(".").lower() for m in _ADDRESS.findall(text)]


def score_set(result: ModelResult, clips: list[Clip], pipeline) -> SetScore:
    """Pooled WER over the set (errors over every reference word, numbers
    compared as words), raw and after ``pipeline``, plus each utterance
    whose typed text is wrong: a word error, or an expected address not
    typed exactly."""
    score = SetScore(result.engine, result.model, _device_label(result),
                     error=result.error)
    if result.error:
        return score
    by_name = {c.name: c for c in clips}
    raw_err = raw_words = out_err = out_words = 0
    for c in result.clips:
        clip = by_name[c.clip]
        processed = pipeline(c.text)
        e, n = word_errors(clip.reference or "", c.text, spell_numbers=True)
        raw_err, raw_words = raw_err + e, raw_words + n
        e, n = word_errors(clip.expect or "", processed, spell_numbers=True)
        out_err, out_words = out_err + e, out_words + n
        typed = set(_addresses(processed))
        if e or any(a not in typed for a in _addresses(clip.expect or "")):
            score.misses.append(SetMiss(c.clip, clip.expect or "", c.text, processed))
    score.utterances = len(result.clips)
    score.raw_wer = raw_err / raw_words if raw_words else None
    score.processed_wer = out_err / out_words if out_words else None
    return score


def format_set_report(scores: list[SetScore], missing: int = 0) -> str:
    def pct(value):
        return "-" if value is None else f"{value:.1%}"

    header = ("engine", "model", "device", "utterances", "raw WER", "typed WER",
              "wrong")
    rows = []
    for s in scores:
        if s.error:
            rows.append((s.engine, s.model, s.device, "-", "-", "-",
                         f"SKIPPED: {s.error}"))
        else:
            rows.append((s.engine, s.model, s.device, str(s.utterances),
                         pct(s.raw_wer), pct(s.processed_wer), str(len(s.misses))))
    widths = [max(len(r[i]) for r in (header, *rows)) for i in range(len(header))]
    line = "  ".join
    out = [line(h.ljust(w) for h, w in zip(header, widths, strict=True)),
           line("-" * w for w in widths)]
    out += [line(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows]
    if missing:
        out.append(f"\n{missing} prompts have no recording yet; they are not "
                   "counted.")
    for s in scores:
        if s.error or not s.misses:
            continue
        out.append(f"\n{s.engine} / {s.model} ({s.device}): "
                   f"{len(s.misses)} utterances typed wrong")
        for miss in s.misses:
            out.append(f"  {miss.id}  expected: {miss.expect!r}")
            out.append(f"      typed:    {miss.processed!r}")
            out.append(f"      raw:      {miss.raw!r}")
    return "\n".join(out)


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
        if engine in FIXED_DEVICE_ENGINES:
            engine_devices = [FIXED_DEVICE_ENGINES[engine]]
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


def _run_record_set(args) -> int:
    from verbal_code.app import load_config

    device = (load_config(args.config).get("audio") or {}).get("device")

    def play(audio):
        import sounddevice as sd

        sd.play(audio, SAMPLE_RATE)
        sd.wait()

    print("Recording the personal dictation set. Read each prompt as you would "
          "dictate it,\nspoken commands included. Recordings stay on this "
          "machine; nothing is uploaded.")
    try:
        record_set(args.record_set, load_prompts(args.prompts),
                   lambda wait: record_audio(wait, device), play=play)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Takes saved so far are kept; run again to resume.")
    return 0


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
        "--markdown", action="store_true",
        help="also print the results as the README's markdown table")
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
        "--empty-shader-cache", action="store_true",
        help="run every row with a new, empty MESA_SHADER_CACHE_DIR (as after "
             "a Mesa update) and report each clip's first dictation after "
             "load (MCC-238)",
    )
    parser.add_argument(
        "--warm-shaders", action="store_true",
        help="with --empty-shader-cache: run verbal_code.shader_warmup in its "
             "own process first, as the installer and the app do",
    )
    parser.add_argument(
        "--from-released", action="store_true",
        help="after the timed runs, time each clip from the released state: "
             "unload, reload while the clip plays in real time, transcribe; "
             f"reports the latency against a warm run (budget "
             f"{FROM_RELEASED_BUDGET_MS} ms; batch engines)",
    )
    parser.add_argument(
        "--switch-soak", type=int, default=0, metavar="N",
        help="switch N times between transcribe_cpp and Parakeet on the CPU "
             "(unload, load, one dictation on the first clip) and check that "
             "PSS grows under 5%% and VRAM returns to its start, then exit",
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
    parser.add_argument(
        "--record-set", nargs="?", const=DEFAULT_SET_DIR, metavar="DIR",
        help="record the personal dictation set from the configured microphone "
             f"(default DIR {DEFAULT_SET_DIR}); resumes a partial set",
    )
    parser.add_argument(
        "--set-dir", metavar="DIR",
        help="score engines on a recorded dictation set: WER on raw output and "
             "after Verbal Code's text processing, and every utterance typed wrong",
    )
    parser.add_argument("--prompts", default=PROMPTS_PATH, help=argparse.SUPPRESS)
    parser.add_argument(
        "-c", "--config", metavar="PATH",
        help="Verbal Code config for --record-set's microphone and --set-dir's "
             "text processing (default: the user's)",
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
    if args.record_set is not None:
        return _run_record_set(args)
    set_missing = 0
    if args.set_dir:
        if args.wav or args.record:
            parser.error("--set-dir doesn't combine with --wav or --record")
        clips, set_missing = load_set(args.set_dir, load_prompts(args.prompts))
        if not clips:
            parser.error(f"no recordings in {args.set_dir}; record them with "
                         "--record-set")
        # Accuracy only: one timed pass per utterance, back to back unless a
        # gap is asked for.
        args.runs = 1
        idle_gap = soak_gap = args.idle_gap or 0.0
    elif not args.wav and not args.record:
        parser.error("give at least one --wav, or --record")
    else:
        clips = _load_clips(args)
    if args.empty_shader_cache:
        import subprocess
        import tempfile

        cache = tempfile.mkdtemp(prefix="vc-mesa-cache-", dir="/var/tmp")
        os.environ["MESA_SHADER_CACHE_DIR"] = cache  # every child inherits it
        print(f"Empty Mesa shader cache: {cache}")
        if args.warm_shaders:
            line = subprocess.run(
                [sys.executable, "-m", "verbal_code.shader_warmup"],
                capture_output=True, text=True, cwd="/").stdout.strip()
            print(f"Shader warm-up: {line}")
    if args.switch_soak:
        print(f"Switching {args.switch_soak} times ...", flush=True)
        soak = run_switch_soak(DEFAULT_SWITCH_PAIR, args.switch_soak, clips[0],
                               args.cpu_threads)
        print(format_switch_soak(soak))
        if args.json:
            with open(args.json, "w") as f:
                json.dump(dataclasses.asdict(soak), f, indent=2)
        return 0 if soak.passed() else 1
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
                                    args.overrides, idle_gap, soak_gap,
                                    **({"from_released": True}
                                       if args.from_released else {})))

    order = {key: i for i, key in enumerate(plan)}
    results.sort(key=lambda r: (r.error is not None,
                                order.get((r.engine, r.model, r.device), 99)))
    if args.set_dir:
        from verbal_code.app import load_config

        pipeline = TextPipeline(load_config(args.config))
        scores = [score_set(r, clips, pipeline) for r in results]
        print()
        print(format_set_report(scores, set_missing))
        if args.markdown:
            print("\n" + format_set_markdown(scores))
        if args.json:
            with open(args.json, "w") as f:
                f.write(results_json(results, clips, idle_gap, scores) + "\n")
            print(f"\nRaw results written to {args.json}")
        return 0
    print()
    print(f"Idle gap before each timed run: {idle_gap:g} s")
    print(format_table(results))
    if args.markdown:
        print("\n" + format_markdown(results))
    if args.empty_shader_cache:
        print("\nFirst dictation after load (empty shader cache"
              + (", warmed first" if args.warm_shaders else "") + "):")
        for r in results:
            for c in r.clips:
                if c.first_ms is not None:
                    print(f"  {r.engine} / {r.model} {c.clip}: first "
                          f"{c.first_ms:.0f} ms, then {c.latency_ms:.0f} ms")
    if args.from_released:
        print("\nFrom the released state (reload while speaking):")
        print(format_from_released(results) or "  no batch-engine rows")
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
