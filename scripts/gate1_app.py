#!/usr/bin/env python3
"""Gate 1 (MCC-243): measure an engine inside the real app.

The benchmark (``benchmark_cpu.py``) times a transcriber on its own. This
runs the real ``VerbalCode`` object: its dictation path, idle release,
reload while speaking and text processing, and with transcribe_cpp the
speech worker. Two things are replaced. The microphone is a WAV clip
handed back on release (``ClipMic``), and the text goes into a list instead
of the focused window (``Collector``). Latency comes from the app's own
``dictation_latency_ms=`` log line (hotkey release to injection complete)
and memory from its "Memory …" lines (MCC-240), as the gate asks.

It never writes the user's files: the config is read and copied, the
dictionary is copied to a scratch directory (address rules can add spelled
terms to it), and the installed-version stamp is copied so the app's
Mesa check (MCC-238) can't write the real one. Typed text stays in memory
and only its word errors are printed.

    python scripts/gate1_app.py --engine transcribe_cpp --json out.json

Run one engine per invocation, with nothing else using the GPU.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import re
import shutil
import statistics
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from benchmark_cpu import (  # noqa: E402
    DEFAULT_SET_DIR,
    SAMPLE_RATE,
    _addresses,
    load_prompts,
    load_set,
    load_wav,
    word_errors,
)

BENCH = "/var/tmp/vc-bench"
SHORT_CLIP = os.path.join(BENCH, "jfk38-16k.wav")  # 3.8 s
LONG_CLIP = os.path.join(BENCH, "dictation15-16k.wav")  # 15 s

_LATENCY = re.compile(r"dictation_latency_ms=(\d+)")
_MEMORY = re.compile(
    r"Memory (?P<event>.+?): engine=\S+ model=\S+ device=(?P<device>\S+) "
    r"daemon pss=(?P<pss>\d+|unknown) MiB.*?vram=(?P<vram>\d+|unknown) MiB"
    r" \| (?P<workers>.*)$")
_WORKER = re.compile(r"worker pid \d+ pss=(?P<pss>\d+) MiB.*?vram=(?P<vram>\d+) MiB")


class ClipMic:
    """The microphone: hands back the queued clip, plus what it heard
    between the release and the stop. The app keeps recording for
    ``audio.release_tail_ms`` after the release (MCC-247); this mic hears
    digital silence then."""

    def __init__(self):
        self.audio = np.zeros(0, np.float32)
        self.after = np.zeros(3 * SAMPLE_RATE, np.float32)
        self._released_at: float | None = None

    def release(self):
        self._released_at = time.monotonic()

    def start(self):
        self._released_at = None

    def stop(self):
        since = (time.monotonic() - self._released_at
                 if self._released_at is not None else 0.0)
        return np.concatenate([self.audio,
                               self.after[: int(since * SAMPLE_RATE)]])

    def get_chunk(self, timeout=0.1):
        return None

    def get_all_chunks(self):
        return []


class Collector:
    """The injector: keeps the typed text in memory, never logs it."""

    def __init__(self):
        self.texts: list[str] = []

    def inject(self, text):
        self.texts.append(text)


class NullTray:
    def __init__(self):
        self.states: list[str] = []
        self.notifications: list[str] = []

    def set_state(self, state):
        self.states.append(state.value)

    def notify(self, title, msg):
        self.notifications.append(msg)

    def set_device(self, device):
        pass

    def set_model(self, engine, model):
        pass

    def start(self):
        pass

    def stop(self):
        pass


class LogTap(logging.Handler):
    """Keeps the app's latency and Memory lines."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.latencies: list[tuple[int, bool]] = []
        self.memory: list[dict] = []

    def emit(self, record):
        msg = record.getMessage()
        if m := _LATENCY.search(msg):
            self.latencies.append((int(m.group(1)), "model_reload=1" in msg))
        elif m := _MEMORY.search(msg):
            workers = [{"pss": int(w.group("pss")), "vram": int(w.group("vram"))}
                       for w in _WORKER.finditer(m.group("workers"))]
            self.memory.append({
                "event": m.group("event"), "device": m.group("device"),
                "daemon_pss": _int(m.group("pss")),
                "daemon_vram": _int(m.group("vram")), "workers": workers,
                "total_pss": _int(m.group("pss")) + sum(w["pss"] for w in workers),
                "total_vram": (_int(m.group("vram")) or 0)
                + sum(w["vram"] for w in workers)})


def _int(value):
    return None if value == "unknown" else int(value)


def make_app(engine: str, model: str, scratch: str, tap: LogTap,
             device: str = "auto", tail_ms: float | None = None):
    from verbal_code import vulkan
    from verbal_code.app import VerbalCode, load_config
    from verbal_code.memstats import pin_mmap_threshold
    from verbal_code.transcriber import apply_selection

    config = copy.deepcopy(load_config())
    apply_selection(config, engine, model)
    stt = config.setdefault("stt", {})
    stt["release_after_idle_seconds"] = "auto"  # the default (MCC-236)
    stt.setdefault(engine, {})["device"] = device
    if tail_ms is not None:
        config.setdefault("audio", {})["release_tail_ms"] = tail_ms
    config.setdefault("tray", {})["enabled"] = False
    config.setdefault("logging", {})["log_transcripts"] = False
    dictionary = config.setdefault("dictionary", {})
    from verbal_code.dictionary import default_dictionary_path

    source = dictionary.get("path") or default_dictionary_path()
    copy_path = os.path.join(scratch, "dictionary.json")
    if os.path.exists(source):
        shutil.copy(source, copy_path)
    dictionary["path"] = copy_path
    if os.path.exists(vulkan.STAMP_FILE):
        stamp = os.path.join(scratch, "installed-version")
        shutil.copy(vulkan.STAMP_FILE, stamp)
        vulkan.STAMP_FILE = stamp
    pin_mmap_threshold()

    logger = logging.getLogger("verbal_code")
    logger.setLevel(logging.INFO)
    logger.addHandler(tap)
    app = VerbalCode(config, config_path=os.path.join(scratch, "config.yaml"))
    app.capture = ClipMic()
    app.injector = Collector()
    app.tray = NullTray()
    app.hotkey.start = lambda: None
    app.start()
    return app


def dictate(app, audio: np.ndarray, hold: float) -> tuple[int | None, bool]:
    """One press/release; the app's latency for it, and whether text came."""
    from verbal_code import memstats

    tap = next(h for h in logging.getLogger("verbal_code").handlers
               if isinstance(h, LogTap))
    before = len(tap.latencies)
    typed = len(app.injector.texts)
    app.capture.audio = audio
    app._on_hotkey_pressed()
    time.sleep(hold)
    cpu0 = memstats.tree_cpu_seconds()
    app.capture.release()
    app._on_hotkey_released()
    cpu1 = memstats.tree_cpu_seconds()
    dictate.last_cpu = (cpu1 - cpu0) if cpu0 is not None and cpu1 is not None else None
    latency = tap.latencies[-1][0] if len(tap.latencies) > before else None
    return latency, len(app.injector.texts) > typed


def idle_cpu_percent(seconds: float) -> float | None:
    from verbal_code import memstats

    c0, t0 = memstats.tree_cpu_seconds(), time.monotonic()
    time.sleep(seconds)
    c1, t1 = memstats.tree_cpu_seconds(), time.monotonic()
    if c0 is None or c1 is None:
        return None
    return 100 * (c1 - c0) / (t1 - t0)


def wait_settled(app, timeout=10.0) -> None:
    """A GPU retry or reload thread finished."""
    if app._gpu_retry_lock.acquire(timeout=timeout):
        app._gpu_retry_lock.release()
    app._model_ready.wait(timeout)


def run(args) -> dict:
    from verbal_code.app import log_memory
    from verbal_code.transcriber import current_selection

    scratch = tempfile.mkdtemp(prefix="vc-gate1-", dir="/var/tmp")
    tap = LogTap()
    app = make_app(args.engine, args.model, scratch, tap, args.device, args.tail_ms)
    out: dict = {"engine": args.engine, "model": args.model,
                       "device": getattr(app.transcriber, "device", "cpu"),
                 "release_tail_ms": app._release_tail_s * 1000}
    selection = current_selection(app.config)
    try:
        wait_settled(app)
        out["startup_memory"] = tap.memory[-1] if tap.memory else None
        print(f"{args.engine} / {args.model} on {out['device']}", flush=True)

        # Warm latency, from the app's log, with an idle gap before each.
        for name, path in (("3.8s", SHORT_CLIP), ("15s", LONG_CLIP)):
            audio = load_wav(path)
            lat, cpu = [], []
            for _ in range(args.runs):
                time.sleep(args.gap)
                ms, ok = dictate(app, audio, hold=0.2)
                if ms is not None and ok:
                    lat.append(ms)
                    cpu.append(dictate.last_cpu)
            out[f"warm_{name}_ms"] = lat
            out[f"warm_{name}_cpu_s"] = cpu
            print(f"  warm {name}: median {statistics.median(lat):.0f} ms "
                  f"{lat}", flush=True)

        # Loaded and idle: memory and CPU.
        log_memory("loaded, idle", selection, app.transcriber)
        out["loaded_memory"] = tap.memory[-1]
        out["idle_cpu_loaded_pct"] = idle_cpu_percent(args.idle_seconds)

        # From the released state: idle release, then a press that reloads
        # while the clip plays in real time.
        short = load_wav(SHORT_CLIP)
        lat = []
        released_memory = None
        for _ in range(args.runs):
            app._on_idle_timeout()
            released_memory = tap.memory[-1]
            time.sleep(args.gap)
            ms, ok = dictate(app, short, hold=len(short) / SAMPLE_RATE)
            if ms is not None and ok:
                lat.append(ms)
        out["released_memory"] = released_memory
        out["from_released_3.8s_ms"] = lat
        print(f"  from released 3.8s: median {statistics.median(lat):.0f} ms "
              f"{lat}", flush=True)
        app._on_idle_timeout()
        out["idle_cpu_released_pct"] = idle_cpu_percent(args.idle_seconds)
        app._reload_model()

        # The personal set through the app, args.set_passes times: typed
        # WER on the first pass, failures over all, and memory after
        # dictation 10 and after each pass.
        clips, _ = load_set(args.set_dir, load_prompts())
        errors = words = failures = 0
        wrong = []
        growth_from = None
        after_pass: list[dict] = []
        n = 0
        for p in range(args.set_passes):
            for clip in clips:
                time.sleep(args.set_gap)
                ms, ok = dictate(app, clip.audio, hold=0.05)
                wait_settled(app)
                n += 1
                if not ok or ms is None or app.tray.states[-1] == "error":
                    failures += 1
                    continue
                if p == 0:
                    typed = app.injector.texts[-1].strip()
                    e, w = word_errors(clip.expect or "", typed, spell_numbers=True)
                    errors, words = errors + e, words + w
                    addresses = set(_addresses(typed))
                    if e or any(a not in addresses
                                for a in _addresses(clip.expect or "")):
                        wrong.append(clip.name)
                if n == 10:
                    log_memory("after 10 dictations", selection, app.transcriber)
                    growth_from = tap.memory[-1]
            # After each pass: every clip length has been seen once after
            # the first, so later passes show growth that is not warm-up.
            log_memory(f"after {n} dictations", selection, app.transcriber)
            after_pass.append(tap.memory[-1])
        out["set"] = {
            "dictations": n, "failures": failures,
            "typed_wer": errors / words if words else None,
            "wrong": wrong,
            "memory_after_10": growth_from, "memory_after_pass": after_pass,
            "notifications": app.tray.notifications,
        }

        def growth(a, b):
            return (b["total_pss"] - a["total_pss"]) / a["total_pss"]

        passes_in_100 = 100 // len(clips) if clips else 0
        hundred = (after_pass[passes_in_100 - 1]
                   if 0 < passes_in_100 <= len(after_pass)
                   and passes_in_100 * len(clips) == 100 else after_pass[-1])
        if growth_from:
            out["set"]["pss_growth_10_to_100"] = growth(growth_from, hundred)
        if len(after_pass) > 1:
            out["set"]["pss_growth_per_pass"] = [
                growth(a, b) for a, b in zip(after_pass, after_pass[1:], strict=False)]
        print(f"  set: {n} dictations, {failures} failures, typed WER "
              f"{out['set']['typed_wer']:.1%}, PSS growth 10->100 "
              f"{out['set'].get('pss_growth_10_to_100', 0):+.1%}, per pass "
              + ", ".join(f"{g:+.1%}" for g in out["set"].get(
                  "pss_growth_per_pass", [])), flush=True)
        out["memory_lines"] = tap.memory
    finally:
        app.stop()
        shutil.rmtree(scratch, ignore_errors=True)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", default="transcribe_cpp")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto",
                        help="cpu: as on a machine without a GPU")
    parser.add_argument("--tail-ms", type=float, default=None,
                        help="audio.release_tail_ms (default: from the config)")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--gap", type=float, default=5.0,
                        help="idle seconds before each timed dictation")
    parser.add_argument("--idle-seconds", type=float, default=30.0)
    parser.add_argument("--set-dir", default=DEFAULT_SET_DIR)
    parser.add_argument("--set-passes", type=int, default=3)
    parser.add_argument("--set-gap", type=float, default=0.5)
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    if args.model is None:
        from verbal_code.transcriber import AVAILABLE_MODELS

        args.model = AVAILABLE_MODELS[args.engine][0]
    logging.basicConfig(level=logging.WARNING)
    for handler in logging.getLogger().handlers:  # the app logs INFO to the tap
        handler.setLevel(logging.WARNING)
    out = run(args)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
