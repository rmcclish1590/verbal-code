#!/usr/bin/env python3
"""MCC-254 spike: live typing with Parakeet Unified on Vulkan, against sherpa
Kroko on the CPU (docs/live-typing-spike.md). Not imported by the app.

transcribe_cpp comes from a scratch ``--target`` install (``--site``), models
from ``--models-dir``; the app's venv only supplies sherpa and the WER code.

  set    feed every clip of a recorded set through a stream as fast as it
         goes: streamed and batch WER, and whether committed text changed
  paced  feed one clip in real time: word-to-commit delay, latency after the
         release, CPU, GPU busy time and VRAM. Each row is its own process.

Results hold counts and timings only, never text from the set.
"""

from __future__ import annotations

import argparse
import difflib
import json
import multiprocessing as mp
import os
import statistics
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]

RATE = 16000
FEED_S = 0.1
UNIFIED = "parakeet-unified-en-0.6b-Q8_0.gguf"
TDT = "parakeet-tdt-0.6b-v2-Q8_0.gguf"


class Tcpp:
    """A GGUF model on the Vulkan GPU, streamed at one buffered setting."""

    def __init__(self, args, setting: str, filename: str = UNIFIED):
        sys.path.insert(0, args.site)
        import transcribe_cpp as tc

        self.tc = tc
        tc.set_log_callback(lambda level, message: None)
        device = next(d for d in tc.backends()
                      if d.kind == "vulkan" and d.device_type == "gpu")
        t0 = time.perf_counter()
        self.model = tc.Model(os.path.join(args.models_dir, filename),
                              backend="vulkan", device=device)
        self.session = self.model.session(n_threads=2)
        self.load_s = time.perf_counter() - t0
        self.options = {}
        if setting != "default":
            left, chunk, right = (int(v) for v in setting.split("/"))
            self.options["family"] = tc.ParakeetBufferedStreamOptions(
                left_ms=left, chunk_ms=chunk, right_ms=right)

    def batch(self, pcm: np.ndarray) -> str:
        return self.session.run(pcm).text.strip()

    def open(self) -> None:
        self.stream = self.session.stream(**self.options)

    def feed(self, pcm: np.ndarray) -> str:
        """Every committed word so far."""
        self.stream.feed(pcm)
        return self.stream.text().committed

    def finish(self) -> str:
        self.stream.finalize()
        text = self.stream.text()
        self.stream.reset()
        return text.full if not text.committed else text.committed


class Sherpa:
    """The app's own live engine, as it ships."""

    def __init__(self, args, setting: str):
        from verbal_code.transcriber import create_transcriber

        self.engine = create_transcriber({"stt": {"engine": "sherpa"}})
        t0 = time.perf_counter()
        self.engine.load_model()
        self.load_s = time.perf_counter() - t0

    def batch(self, pcm: np.ndarray) -> str:
        return self.engine.transcribe_batch(pcm)

    def open(self) -> None:
        self.engine.reset()
        self.text = ""

    def feed(self, pcm: np.ndarray) -> str:
        for text in self.engine.transcribe_stream(pcm):
            self.text = f"{self.text} {text}".strip()
        return self.text

    def finish(self) -> str:
        return f"{self.text} {self.engine.stream_finalize()}".strip()


def make(args, name: str):
    return Sherpa(args, "") if name == "sherpa" else Tcpp(args, name)


def feeds(pcm: np.ndarray):
    step = int(FEED_S * RATE)
    for start in range(0, len(pcm), step):
        yield pcm[start:start + step]


def run_set(args, name: str) -> dict:
    from benchmark_cpu import TextPipeline, load_prompts, load_set, word_errors

    from verbal_code.app import load_config

    clips, _ = load_set(os.path.expanduser(args.set_dir), load_prompts())
    part, parts = (int(v) for v in args.shard.split("/"))
    clips = clips[part::parts]
    engine, pipeline = make(args, name), TextPipeline(load_config(None))
    count = {k: [0, 0] for k in
             ("stream raw", "stream typed", "batch raw", "batch typed")}
    revised = clips_with_feed_commits = 0
    compute = 0.0
    for clip in clips:
        engine.open()
        before = ""
        t0 = time.perf_counter()
        for pcm in feeds(clip.audio.astype(np.float32)):
            now = engine.feed(pcm)
            revised += not now.startswith(before)
            before = now
        final = engine.finish()
        compute += time.perf_counter() - t0
        revised += not final.startswith(before)
        clips_with_feed_commits += bool(before.strip())
        for kind, text in (("stream", final),
                           ("batch", engine.batch(clip.audio.astype(np.float32)))):
            for how, reference, got in (("raw", clip.reference, text),
                                        ("typed", clip.expect, pipeline(text))):
                e, n = word_errors(reference or "", got, spell_numbers=True)
                count[f"{kind} {how}"][0] += e
                count[f"{kind} {how}"][1] += n
    audio = sum(len(c.audio) for c in clips) / RATE
    return {"mode": "set", "name": name, "load_s": round(engine.load_s, 2),
            "revisions": revised, "clips": len(clips),
            "clips_committing_before_release": clips_with_feed_commits,
            "compute_share_of_realtime": round(compute / audio, 3),
            **{k: f"{100 * e / n:.2f}% ({e}/{n})" for k, (e, n) in count.items()}}


def word_ends(args, pcm: np.ndarray) -> list[tuple[str, float]]:
    """When each word of the clip was spoken, from Parakeet v2's batch
    timestamps (80 ms steps)."""
    model = Tcpp(args, "default", TDT)
    result = model.session.run(pcm, timestamps="word")
    return [(_plain(w.text), w.t1_ms / 1000) for w in result.words]


def _plain(word: str) -> str:
    return "".join(c for c in word.lower() if c.isalnum())


def _paced_child(queue, args, name, pcm, reference, ends) -> None:
    from benchmark_cpu import word_errors

    from verbal_code import memstats

    engine = make(args, name)
    engine.open()  # warm-up: a whole stream, so shaders and buffers exist
    for chunk in feeds(pcm[:RATE * 4]):
        engine.feed(chunk)
    engine.finish()
    for run in range(args.runs):
        engine.open()
        commits: list[tuple[str, float]] = []
        seen = ""
        revised = 0
        slowest = 0.0
        cpu0, gpu0 = memstats.cpu_seconds(), memstats.gpu_engine_ns()
        start = time.perf_counter()
        for i, chunk in enumerate(feeds(pcm), 1):
            wait = start + i * FEED_S - time.perf_counter()  # spoken by now
            if wait > 0:
                time.sleep(wait)
            t0 = time.perf_counter()
            now = engine.feed(chunk)
            done = time.perf_counter()
            slowest = max(slowest, done - t0)
            revised += not now.startswith(seen)
            for word in now[len(seen):].split():
                commits.append((_plain(word), done - start))
            seen = now
        cpu1, gpu1 = memstats.cpu_seconds(), memstats.gpu_engine_ns()
        release = time.perf_counter()
        final = engine.finish()
        latency = time.perf_counter() - release
        delays = []
        matcher = difflib.SequenceMatcher(
            None, [w for w, _ in ends], [w for w, _ in commits], autojunk=False)
        for a, b, size in matcher.get_matching_blocks():
            delays += [commits[b + k][1] - ends[a + k][1] for k in range(size)]
        errors, words = word_errors(reference, final, spell_numbers=True)
        queue.put({
            "mode": "paced", "name": name, "run": run,
            "stream WER": f"{100 * errors / words:.1f}% ({errors}/{words})",
            "revisions": revised, "words committed while speaking": len(commits),
            "delay median / worst s": [round(statistics.median(delays), 2),
                                       round(max(delays), 2)] if delays else None,
            "release latency ms": round(latency * 1000),
            "slowest feed ms": round(slowest * 1000),
            "cpu s while speaking": round(cpu1 - cpu0, 2),
            "gpu busy ms while speaking": (None if gpu0 is None or gpu1 is None
                                           else round((gpu1 - gpu0) / 1e6)),
            "pss MiB": round((memstats.snapshot().pss or 0) / 2**20),
            "vram MiB": round((memstats.snapshot().vram or 0) / 2**20),
        })


def run_paced(args, names: list[str]) -> list[dict]:
    from benchmark_cpu import load_wav

    pcm = load_wav(args.clip).astype(np.float32)
    with open(args.reference) as f:
        reference = f.read()
    ends = word_ends(args, pcm)
    rows = []
    ctx = mp.get_context("spawn")
    for name in names:
        queue = ctx.Queue()
        child = ctx.Process(target=_paced_child,
                            args=(queue, args, name, pcm, reference, ends))
        child.start()
        for _ in range(args.runs):
            rows.append(queue.get(timeout=120))
            print(json.dumps(rows[-1]), flush=True)
        child.join()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["set", "paced"])
    parser.add_argument("--engines", default="sherpa,default",
                        help="sherpa, default, or left/chunk/right in ms")
    parser.add_argument("--site", default="/var/tmp/vc-spike/site")
    parser.add_argument("--models-dir", default="/var/tmp/vc-spike/models")
    parser.add_argument("--set-dir",
                        default="~/.local/share/verbal-code-dictation-set")
    parser.add_argument("--clip", default="/var/tmp/vc-bench/dictation.wav")
    parser.add_argument("--reference", default="/var/tmp/vc-bench/dictation.txt")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--shard", default="0/1", metavar="I/N",
                        help="set: only every Nth clip, so N processes can "
                             "share the work (add up the error counts)")
    args = parser.parse_args()
    names = args.engines.split(",")
    if args.mode == "paced":
        run_paced(args, names)
    else:
        for name in names:
            print(json.dumps(run_set(args, name)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
