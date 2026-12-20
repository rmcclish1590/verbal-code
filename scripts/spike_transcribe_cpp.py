#!/usr/bin/env python3
"""Spike: transcribe.cpp on the GPU through Vulkan (MCC-227, MCC-228).

Throwaway harness, not product code: nothing here is imported by the app.
It runs transcribe.cpp models through ``scripts/benchmark_cpu.py``'s own
child-process harness (same latency, CPU, GPU, memory and WER columns, same
idle gap), so the rows compare like for like with the shipping engines.

transcribe-cpp is not a dependency of Verbal Code. Install it into a
scratch directory and point ``--site`` at it; the app's venv is never
modified::

    S=/var/tmp/vc-spike
    ~/.local/share/verbal-code/venv/bin/python -m pip install --no-deps \\
        --require-hashes --only-binary=:all: --target $S/site -r $S/req.txt
    # req.txt pins transcribe-cpp==0.6.0 and transcribe-cpp-native==0.6.0
    # with their PyPI SHA-256 (see docs/transcribe-cpp-vulkan-spike.md).

GGUF files go in ``--models-dir`` as ``<variant>-Q8_0.gguf``.

Commands (run with the app venv's interpreter)::

    spike_transcribe_cpp.py env                       # versions, devices
    spike_transcribe_cpp.py bench --wav a.wav --wav b.wav \\
        --variants parakeet-tdt-0.6b-v2 --backend vulkan [--idle-gap 5] [--soak 50]
    spike_transcribe_cpp.py set --set-dir DIR --variants ...   # WER on a set
    spike_transcribe_cpp.py reliability --set-dir DIR --variants ... -n 100
    spike_transcribe_cpp.py load --variants ...       # cold/warm load, shaders
    spike_transcribe_cpp.py unload --variants ...     # what an unload frees
    spike_transcribe_cpp.py samples --wav ... --variants ...  # output form
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import platform
import random
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

_spec = importlib.util.spec_from_file_location(
    "benchmark_cpu", os.path.join(HERE, "benchmark_cpu.py"))
bench = importlib.util.module_from_spec(_spec)
# Registered by name so its dataclasses pickle into the spawned children.
sys.modules["benchmark_cpu"] = bench
_spec.loader.exec_module(bench)

ENGINE = "transcribe_cpp"
DEFAULT_SITE = "/var/tmp/vc-spike/site"
DEFAULT_MODELS = "/var/tmp/vc-spike/models"
QUANT = "Q8_0"
PCI = "0000:12:00.0"  # RX 9060 XT on the reference machine


def _use_site(site: str) -> None:
    if site and site not in sys.path:
        sys.path.insert(0, site)


def model_path(models_dir: str, variant: str) -> str:
    return os.path.join(models_dir, f"{variant}-{QUANT}.gguf")


class TranscribeCppTranscriber:
    """Just enough of TranscriberBase for the benchmark harness."""

    supports_live_streaming = False

    def __init__(self, path: str, backend: str, pnc: str = "default"):
        self.path, self.backend, self.pnc = path, backend, pnc
        self.model = self.session = None
        self.device = backend
        self.compute_type = QUANT
        self.device_info = None

    def load_model(self) -> None:
        import transcribe_cpp as tc

        device = None
        if self.backend != "cpu":
            # Pick the discrete GPU explicitly and record it, so a silent
            # fall back to the CPU (or the iGPU) can't pass as a GPU number.
            gpus = [d for d in tc.backends()
                    if d.kind == self.backend and d.device_type == "gpu"]
            if not gpus:
                raise RuntimeError(f"no {self.backend} GPU device")
            device = gpus[0]
        self.model = tc.Model(self.path, backend=self.backend, device=device)
        self.device_info = self.model.device
        if self.backend != "cpu" and self.device_info.kind != self.backend:
            raise RuntimeError(f"loaded on {self.device_info.kind}, not "
                               f"{self.backend}")
        self.session = self.model.session()

    def transcribe_batch(self, audio: np.ndarray) -> str:
        return self.session.run(np.ascontiguousarray(audio, np.float32),
                                pnc=self.pnc).text.strip()

    def unload_model(self) -> None:
        if self.session is not None:
            self.session.close()
        if self.model is not None:
            self.model.close()
        self.session = self.model = None


def _patch_harness(models_dir: str, pnc: str = "default") -> None:
    """Route the harness's engine factory and config to the adapter."""
    import verbal_code.transcriber as transcriber_module

    original_create = transcriber_module.create_transcriber
    original_config = bench.benchmark_config

    def config(engine, model, device, cpu_threads, overrides=None):
        if engine != ENGINE:
            return original_config(engine, model, device, cpu_threads, overrides)
        return {"stt": {"engine": ENGINE, "variant": model, "backend": device}}

    def create(cfg):
        stt = cfg.get("stt", {})
        if stt.get("engine") != ENGINE:
            return original_create(cfg)
        return TranscribeCppTranscriber(model_path(models_dir, stt["variant"]),
                                        stt["backend"], pnc)

    bench.benchmark_config = config
    transcriber_module.create_transcriber = create


def _child(queue, site, models_dir, pnc, kwargs) -> None:
    _use_site(site)
    from verbal_code.memstats import pin_mmap_threshold

    pin_mmap_threshold()
    _patch_harness(models_dir, pnc)
    queue.put(bench.benchmark_model(**kwargs))


def run_row(args, variant: str, backend: str, clips, runs=None, idle_gap=None,
            soak: int = 0) -> bench.ModelResult:
    """One benchmark row in a fresh process, like benchmark_cpu.run_isolated."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    kwargs = {"engine": ENGINE, "model": variant, "clips": clips,
              "runs": args.runs if runs is None else runs, "cpu_threads": None,
              "device": backend, "soak": soak,
              "idle_gap": args.idle_gap if idle_gap is None else idle_gap,
              "soak_gap": 0.0}
    proc = ctx.Process(target=_child,
                       args=(queue, args.site, args.models_dir, args.pnc, kwargs))
    proc.start()
    try:
        result = queue.get()
    except Exception as exc:  # noqa: BLE001
        result = bench.ModelResult(ENGINE, variant, device=backend,
                                   error=f"no result: {exc}")
    proc.join()
    if proc.exitcode not in (0, None) and result.error is None and not result.clips:
        result.error = f"process exited with code {proc.exitcode}"
    return result


# --- Commands -------------------------------------------------------------


def _vram_used_mib() -> float | None:
    path = f"/sys/bus/pci/devices/{PCI}/mem_info_vram_used"
    try:
        with open(path) as f:
            return int(f.read()) / bench.MiB
    except OSError:
        return None


def _sha256(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cmd_env(args) -> int:
    _use_site(args.site)
    import transcribe_cpp as tc

    print(f"transcribe-cpp {tc.__version__}, native {tc.native_version()} "
          f"({tc.native_commit()}), provider {tc.native_provider()}")
    print(f"kernel {platform.release()}, python {platform.python_version()}")
    try:
        mesa = subprocess.run(["dpkg-query", "-W", "-f", "${Version}",
                               "mesa-vulkan-drivers"], capture_output=True,
                              text=True, timeout=5).stdout
        print(f"mesa-vulkan-drivers {mesa}")
    except (OSError, subprocess.SubprocessError):
        pass
    for d in tc.backends():
        print(f"  {d.kind:7} {d.device_type:4} {d.description} pci={d.device_id} "
              f"uuid={d.device_uuid} free={d.memory_free / bench.MiB:.0f} MiB")
    print(f"VRAM used on the card now: {_vram_used_mib():.0f} MiB")
    for variant in args.variants:
        path = model_path(args.models_dir, variant)
        if os.path.exists(path):
            print(f"{os.path.basename(path)}  {os.path.getsize(path)} bytes  "
                  f"sha256 {_sha256(path)}")
            m = tc.Model(path, metadata_only=True)
            features = [f for f in ("pnc", "itn", "vocabulary", "context_prompt",
                                    "long_form") if m.supports(f)]
            print(f"  arch={m.arch} variant={m.variant} supports={features}")
            m.close()
    return 0


def _print(results, args, title=""):
    if title:
        print(f"\n{title}")
    print(f"Idle gap before each timed run: {args.idle_gap:g} s")
    print(bench.format_table(results))
    soak = bench.format_soak_table(results)
    if soak:
        print("\nMemory soak:")
        print(soak)


def _clips(args):
    clips = []
    for path in args.wav or []:
        sidecar = os.path.splitext(path)[0] + ".txt"
        ref = None
        if os.path.exists(sidecar):
            with open(sidecar) as f:
                ref = f.read().strip()
        clips.append(bench.Clip(os.path.basename(path), bench.load_wav(path), ref))
    return clips


def cmd_bench(args) -> int:
    clips = _clips(args)
    print(f"VRAM used on the card before: {_vram_used_mib():.0f} MiB")
    results = [run_row(args, v, args.backend, clips, soak=args.soak)
               for v in args.variants]
    _print(results, args)
    if args.json:
        with open(args.json, "w") as f:
            f.write(bench.results_json(results, clips, args.idle_gap) + "\n")
    return 0


def cmd_set(args) -> int:
    from verbal_code.app import load_config

    clips, missing = bench.load_set(args.set_dir, bench.load_prompts())
    pipeline = bench.TextPipeline(load_config(args.config))
    results = [run_row(args, v, args.backend, clips, runs=1, idle_gap=0.0)
               for v in args.variants]
    scores = [bench.score_set(r, clips, pipeline) for r in results]
    print(bench.format_set_report(scores, missing))
    if args.json:
        with open(args.json, "w") as f:
            f.write(bench.results_json(results, clips, 0.0, scores) + "\n")
    return 0


def mixed_clips(set_dir: str, n: int, seed: int = 227):
    """n clips of 1.5-25 s, each a run of whole set utterances (so every clip
    has a reference) with 0.3 s of silence between them."""
    prompts = bench.load_prompts()
    clips, _ = bench.load_set(set_dir, prompts)
    rng = random.Random(seed)
    gap = np.zeros(int(0.3 * bench.SAMPLE_RATE), np.float32)
    out = []
    for i in range(n):
        target = rng.uniform(1.5, 25.0)
        pieces, refs, seconds = [], [], 0.0
        while not pieces or seconds < target:
            c = rng.choice(clips)
            if pieces and seconds + c.seconds > 25.0:
                break
            pieces += [c.audio, gap]
            refs.append(c.reference)
            seconds += c.seconds + 0.3
        audio = np.concatenate(pieces[:-1])
        out.append(bench.Clip(f"mix{i:03d}", audio, " ".join(refs)))
    return out


def _reliability_child(queue, site, models_dir, variant, backend, clips) -> None:
    _use_site(site)
    import gc

    from verbal_code.memstats import pin_mmap_threshold, snapshot

    pin_mmap_threshold()
    t = TranscribeCppTranscriber(model_path(models_dir, variant), backend)
    t.load_model()
    t.transcribe_batch(clips[0].audio)
    gc.collect()
    time.sleep(0.5)
    before = snapshot()
    rows = []
    for c in clips:
        t0 = time.perf_counter()
        try:
            text, error = t.transcribe_batch(c.audio), None
        except Exception as exc:  # noqa: BLE001
            text, error = "", f"{type(exc).__name__}: {exc}"
        rows.append((c.name, round(c.seconds, 2),
                     round((time.perf_counter() - t0) * 1000), text, error))
    gc.collect()
    time.sleep(0.5)
    after = snapshot()
    queue.put({"rows": rows, "pss": (before.pss, after.pss),
               "vram": (before.vram, after.vram),
               "device": t.device_info.description})


def cmd_reliability(args) -> int:
    clips = mixed_clips(args.set_dir, args.n)
    print(f"{len(clips)} clips, {min(c.seconds for c in clips):.1f}-"
          f"{max(c.seconds for c in clips):.1f} s")
    report = {}
    for variant in args.variants:
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        proc = ctx.Process(target=_reliability_child,
                           args=(queue, args.site, args.models_dir, variant,
                                 args.backend, clips))
        proc.start()
        data = queue.get()
        proc.join()
        errors = wer_fail = 0
        err_words = ref_words = 0
        for (name, secs, ms, text, error), clip in zip(data["rows"], clips,
                                                         strict=True):
            e, n = bench.word_errors(clip.reference, text)
            err_words, ref_words = err_words + e, ref_words + n
            failed = error is not None or not text or e / max(n, 1) > 0.5
            errors += error is not None
            wer_fail += failed
            if failed:
                print(f"  FAIL {name} {secs}s {ms}ms {error or text[:80]!r}")
        pss0, pss1 = data["pss"]
        growth = bench.soak_growth(pss0, pss1)
        print(f"{variant} on {data['device']}: {wer_fail} failures "
              f"({errors} exceptions) in {len(clips)}; pooled WER "
              f"{err_words / ref_words:.1%}; PSS {pss0 / bench.MiB:.0f} -> "
              f"{pss1 / bench.MiB:.0f} MB ({growth:+.1%}); VRAM "
              f"{(data['vram'][0] or 0) / bench.MiB:.0f} -> "
              f"{(data['vram'][1] or 0) / bench.MiB:.0f} MiB")
        lat = sorted(r[2] for r in data["rows"])
        print(f"  latency median {lat[len(lat) // 2]} ms, max {lat[-1]} ms")
        report[variant] = {"failures": wer_fail, "exceptions": errors,
                           "wer": err_words / ref_words, "pss": data["pss"],
                           "vram": data["vram"], "rows": data["rows"]}
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)
    return 0


def _evict(path: str) -> None:
    """Drop a file's pages from the page cache (no root needed)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


_LOAD_SNIPPET = """
import os, sys, time
sys.path.insert(0, {site!r})
t0 = time.perf_counter()
import transcribe_cpp as tc
dev = [d for d in tc.backends() if d.kind == {backend!r} and d.device_type == 'gpu']
m = tc.Model({path!r}, backend={backend!r}, device=dev[0] if dev else None)
t1 = time.perf_counter()
s = m.session()
import numpy as np
pcm = np.zeros(16000 * 2, np.float32)
s.run(pcm)
t2 = time.perf_counter()
s.run(pcm)
t3 = time.perf_counter()
print(f"{{(t1 - t0) * 1000:.0f}} {{(t2 - t1) * 1000:.0f}} {{(t3 - t2) * 1000:.0f}}")
"""


def _load_once(args, variant, env) -> tuple[float, float, float]:
    code = _LOAD_SNIPPET.format(site=args.site, backend=args.backend,
                                path=model_path(args.models_dir, variant))
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, timeout=600)
    if out.returncode:
        raise RuntimeError(out.stderr[-500:])
    load, first, second = (float(x) for x in out.stdout.split()[-3:])
    return load, first, second


def cmd_load(args) -> int:
    """Model load (import + GGUF to VRAM) cold and warm, and the first run's
    extra cost: Vulkan pipelines compiled by Mesa into its shader cache."""
    for variant in args.variants:
        path = model_path(args.models_dir, variant)
        with tempfile.TemporaryDirectory(prefix="mesa-cache-") as cache:
            env = dict(os.environ, MESA_SHADER_CACHE_DIR=cache)
            _evict(path)
            cold = _load_once(args, variant, env)
            warm_file = _load_once(args, variant, env)
            size = sum(os.path.getsize(os.path.join(r, f))
                       for r, _, fs in os.walk(cache) for f in fs)
            print(f"{variant}:")
            print(f"  cold file, empty shader cache: load {cold[0]:.0f} ms, first "
                  f"run {cold[1]:.0f} ms, second run {cold[2]:.0f} ms")
            print(f"  warm file, shader cache from the 1st process: load "
                  f"{warm_file[0]:.0f} ms, first run {warm_file[1]:.0f} ms, "
                  f"second {warm_file[2]:.0f} ms")
            print(f"  shader cache written: {size / bench.MiB:.1f} MiB")
        # A cold file with a warm shader cache: the model read alone.
        _evict(path)
        cold_file = _load_once(args, variant, dict(os.environ))
        warm = [_load_once(args, variant, dict(os.environ)) for _ in range(3)]
        print(f"  cold file, warm shader cache (default cache): load "
              f"{cold_file[0]:.0f} ms, first run {cold_file[1]:.0f} ms")
        print(f"  warm file, warm cache, 3 runs: load "
              f"{'/'.join(f'{w[0]:.0f}' for w in warm)} ms, first run "
              f"{'/'.join(f'{w[1]:.0f}' for w in warm)} ms")
    return 0


def _unload_child(queue, site, models_dir, variant, backend, audio) -> None:
    _use_site(site)
    import gc

    from verbal_code.memstats import pin_mmap_threshold, snapshot, trim_heap

    pin_mmap_threshold()

    def settle():
        gc.collect()
        time.sleep(0.5)
        s = snapshot()
        return round((s.pss or 0) / bench.MiB), round((s.vram or 0) / bench.MiB)

    readings = {"start": settle()}
    import transcribe_cpp  # noqa: F401  (load the library: its own cost)

    readings["library imported"] = settle()
    t = TranscribeCppTranscriber(model_path(models_dir, variant), backend)
    t.load_model()
    readings["model loaded"] = settle()
    t.transcribe_batch(audio)
    readings["after a dictation"] = settle()
    t.unload_model()
    readings["after unload"] = settle()
    trim_heap()
    readings["after malloc_trim"] = settle()
    t0 = time.perf_counter()
    t.load_model()
    t1 = time.perf_counter()
    t.transcribe_batch(audio)
    t2 = time.perf_counter()
    readings["reloaded, after a dictation"] = settle()
    readings["reload ms (load, first dictation)"] = (round((t1 - t0) * 1000),
                                                     round((t2 - t1) * 1000))
    queue.put(readings)


def cmd_unload(args) -> int:
    audio = _clips(args)[0].audio
    for variant in args.variants:
        vram0 = _vram_used_mib()
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        proc = ctx.Process(target=_unload_child,
                           args=(queue, args.site, args.models_dir, variant,
                                 args.backend, audio))
        proc.start()
        readings = queue.get()
        vram_live = _vram_used_mib()
        proc.join()
        time.sleep(1)
        vram1 = _vram_used_mib()
        print(f"{variant} (process PSS MB / process VRAM MiB):")
        for k, (pss, vram) in readings.items():
            print(f"  {k:28} {pss:6} {vram:6}")
        print(f"  card VRAM used: before {vram0:.0f}, process alive at end "
              f"{vram_live:.0f}, after exit {vram1:.0f} MiB")
    return 0


def cmd_samples(args) -> int:
    """The text each variant produces for the given clips, pnc default."""
    _use_site(args.site)
    clips = _clips(args)
    for variant in args.variants:
        t = TranscribeCppTranscriber(model_path(args.models_dir, variant),
                                     args.backend, args.pnc)
        t.load_model()
        print(f"\n{variant}  (supports pnc: {t.model.supports('pnc')}, "
              f"vocabulary: {t.model.supports('vocabulary')})")
        for c in clips:
            print(f"  {c.name}: {t.transcribe_batch(c.audio)!r}")
        t.unload_model()
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("env", "bench", "set", "reliability",
                                            "load", "unload", "samples"))
    parser.add_argument("--site", default=DEFAULT_SITE)
    parser.add_argument("--models-dir", default=DEFAULT_MODELS)
    parser.add_argument("--variants", type=lambda v: v.split(","),
                        default=["parakeet-tdt-0.6b-v2"])
    parser.add_argument("--backend", default="vulkan", choices=("vulkan", "cpu"))
    parser.add_argument("--pnc", default="default", choices=("default", "on", "off"))
    parser.add_argument("--wav", action="append")
    parser.add_argument("--set-dir")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--idle-gap", type=float, default=bench.IDLE_GAP_S)
    parser.add_argument("--soak", type=int, default=0)
    parser.add_argument("-n", type=int, default=100)
    parser.add_argument("-c", "--config")
    parser.add_argument("--json")
    args = parser.parse_args(argv)
    return globals()[f"cmd_{args.command}"](args)


if __name__ == "__main__":
    sys.exit(main())
