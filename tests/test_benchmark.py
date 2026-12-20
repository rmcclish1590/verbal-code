"""scripts/benchmark_cpu.py helpers (MCC-126) — no real models."""

import importlib.util
import os
import wave

import numpy as np
import pytest

_SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "benchmark_cpu.py")
_spec = importlib.util.spec_from_file_location("benchmark_cpu", _SCRIPT)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


class TestWordErrorRate:
    def test_exact_match_ignores_case_and_punctuation(self):
        assert bench.word_error_rate("ask not what", "Ask not, what.") == 0.0

    def test_counts_substitutions_insertions_deletions(self):
        ref = "the quick brown fox"
        assert bench.word_error_rate(ref, "the quick red fox") == 0.25
        assert bench.word_error_rate(ref, "the quick brown fox jumps") == 0.25
        assert bench.word_error_rate(ref, "quick brown fox") == 0.25

    def test_keeps_apostrophes(self):
        assert bench.word_error_rate("it's here", "its here") == 0.5

    def test_empty_reference(self):
        assert bench.word_error_rate("", "") == 0.0
        assert bench.word_error_rate("", "noise") == 1.0


def _write_wav(path, samples: np.ndarray, rate: int, channels: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.astype("<i2").tobytes())


class TestLoadWav:
    def test_16k_mono_round_trips(self, tmp_path):
        pcm = (np.sin(np.linspace(0, 100, 16000)) * 16000).astype(np.int16)
        _write_wav(tmp_path / "a.wav", pcm, 16000, 1)
        audio = bench.load_wav(str(tmp_path / "a.wav"))
        assert audio.dtype == np.float32 and len(audio) == 16000
        assert np.allclose(audio, pcm / 32768.0, atol=1e-6)

    def test_stereo_48k_becomes_mono_16k(self, tmp_path):
        frames = 48000  # 1 second
        left = np.full(frames, 8192, dtype=np.int16)
        right = np.zeros(frames, dtype=np.int16)
        interleaved = np.column_stack([left, right]).ravel()
        _write_wav(tmp_path / "s.wav", interleaved, 48000, 2)
        audio = bench.load_wav(str(tmp_path / "s.wav"))
        assert len(audio) == 16000
        assert np.allclose(audio, 0.125, atol=1e-6)  # (0.25 + 0) / 2


class _FakeBatch:
    supports_live_streaming = False

    def __init__(self):
        self.batch_calls = 0

    def load_model(self):
        pass

    def transcribe_batch(self, audio):
        self.batch_calls += 1
        return "The quick brown fox."


class _FakeLive:
    supports_live_streaming = True

    def __init__(self):
        self.chunks = 0
        self.finalizes = 0
        self._pass_chunks = 0

    def load_model(self):
        pass

    def reset(self):
        self._pass_chunks = 0

    def transcribe_stream(self, chunk):
        self.chunks += 1
        self._pass_chunks += 1
        if self._pass_chunks == 3:  # an endpoint mid-pass
            yield "the quick"

    def stream_finalize(self):
        self.finalizes += 1
        return "brown fox"


def _clip(seconds=1.0, reference="the quick brown fox"):
    return bench.Clip("c", np.zeros(int(16000 * seconds), np.float32), reference)


@pytest.fixture(autouse=True)
def _no_settle(monkeypatch):
    monkeypatch.setattr(bench, "SETTLE_S", 0)
    # Only explicit readings: a background sample would consume scripted
    # snapshot values at an arbitrary point.
    monkeypatch.setattr(bench, "SAMPLE_INTERVAL_S", 3600)


@pytest.fixture
def fake_engine(monkeypatch):
    import verbal_code.transcriber as transcriber_module

    made = []

    def factory(engine_cls):
        def create(config):
            made.append(engine_cls())
            return made[-1]

        monkeypatch.setattr(transcriber_module, "create_transcriber", create)
        return made

    return factory


class TestBenchmarkModel:
    def test_batch_engine_times_transcribe_batch(self, fake_engine):
        made = fake_engine(_FakeBatch)
        result = bench.benchmark_model("parakeet", "m", [_clip()], 2, None)

        assert result.error is None and not result.live
        assert made[0].batch_calls == 3  # warm-up + 2 timed runs
        (clip,) = result.clips
        assert clip.wer == 0.0
        assert clip.latency_ms >= 0 and clip.rtf >= 0
        assert result.peak_rss_mb > 0

    def test_live_engine_streams_chunks_and_times_finalize(self, fake_engine):
        made = fake_engine(_FakeLive)
        result = bench.benchmark_model("sherpa", "m", [_clip(seconds=0.5)], 2, None)

        assert result.live and result.error is None
        chunks_per_pass = -(-8000 // bench.CHUNK_SAMPLES)  # ceil
        assert made[0].finalizes == 3  # warm-up + 2 timed passes
        assert made[0].chunks == 3 * chunks_per_pass
        assert result.clips[0].text == "the quick brown fox"

    def test_failure_is_reported_not_raised(self, fake_engine):
        class _Broken(_FakeBatch):
            def load_model(self):
                raise RuntimeError("model download failed\nlong traceback")

        fake_engine(_Broken)
        result = bench.benchmark_model("whisper", "m", [_clip()], 1, None)
        assert result.error == "RuntimeError: model download failed"
        assert result.clips == []


class TestPlanAndReport:
    def test_missing_engines_are_skipped_with_a_reason(self, monkeypatch):
        import verbal_code.transcriber as transcriber_module

        monkeypatch.setattr(
            transcriber_module, "installed_engines", lambda: ["parakeet"]
        )
        plan, skipped = bench._model_plan("parakeet,vosk,bogus", None)

        assert plan == [
            ("parakeet", m, "cpu")
            for m in transcriber_module.AVAILABLE_MODELS["parakeet"]
        ]
        reasons = {(r.engine, r.error) for r in skipped}
        assert ("vosk", "not installed") in reasons
        assert ("bogus", "unknown engine") in reasons

    def test_table_shows_results_and_skips(self):
        ok = bench.ModelResult("parakeet", "v2", load_s=1.5, peak_rss_mb=900)
        ok.clips.append(bench.ClipResult("five.wav", 120.4, 0.024, "Hi.", 0.0))
        skipped = bench.ModelResult("vosk", "small", error="not installed")

        table = bench.format_table([ok, skipped])

        assert "parakeet" in table and "120" in table and "0.0%" in table
        assert "SKIPPED: not installed" in table


class _Snap:
    """A memstats.MemorySnapshot stand-in with scripted values."""

    def __init__(self, pss, vram):
        self.pss, self.vram = pss, vram


def _scripted(values):
    """snapshot() that returns the given (pss, vram) MiB pairs, then repeats
    the last one."""
    it = iter(values)
    last = [None]

    def snapshot():
        last[0] = next(it, last[0])
        pss, vram = last[0]
        return _Snap(pss * bench.MiB, None if vram is None else vram * bench.MiB)

    return snapshot


class _FakeWhisper(_FakeBatch):
    def __init__(self, device="cuda", reason=None):
        super().__init__()
        self.device, self.compute_type = "auto", "auto"
        self._ran_on, self.fallback_reason = device, reason

    def load_model(self):
        self.device = self._ran_on
        self.compute_type = "float16" if self._ran_on == "cuda" else "int8"


class TestMemoryColumns:
    """GPU mode, host PSS and VRAM (MCC-207)."""

    def test_sampler_keeps_peaks(self):
        sampler = bench.MemorySampler(_scripted([(100, 0), (900, 2000), (300, 1500)]),
                                      interval=3600)
        for _ in range(3):
            sampler.sample()
        assert sampler.peak_pss == 900 * bench.MiB
        assert sampler.peak_vram == 2000 * bench.MiB

    def test_sampler_tolerates_unknown_values(self):
        sampler = bench.MemorySampler(lambda: _Snap(None, None), interval=3600)
        with sampler:
            pass
        assert sampler.peak_pss is None and sampler.peak_vram is None

    def test_idle_and_peak_memory_are_recorded(self, monkeypatch):
        import verbal_code.transcriber as transcriber_module

        monkeypatch.setattr(transcriber_module, "create_transcriber",
                            lambda config: _FakeWhisper())
        # Sampler start, idle reading after load, then the timed runs and
        # the after-use reading (and the final sample) see the last value.
        snap = _scripted([(200, 0), (450, 2300), (700, 2600)])
        result = bench.benchmark_model("whisper", "large-v3-turbo", [_clip()], 1,
                                       None, device="cuda", snapshot=snap)
        assert result.error is None
        assert (result.device, result.compute_type) == ("cuda", "float16")
        assert result.idle_pss_mb == 450 and result.idle_vram_mb == 2300
        assert result.peak_pss_mb == 700 and result.peak_vram_mb == 2600
        assert result.used_pss_mb == 700 and result.used_vram_mb == 2600

    def test_gpu_row_that_fell_back_is_skipped(self, monkeypatch):
        import verbal_code.transcriber as transcriber_module

        monkeypatch.setattr(
            transcriber_module, "create_transcriber",
            lambda config: _FakeWhisper(device="cpu", reason="not enough free VRAM"))
        result = bench.benchmark_model("whisper", "m", [_clip()], 1, None,
                                       device="cuda",
                                       snapshot=lambda: _Snap(1, None))
        assert result.error == ("RuntimeError: fell back to the CPU "
                                "(not enough free VRAM)")
        assert result.clips == []

    def test_whisper_config_carries_the_device(self):
        cfg = bench.benchmark_config("whisper", "distil-small.en", "cuda", 2)
        assert cfg["stt"]["whisper"] == {"model": "distil-small.en",
                                         "device": "cuda", "compute_type": "auto"}
        assert cfg["stt"]["cpu_threads"] == 2
        cfg = bench.benchmark_config("parakeet", "nemo-parakeet-tdt-0.6b-v2", "cpu",
                                     None)
        assert "whisper" not in cfg["stt"]

    def test_plan_runs_only_whisper_on_the_gpu(self, monkeypatch):
        import verbal_code.transcriber as transcriber_module

        monkeypatch.setattr(transcriber_module, "installed_engines",
                            lambda: ["parakeet", "whisper"])
        plan, skipped = bench._model_plan(
            "parakeet,whisper", "nemo-parakeet-tdt-0.6b-v2,distil-small.en",
            ("cpu", "cuda"), gpu_check=lambda: (True, ""))
        assert plan == [
            ("parakeet", "nemo-parakeet-tdt-0.6b-v2", "cpu"),
            ("whisper", "distil-small.en", "cpu"),
            ("whisper", "distil-small.en", "cuda"),
        ]
        assert skipped == []

        plan, _ = bench._model_plan(
            "parakeet,whisper", "nemo-parakeet-tdt-0.6b-v2,distil-small.en",
            ("cuda",), gpu_check=lambda: (True, ""))
        assert plan == [("whisper", "distil-small.en", "cuda")]

    def test_transcribe_cpp_is_one_vulkan_row_whatever_the_devices(
            self, monkeypatch):
        import verbal_code.transcriber as transcriber_module

        monkeypatch.setattr(transcriber_module, "installed_engines",
                            lambda: ["transcribe_cpp"])
        for devices in (("cpu",), ("cpu", "cuda"), ("cuda",)):
            plan, skipped = bench._model_plan(
                "transcribe_cpp", None, devices, gpu_check=lambda: (True, ""))
            assert plan == [("transcribe_cpp", "parakeet-tdt-0.6b-v2", "vulkan")]
            assert skipped == []

    def test_no_gpu_skips_gpu_rows_with_the_reason(self, monkeypatch):
        import verbal_code.transcriber as transcriber_module

        monkeypatch.setattr(transcriber_module, "installed_engines",
                            lambda: ["whisper"])
        plan, skipped = bench._model_plan(
            "whisper", "distil-small.en", ("cpu", "cuda"),
            gpu_check=lambda: (False, "no usable GPU (no GPU found)"))
        assert plan == [("whisper", "distil-small.en", "cpu")]
        assert [(r.device, r.error) for r in skipped] == [
            ("cuda", "no usable GPU (no GPU found)")]

    def test_cpu_only_run_never_probes_the_gpu(self, monkeypatch):
        import verbal_code.transcriber as transcriber_module

        monkeypatch.setattr(transcriber_module, "installed_engines",
                            lambda: ["whisper"])

        def boom():
            raise AssertionError("GPU probed on a CPU-only run")

        plan, _ = bench._model_plan("whisper", "distil-small.en", gpu_check=boom)
        assert plan == [("whisper", "distil-small.en", "cpu")]

    def test_device_option_parsing(self):
        assert bench._devices("cpu") == ("cpu",)
        assert bench._devices("cpu, cuda,cpu") == ("cpu", "cuda")
        with pytest.raises(bench.argparse.ArgumentTypeError):
            bench._devices("rocm")
        with pytest.raises(bench.argparse.ArgumentTypeError):
            bench._devices(",")

    def test_table_and_json_carry_the_memory_columns(self):
        r = bench.ModelResult("whisper", "large-v3-turbo", device="cuda",
                              compute_type="float16", load_s=1.8, peak_rss_mb=340,
                              peak_pss_mb=320, idle_pss_mb=301, idle_vram_mb=2287,
                              used_pss_mb=1018, peak_vram_mb=2400)
        r.clips.append(bench.ClipResult("five.wav", 210, 0.04, "Hi.", None))
        gpu_skip = bench.ModelResult("whisper", "distil-small.en", device="cuda",
                                     error="no usable GPU")
        table = bench.format_table([r, gpu_skip])
        header = table.splitlines()[0]
        for column in ("peak PSS MB", "idle PSS MB", "used PSS MB", "peak VRAM MB",
                       "device"):
            assert column in header
        assert "cuda float16" in table and "2400" in table and "301" in table
        assert "1018" in table
        assert "SKIPPED: no usable GPU" in table

        data = bench.json.loads(bench.results_json([r], [_clip()]))
        row = data["results"][0]
        assert row["peak_vram_mb"] == 2400 and row["idle_pss_mb"] == 301
        assert data["clips"] == [{"name": "c", "seconds": 1.0}]


class TestSoak:
    """--soak N: memory growth over repeated dictations (MCC-209)."""

    def test_batch_soak_records_before_and_after(self, monkeypatch):
        import verbal_code.transcriber as transcriber_module

        made = []
        monkeypatch.setattr(transcriber_module, "create_transcriber",
                            lambda c: made.append(_FakeBatch()) or made[-1])
        # Memory follows the work done, not the call order: the sampler
        # thread reads it at arbitrary times.
        def snap():
            done = made[0].batch_calls if made else 0
            return _Snap((306 if done >= 54 else 300) * bench.MiB, 0)

        result = bench.benchmark_model("parakeet", "m", [_clip(), _clip()], 1, None,
                                       snapshot=snap, soak=50)
        assert result.error is None and result.soak_runs == 50
        assert made[0].batch_calls == 2 * 2 + 50  # warm-up+run per clip, soak
        assert (result.soak_before_pss_mb, result.soak_after_pss_mb) == (300, 306)
        assert bench.soak_growth(300, 306) == pytest.approx(0.02)

    def test_live_soak_streams_every_dictation(self, fake_engine):
        made = fake_engine(_FakeLive)
        result = bench.benchmark_model("sherpa", "m", [_clip(0.25)], 1, None,
                                       snapshot=lambda: _Snap(1, None), soak=5)
        assert result.error is None and result.soak_runs == 5
        assert made[0].finalizes == 2 + 5  # warm-up + 1 timed + 5 soak

    def test_soak_table_flags_growth_over_5_percent(self):
        ok = bench.ModelResult("sherpa", "kroko", soak_runs=50,
                               soak_before_pss_mb=180, soak_after_pss_mb=182)
        leaky = bench.ModelResult("parakeet", "v2", soak_runs=50,
                                  soak_before_pss_mb=1000, soak_after_pss_mb=1100)
        table = bench.format_soak_table([ok, leaky,
                                         bench.ModelResult("x", "y", error="no")])
        assert "+1.1%" in table and "+10.0%  OVER 5%" in table
        assert "x" not in table.split()
        assert bench.format_soak_table([bench.ModelResult("a", "b")]) == ""

    def test_growth_is_unknown_without_a_baseline(self):
        assert bench.soak_growth(None, 5) is None
        assert bench.soak_growth(0, 5) is None


def _counter(values):
    """A probe returning the given values in turn, then the last one."""
    it = iter(values)
    last = [None]

    def probe(*_args):
        last[0] = next(it, last[0])
        return last[0]

    return probe


class TestUsage:
    """CPU seconds and GPU busy time per dictation (MCC-224)."""

    def test_process_counters_give_cpu_and_gpu_deltas(self):
        meter = bench.UsageMeter(cpu=_counter([10.0, 10.75]),
                                 engine_ns=_counter([5_000_000, 5_000_000, 9_000_000]),
                                 devices=lambda: [], busy=lambda pdev: None)
        assert meter.select_source() == "process"
        value, cpu_s, gpu_ms = meter.measure(lambda: "text")
        assert value == "text"
        assert cpu_s == pytest.approx(0.75) and gpu_ms == pytest.approx(4.0)

    def test_cpu_only_engine_reads_zero_gpu_time(self):
        meter = bench.UsageMeter(cpu=_counter([1.0, 1.5]), engine_ns=lambda: 0,
                                 devices=lambda: [], busy=lambda pdev: None)
        meter.select_source()
        assert meter.measure(lambda: None)[2] == 0

    def test_rocm_process_integrates_device_busy_above_idle(self, monkeypatch):
        clock = [0.0]
        monkeypatch.setattr(bench.time, "perf_counter", lambda: clock[0])
        monkeypatch.setattr(bench.time, "sleep", lambda s: None)
        # select_source's own probe read, the idle reads, then 52% busy.
        reads = iter([2] + [2] * bench.DEVICE_BASELINE_READS + [52])

        def busy(pdev):
            assert pdev == "0000:12:00.0"
            return next(reads, 52)

        meter = bench.UsageMeter(cpu=lambda: 1.0, engine_ns=lambda: None,
                                 devices=lambda: ["0000:12:00.0"], busy=busy,
                                 interval=3600)
        assert meter.select_source() == "device"

        def work():
            clock[0] += 0.4  # 400 ms at 50% above the 2% idle level
            return "ok"

        assert meter.measure(work) == ("ok", 0.0, pytest.approx(200.0))

    def test_unreadable_gpu_is_unread_and_the_run_completes(self, fake_engine):
        fake_engine(_FakeBatch)
        meter = bench.UsageMeter(cpu=lambda: None, engine_ns=lambda: None,
                                 devices=lambda: [], busy=lambda pdev: None)
        result = bench.benchmark_model("parakeet", "m", [_clip()], 2, None,
                                       snapshot=lambda: _Snap(1, None), meter=meter)
        assert result.error is None and result.gpu_busy_source is None
        assert (result.clips[0].cpu_s, result.clips[0].gpu_ms) == (None, None)
        row = bench.format_table([result]).splitlines()[2]
        assert row.count("unread") == 2

    def test_meter_reads_stay_outside_the_latency(self, monkeypatch):
        import verbal_code.transcriber as transcriber_module

        clock = [0.0]
        monkeypatch.setattr(bench.time, "perf_counter", lambda: clock[0])

        class Slow(_FakeBatch):
            def transcribe_batch(self, audio):
                clock[0] += 0.25
                return super().transcribe_batch(audio)

        monkeypatch.setattr(transcriber_module, "create_transcriber",
                            lambda config: Slow())

        def slow_cpu_probe():
            clock[0] += 1.0  # a meter read that takes a whole second
            return clock[0]

        meter = bench.UsageMeter(cpu=slow_cpu_probe, engine_ns=lambda: 0,
                                 devices=lambda: [], busy=lambda pdev: None)
        result = bench.benchmark_model("parakeet", "m", [_clip()], 3, None,
                                       snapshot=lambda: _Snap(1, None), meter=meter)
        assert result.error is None
        assert result.clips[0].latency_ms == pytest.approx(250)
        assert result.clips[0].cpu_s == pytest.approx(1.25)  # probe + call

    def test_live_usage_covers_the_whole_dictation(self, fake_engine):
        fake_engine(_FakeLive)
        windows = []

        class Meter(bench.UsageMeter):
            def measure(self, fn):
                windows.append(fn)
                return fn(), 0.5, 0.0

        meter = Meter(cpu=lambda: 0.0, engine_ns=lambda: 0, devices=lambda: [],
                      busy=lambda pdev: None)
        result = bench.benchmark_model("sherpa", "m", [_clip(0.25)], 2, None,
                                       snapshot=lambda: _Snap(1, None), meter=meter)
        assert result.error is None and len(windows) == 3  # warm-up + 2 runs
        assert (result.clips[0].cpu_s, result.clips[0].gpu_ms) == (0.5, 0.0)

    def test_table_and_json_carry_cpu_and_gpu(self):
        cpu = bench.ModelResult("parakeet", "v2", gpu_busy_source="process")
        cpu.clips.append(bench.ClipResult("a.wav", 173, 0.05, "Hi.", None, 1.234, 0.0))
        rocm = bench.ModelResult("whisper", "turbo", device="cuda",
                                 gpu_busy_source="device")
        rocm.clips.append(bench.ClipResult("a.wav", 395, 0.1, "Hi.", None, 1.33, 361))
        table = bench.format_table([cpu, rocm])
        header, _rule, cpu_row, rocm_row = table.splitlines()[:4]
        assert "CPU s" in header and "GPU ms" in header
        assert "1.23" in cpu_row and " 0 " in cpu_row  # 0, not blank
        assert "361*" in rocm_row
        assert bench.DEVICE_BUSY_NOTE in table
        assert bench.DEVICE_BUSY_NOTE not in bench.format_table([cpu])

        row = bench.json.loads(bench.results_json([rocm], [_clip()]))["results"][0]
        assert row["gpu_busy_source"] == "device"
        assert (row["clips"][0]["cpu_s"], row["clips"][0]["gpu_ms"]) == (1.33, 361)


class TestAppIdleCpu:
    def test_percent_of_one_core(self, monkeypatch):
        clock = [100.0]
        monkeypatch.setattr(bench.time, "monotonic", lambda: clock[0])

        def sleep(seconds):
            clock[0] += seconds

        cpu = _counter([20.0, 20.3])
        assert bench.app_idle_cpu(60, find=lambda: [77, 99], cpu=cpu,
                                  sleep=sleep) == (77, pytest.approx(0.5))

    def test_no_app_or_unreadable(self):
        assert bench.app_idle_cpu(60, find=lambda: [], cpu=lambda p: 1.0,
                                  sleep=lambda s: None) is None
        assert bench.app_idle_cpu(0.01, find=lambda: [5], cpu=lambda p: None,
                                  sleep=lambda s: None) is None

    def test_cli_runs_without_clips(self, monkeypatch, capsys):
        monkeypatch.setattr(bench, "app_idle_cpu", lambda s: (42, 0.25))
        assert bench.main(["--app-idle-cpu", "5"]) == 0
        assert "App pid 42: 0.25% of one core over 5 s" in capsys.readouterr().out
        monkeypatch.setattr(bench, "app_idle_cpu", lambda s: None)
        assert bench.main(["--app-idle-cpu"]) == 1


class TestIdleGap:
    """--idle-gap: an idle pause before every timed run (MCC-225)."""

    def test_option_parsing(self):
        assert bench._seconds("5") == 5.0 and bench._seconds("0") == 0.0
        assert bench._seconds("2.5") == 2.5
        for bad in ("-1", "soon", "nan", "inf"):
            with pytest.raises(bench.argparse.ArgumentTypeError):
                bench._seconds(bad)

    @staticmethod
    def _events(monkeypatch):
        """A fake clock: sleep advances it and logs, so the test sees the
        order of gaps and measured windows."""
        log, clock = [], [0.0]
        monkeypatch.setattr(bench.time, "perf_counter", lambda: clock[0])

        def sleep(seconds):
            log.append(("sleep", seconds))
            clock[0] += seconds

        monkeypatch.setattr(bench.time, "sleep", sleep)
        return log, clock

    def _meter(self, log, clock):
        def cpu():
            return clock[0]

        class Meter(bench.UsageMeter):
            def measure(self, fn):
                log.append("window")
                return super().measure(fn)

        return Meter(cpu=cpu, engine_ns=lambda: 0, devices=lambda: [],
                     busy=lambda pdev: None)

    def test_batch_gap_precedes_each_timed_run_outside_the_window(self, monkeypatch):
        import verbal_code.transcriber as transcriber_module

        log, clock = self._events(monkeypatch)

        class Engine(_FakeBatch):
            def transcribe_batch(self, audio):
                clock[0] += 0.2
                log.append("transcribe")
                return super().transcribe_batch(audio)

        monkeypatch.setattr(transcriber_module, "create_transcriber",
                            lambda config: Engine())
        result = bench.benchmark_model("parakeet", "m", [_clip()], 2, None,
                                       snapshot=lambda: _Snap(1, None),
                                       meter=self._meter(log, clock), idle_gap=5)
        assert result.error is None
        runs = [e for e in log if e != ("sleep", 0)]
        # warm-up, then per timed run: gap, window, transcribe.
        assert runs == ["transcribe",
                        ("sleep", 5), "window", "transcribe",
                        ("sleep", 5), "window", "transcribe"]
        clip = result.clips[0]
        assert clip.latency_ms == pytest.approx(200)
        assert clip.cpu_s == pytest.approx(0.2)  # the gap isn't CPU time

    def test_live_gap_skips_the_warm_up(self, monkeypatch, fake_engine):
        log, clock = self._events(monkeypatch)
        fake_engine(_FakeLive)
        bench.benchmark_model("sherpa", "m", [_clip(0.25)], 2, None,
                              snapshot=lambda: _Snap(1, None),
                              meter=self._meter(log, clock), idle_gap=3)
        runs = [e for e in log if e != ("sleep", 0)]
        assert runs == ["window", ("sleep", 3), "window", ("sleep", 3), "window"]

    def test_soak_keeps_its_cadence_unless_asked(self, monkeypatch, fake_engine):
        log, _clock = self._events(monkeypatch)
        fake_engine(_FakeBatch)
        bench.benchmark_model("parakeet", "m", [_clip()], 1, None,
                              snapshot=lambda: _Snap(1, None), soak=4, idle_gap=5)
        assert log.count(("sleep", 5)) == 1  # the one timed run
        log.clear()
        bench.benchmark_model("parakeet", "m", [_clip()], 1, None,
                              snapshot=lambda: _Snap(1, None), soak=4, idle_gap=5,
                              soak_gap=5)
        assert log.count(("sleep", 5)) == 1 + 4

    def test_cli_default_header_and_json(self, monkeypatch, tmp_path, capsys):
        calls = []

        def run(engine, model, clips, runs, threads, device, soak, overrides,
                idle_gap, soak_gap):
            calls.append((idle_gap, soak_gap))
            return bench.ModelResult(engine, model, error="stub")

        monkeypatch.setattr(bench, "run_isolated", run)
        monkeypatch.setattr(bench, "_model_plan",
                            lambda *a, **k: ([("parakeet", "v2", "cpu")], []))
        wav = tmp_path / "a.wav"
        _write_wav(wav, np.zeros(1600, np.int16), 16000, 1)
        out = tmp_path / "r.json"
        bench.main(["--wav", str(wav), "--json", str(out)])
        assert calls[-1] == (5.0, 0.0)
        assert "Idle gap before each timed run: 5 s" in capsys.readouterr().out
        assert bench.json.loads(out.read_text())["idle_gap_s"] == 5.0

        bench.main(["--wav", str(wav), "--idle-gap", "0", "--soak", "3"])
        assert calls[-1] == (0.0, 0.0)
        bench.main(["--wav", str(wav), "--idle-gap", "2", "--soak", "3"])
        assert calls[-1] == (2.0, 2.0)


class TestDictationSet:
    """The personal dictation set (MCC-226). Synthetic audio only."""

    def test_committed_prompts(self):
        prompts = bench.load_prompts()
        assert len(prompts) == 50
        assert len({p.id for p in prompts}) == 50
        assert {p.category for p in prompts} >= {"code", "prose", "punctuation",
                                                  "dictionary", "address"}
        for p in prompts:
            # Spoken forms only: nothing to read that isn't a word.
            assert "@" not in p.say and "." not in p.say, p.id
        addresses = [p.expect for p in prompts if p.category == "address"]
        assert all("example." in a or "python.org" in a or "github.com" in a
                   for a in addresses)

    def test_prompts_type_their_expected_text(self, tmp_path):
        """Each spoken form, transcribed perfectly, types exactly what the
        prompt expects through the app's own processing."""
        pipeline = bench.TextPipeline(
            {"dictionary": {"path": str(tmp_path / "none.json")}})
        for p in bench.load_prompts():
            assert pipeline(p.say) == p.expect, p.id

    def test_pipeline_runs_dictionary_before_addresses(self, tmp_path):
        import json

        path = tmp_path / "dictionary.json"
        path.write_text(json.dumps({"entries": [{"term": "Kokoro",
                                                 "variants": ["cocoa row"]}]}))
        before = path.read_text()
        pipeline = bench.TextPipeline({"dictionary": {"path": str(path)}})
        assert pipeline("try cocoa row period") == "Try Kokoro."
        assert pipeline("mail bo at example dot com") == "Mail bo@example.com"
        assert path.read_text() == before  # read only
        off = bench.TextPipeline({"dictionary": {"path": str(path),
                                                 "enabled": False},
                                  "injection": {"punctuation_commands": False}})
        assert off("try cocoa row period") == "Try cocoa row period"

    def test_numbers_compare_as_words(self):
        assert bench.number_words(30) == ["thirty"]
        assert bench.number_words(1250) == ["one", "thousand", "two", "hundred",
                                            "fifty"]
        assert bench.number_words(7) == ["seven"]
        assert bench.word_errors("after thirty seconds", "after 30 seconds",
                                 spell_numbers=True) == (0, 3)
        assert bench.word_errors("after thirty seconds",
                                 "after 30 seconds") == (1, 3)

    def test_word_errors_pool(self):
        assert bench.word_errors("the quick brown fox", "the quick fox") == (1, 4)
        assert bench.word_errors("", "noise words") == (2, 0)
        assert bench.word_error_rate("", "noise") == 1.0

    def _prompts(self, n=3):
        return [bench.Prompt(f"{i:02d}", "prose", f"say {i}", f"Say {i}.")
                for i in range(1, n + 1)]

    @staticmethod
    def _audio(seconds=1.0):
        return np.full(int(16000 * seconds), 0.2, np.float32)

    def test_record_redo_play_and_resume(self, tmp_path):
        answers = iter([
            "", "", "r",          # 01: start, stop, redo
            "", "", "p", "",      # 01 again: start, stop, play, keep
            "", "", "q",          # 02: start, stop, quit without keeping
        ])
        takes, played = [], []

        def record(wait):
            wait()
            takes.append(self._audio(1 + len(takes)))
            return takes[-1]

        out = []
        saved = bench.record_set(str(tmp_path), self._prompts(), record,
                                 ask=lambda _q: next(answers),
                                 play=played.append, out=out.append)
        assert saved == 1 and len(takes) == 3 and len(played) == 1
        assert sorted(os.listdir(tmp_path)) == ["01.txt", "01.wav"]
        assert len(bench.load_wav(str(tmp_path / "01.wav"))) == 32000  # 2nd take
        assert (tmp_path / "01.txt").read_text() == "say 1\n"

        # Resume: 01 is skipped, 02 and 03 are recorded.
        answers = iter(["", "", ""] * 2)
        saved = bench.record_set(str(tmp_path), self._prompts(), record,
                                 ask=lambda _q: next(answers), out=out.append)
        assert saved == 2
        assert {f for f in os.listdir(tmp_path) if f.endswith(".wav")} == {
            "01.wav", "02.wav", "03.wav"}
        assert any("1 of 3 prompts already recorded" in o for o in out)

    def test_stop_before_recording_keeps_nothing(self, tmp_path):
        saved = bench.record_set(str(tmp_path), self._prompts(), lambda w: None,
                                 ask=lambda _q: "q", out=lambda *_: None)
        assert saved == 0 and os.listdir(tmp_path) == []

    def test_take_warnings(self):
        assert "half a second" in bench._take_warning(self._audio(0.2))
        assert "silent" in bench._take_warning(np.zeros(16000, np.float32))
        assert "clipped" in bench._take_warning(np.ones(16000, np.float32))
        assert bench._take_warning(self._audio()) is None

    def test_load_set_skips_missing_recordings(self, tmp_path):
        prompts = self._prompts()
        bench.write_wav(str(tmp_path / "02.wav"), self._audio())
        clips, missing = bench.load_set(str(tmp_path), prompts)
        assert missing == 2 and [c.name for c in clips] == ["02"]
        assert (clips[0].reference, clips[0].expect) == ("say 2", "Say 2.")

    def test_score_and_report(self, tmp_path):
        clips = [bench.Clip("01", np.zeros(16000, np.float32),
                            "send it period", "Send it."),
                 bench.Clip("02", np.zeros(16000, np.float32),
                            "jane dot doe at example dot com",
                            "jane.doe@example.com")]
        result = bench.ModelResult("parakeet", "v2")
        result.clips = [bench.ClipResult("01", 1, 0.1, "Send it.", None),
                        bench.ClipResult("02", 1, 0.1, "Jane doe at example.com",
                                         None)]
        pipeline = bench.TextPipeline(
            {"dictionary": {"path": str(tmp_path / "none.json")}})
        score = bench.score_set(result, clips, pipeline)
        assert score.utterances == 2
        # raw: "period" missing (1/3); "dot", "dot" missing... pooled over 10.
        assert score.raw_wer == pytest.approx((1 + 2) / 10)
        # The address pass typed "Jane doe@example.com": the same words as
        # the reference, so WER is 0, but the address is wrong.
        assert score.processed_wer == 0.0
        assert [m.id for m in score.misses] == ["02"]
        assert bench._addresses("Mail jane.doe@example.com, see "
                                "docs.python.org/3/library. Done.") == [
            "jane.doe@example.com", "docs.python.org/3/library"]

        skipped = bench.score_set(bench.ModelResult("whisper", "t", error="boom"),
                                  clips, pipeline)
        report = bench.format_set_report([score, skipped], missing=48)
        assert "30.0%" in report and "SKIPPED: boom" in report
        assert "48 prompts have no recording yet" in report
        assert "expected: 'jane.doe@example.com'" in report
        data = bench.json.loads(bench.results_json([result], clips, 0.0, [score]))
        assert data["set_scores"][0]["misses"][0]["id"] == "02"

    def test_cli_set_dir(self, monkeypatch, tmp_path, capsys):
        calls = []

        def run(engine, model, clips, runs, threads, device, soak, overrides,
                idle_gap, soak_gap):
            calls.append((runs, idle_gap, [c.name for c in clips]))
            r = bench.ModelResult(engine, model)
            r.clips = [bench.ClipResult(c.name, 1, 0.1, c.reference, None)
                       for c in clips]
            return r

        monkeypatch.setattr(bench, "run_isolated", run)
        monkeypatch.setattr(bench, "_model_plan",
                            lambda *a, **k: ([("parakeet", "v2", "cpu")], []))
        cfg = tmp_path / "config.yaml"
        cfg.write_text(f"dictionary:\n  path: {tmp_path / 'none.json'}\n")
        bench.write_wav(str(tmp_path / "01.wav"), self._audio())
        assert bench.main(["--set-dir", str(tmp_path), "-c", str(cfg)]) == 0
        assert calls == [(1, 0.0, ["01"])]
        out = capsys.readouterr().out
        assert "0.0%" in out and "49 prompts have no recording yet" in out

        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(SystemExit):
            bench.main(["--set-dir", str(empty)])


class TestSwitchSoak:
    """--switch-soak N (MCC-241): unload, load, one dictation, N times."""

    class _Model:
        def __init__(self, config, log):
            self.engine, self.log = config["stt"]["engine"], log

        def load_model(self):
            self.log.append(f"load {self.engine}")

        def transcribe_batch(self, audio):
            self.log.append(f"run {self.engine}")
            return ""

        def unload_model(self):
            self.log.append(f"unload {self.engine}")

    def _run(self, pss_after, vram_after=6):
        log: list[str] = []

        def snap():
            # Memory follows the work done: the sampler reads at any time.
            done = sum(entry.startswith("unload") for entry in log)
            if done < 2 + 4:
                return _Snap(138 * bench.MiB, 6 * bench.MiB)
            return _Snap(pss_after * bench.MiB, vram_after * bench.MiB)

        result = bench.switch_soak(bench.DEFAULT_SWITCH_PAIR, 4, _clip(), None,
                                   snapshot=snap,
                                   create=lambda c: self._Model(c, log))
        return result, log

    def test_alternates_and_unloads_before_each_load(self):
        result, log = self._run(140)
        engines = [entry.split()[1] for entry in log if entry.startswith("load")]
        assert engines == ["transcribe_cpp", "parakeet"] * 3  # warm + 4
        assert all(log[i].startswith("unload") for i in range(2, len(log), 3))
        assert result.switches == 4 and result.passed()
        assert "pass" in bench.format_switch_soak(result)

    def test_fails_on_growth_or_vram_left_behind(self):
        assert not self._run(150)[0].passed()  # +8.7%
        assert not self._run(140, vram_after=700)[0].passed()
        assert "FAIL" in bench.format_switch_soak(self._run(150)[0])


class TestFromReleased:
    """--from-released (MCC-237): reload while the clip plays."""

    def test_unloads_reloads_during_speech_and_compares_with_warm(
            self, monkeypatch):
        import verbal_code.transcriber as transcriber_module

        events: list[str] = []

        class Slow(_FakeBatch):
            def load_model(self):
                events.append("load")
                bench.time.sleep(0.05)

            def unload_model(self):
                events.append("unload")

            def transcribe_batch(self, audio):
                events.append("run")
                return super().transcribe_batch(audio)

        monkeypatch.setattr(transcriber_module, "create_transcriber",
                            lambda c: Slow())
        sleeps = []
        real_sleep = bench.time.sleep
        monkeypatch.setattr(bench.time, "sleep",
                            lambda s: sleeps.append(s) or real_sleep(min(s, 0.01)))
        clip = _clip()
        result = bench.benchmark_model("parakeet", "m", [clip], 2, None,
                                       snapshot=lambda: _Snap(1, None),
                                       from_released=True)
        assert result.error is None
        row = result.clips[0]
        assert row.released_ms is not None and row.warm_ms is not None
        # Each released run: unload, load (on a thread, during the clip),
        # a run once speech ends, then a warm run.
        tail = events[-8:]
        assert tail.count("unload") == 2 and tail.count("load") == 2
        assert clip.seconds in sleeps  # the clip "played" in real time
        text = bench.format_from_released([result])
        assert "released" in text and "budget 300" in text


class TestMarkdown:
    """--markdown prints the README's tables (MCC-243)."""

    def test_one_row_per_model_with_both_clips(self):
        r = bench.ModelResult("transcribe_cpp", "parakeet-tdt-0.6b-v2",
                              device="vulkan", load_s=0.54, peak_pss_mb=203.4,
                              idle_pss_mb=180, used_pss_mb=202, used_vram_mb=707,
                              peak_vram_mb=905, gpu_busy_source="process")
        r.clips = [bench.ClipResult("a", 51.2, 0.01, "x", 0.0, 0.07, 18),
                   bench.ClipResult("b", 103.4, 0.01, "y", 0.0, 0.17, 32)]
        skipped = bench.ModelResult("vosk", "m", error="not installed")
        lines = bench.format_markdown([r, skipped]).splitlines()
        assert lines[0].startswith("| Engine / model | Device | Load s")
        assert lines[2] == ("| transcribe_cpp `parakeet-tdt-0.6b-v2` | vulkan | 0.5 "
                            "| 51 / 103 | 0.07 / 0.17 | 18 / 32 | 203 | 180 | 202 "
                            "| 707 | 905 | 0% / 0% |")
        assert len(lines) == 3

    def test_set_table(self):
        s = bench.SetScore("parakeet", "m", "cpu", utterances=50, raw_wer=0.066,
                           processed_wer=0.047, misses=[None] * 15)
        assert bench.format_set_markdown([s]).splitlines()[2] == \
            "| parakeet `m` | cpu | 6.6% | 4.7% | 15 of 50 |"
