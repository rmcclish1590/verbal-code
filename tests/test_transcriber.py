import os
import sys
import threading
import types

import numpy as np
import pytest

from verbal_code.transcriber import (
    AVAILABLE_MODELS,
    PARAKEET_EXPORTS,
    ParakeetTranscriber,
    SherpaOnnxTranscriber,
    TranscriberBase,
    VoskTranscriber,
    WhisperTranscriber,
    apply_selection,
    create_transcriber,
    current_selection,
    installed_engines,
    parakeet_files,
    physical_core_count,
)


class _FakeSegment:
    def __init__(self, text: str):
        self.text = text


class _FakeModel:
    """Counts transcribe() calls so tests can assert inference frequency."""

    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, **kwargs):
        self.calls += 1
        return [_FakeSegment(f"text after {self.calls} calls")], None


def _make_transcriber() -> WhisperTranscriber:
    t = WhisperTranscriber(sample_rate=16000)
    t._model = _FakeModel()
    return t


_HALF_SECOND = np.zeros(8000, dtype=np.float32)  # 0.5s at 16 kHz


class TestStreamGating:
    def test_no_inference_before_first_interval(self):
        t = _make_transcriber()
        list(t.transcribe_stream(_HALF_SECOND))
        list(t.transcribe_stream(_HALF_SECOND))
        assert t._model.calls == 0

    def test_inference_once_per_interval_not_per_chunk(self):
        t = _make_transcriber()
        for _ in range(3):  # 1.5s accumulated -> first inference
            list(t.transcribe_stream(_HALF_SECOND))
        assert t._model.calls == 1
        for _ in range(2):  # only 1.0s of new audio -> no inference yet
            list(t.transcribe_stream(_HALF_SECOND))
        assert t._model.calls == 1
        list(t.transcribe_stream(_HALF_SECOND))  # 1.5s of new audio -> second
        assert t._model.calls == 2

    def test_reset_restarts_gating(self):
        t = _make_transcriber()
        for _ in range(3):
            list(t.transcribe_stream(_HALF_SECOND))
        assert t._model.calls == 1
        t.reset()
        list(t.transcribe_stream(_HALF_SECOND))
        assert t._model.calls == 1


class _FakeKaldiRecognizer:
    """Finalises an utterance every ``finalize_every`` chunks."""

    def __init__(self, finalize_every: int = 2):
        self.finalize_every = finalize_every
        self.chunks = 0
        self.utterances = 0
        self.final_flushed = False

    def AcceptWaveform(self, pcm: bytes) -> bool:
        self.chunks += 1
        return self.chunks % self.finalize_every == 0

    def Result(self) -> str:
        self.utterances += 1
        return f'{{"text": "utterance {self.utterances}"}}'

    def FinalResult(self) -> str:
        self.final_flushed = True
        return '{"text": "trailing words"}'

    def SetWords(self, value: bool) -> None:
        pass


def _make_vosk() -> VoskTranscriber:
    t = VoskTranscriber()
    t._model = object()  # sentinel: skips load_model()
    t._recognizer = _FakeKaldiRecognizer()
    t._new_recognizer = lambda: None  # replaced recognizer needs no vosk import
    return t


class TestVoskStreaming:
    def test_declares_live_streaming_support(self):
        assert VoskTranscriber.supports_live_streaming is True
        assert WhisperTranscriber.supports_live_streaming is False

    def test_yields_only_finalised_utterances(self):
        t = _make_vosk()
        chunk = np.zeros(1024, dtype=np.float32)
        texts = [text for _ in range(4) for text in t.transcribe_stream(chunk)]
        assert texts == ["utterance 1", "utterance 2"]

    def test_stream_finalize_flushes_open_utterance(self):
        t = _make_vosk()
        assert t.stream_finalize() == "trailing words"
        assert t._recognizer.final_flushed

    def test_stream_finalize_without_model_returns_empty(self):
        t = VoskTranscriber()
        assert t.stream_finalize() == ""


class TestTranscriberBaseStreamingDefaults:
    class _Minimal(TranscriberBase):
        def load_model(self):
            pass

        def transcribe_batch(self, audio):
            return ""

        def reset(self):
            pass

    def test_default_stream_yields_nothing(self):
        t = self._Minimal()
        assert list(t.transcribe_stream(np.zeros(10, dtype=np.float32))) == []

    def test_default_finalize_is_empty(self):
        t = self._Minimal()
        assert t.stream_finalize() == ""
        assert TranscriberBase.supports_live_streaming is False

    def test_default_unload_is_a_no_op(self):
        self._Minimal().unload_model()


class TestModelSelectionHelpers:
    def test_current_selection_defaults(self):
        assert current_selection({}) == ("parakeet", "nemo-parakeet-tdt-0.6b-v2")

    def test_no_engine_follows_the_installers_default(self, monkeypatch):
        """MCC-252: a recorded Vulkan GPU and the package pick Parakeet on
        it; without the package the CPU engine is all there is."""
        import importlib.util

        from verbal_code import vulkan

        monkeypatch.setattr(vulkan, "stamp_device", lambda: "uuid")
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
        assert current_selection({"stt": {}}) == (
            "transcribe_cpp", "parakeet-tdt-0.6b-v2")
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        assert current_selection({"stt": {}})[0] == "parakeet"

    def test_current_selection_per_engine(self):
        cfg = {
            "stt": {
                "engine": "vosk",
                "vosk": {"model_name": "vosk-model-small-en-us-0.15"},
            }
        }
        assert current_selection(cfg) == ("vosk", "vosk-model-small-en-us-0.15")
        cfg = {"stt": {"engine": "moonshine", "moonshine": {"model": "moonshine/tiny"}}}
        assert current_selection(cfg) == ("moonshine", "moonshine/tiny")

    def test_apply_selection_round_trips(self):
        cfg: dict = {}
        apply_selection(cfg, "whisper", "small.en")
        assert current_selection(cfg) == ("whisper", "small.en")
        apply_selection(cfg, "moonshine", "moonshine/base")
        assert current_selection(cfg) == ("moonshine", "moonshine/base")

    def test_apply_selection_preserves_other_settings(self):
        cfg = {"stt": {"whisper": {"beam_size": 3}}}
        apply_selection(cfg, "whisper", "base.en")
        assert cfg["stt"]["whisper"]["beam_size"] == 3
        assert cfg["stt"]["whisper"]["model"] == "base.en"

    def test_installed_engines_includes_core_engines_in_dev_env(self):
        # onnx-asr and sherpa-onnx are core dependencies (MCC-118).
        for engine in ("whisper", "parakeet", "sherpa"):
            assert engine in installed_engines()

    def test_available_models_cover_installed_engines(self):
        for engine in installed_engines():
            assert AVAILABLE_MODELS[engine]

    @pytest.mark.parametrize("engine", ["parakeet", "sherpa"])
    def test_new_engines_round_trip(self, engine):
        for model in AVAILABLE_MODELS[engine]:
            cfg: dict = {}
            apply_selection(cfg, engine, model)
            assert current_selection(cfg) == (engine, model)
            assert cfg["stt"][engine]["model"] == model

    @pytest.mark.parametrize("engine", list(AVAILABLE_MODELS))
    def test_default_model_is_first_listed(self, engine):
        cfg = {"stt": {"engine": engine}}
        assert current_selection(cfg) == (engine, AVAILABLE_MODELS[engine][0])


class TestCreateTranscriber:
    def test_parakeet_is_batch_only(self):
        t = create_transcriber(
            {"stt": {"engine": "parakeet", "parakeet": {"quantization": ""}}}
        )
        assert isinstance(t, ParakeetTranscriber)
        assert t.supports_live_streaming is False
        assert t.model_name == "nemo-parakeet-tdt-0.6b-v2"
        assert t.quantization is None

    def test_sherpa_streams_live(self):
        model = AVAILABLE_MODELS["sherpa"][1]
        t = create_transcriber(
            {
                "stt": {"engine": "sherpa", "sherpa": {"model": model}},
                "audio": {"sample_rate": 48000},
            }
        )
        assert isinstance(t, SherpaOnnxTranscriber)
        assert t.supports_live_streaming is True
        assert t.model_name == model
        assert t.sample_rate == 48000

    @pytest.mark.parametrize("engine", ["parakeet", "sherpa", "whisper"])
    def test_cpu_threads_reaches_engine(self, engine):
        t = create_transcriber({"stt": {"engine": engine, "cpu_threads": 3}})
        assert t.cpu_threads == 3

    @pytest.mark.parametrize("engine", ["parakeet", "sherpa", "whisper"])
    def test_cpu_threads_unset_uses_physical_cores(self, engine, monkeypatch):
        monkeypatch.setattr(
            "verbal_code.transcriber.physical_core_count", lambda: 6
        )
        assert create_transcriber({"stt": {"engine": engine}}).cpu_threads == 6

    def test_existing_engines_unchanged(self):
        t = create_transcriber({"stt": {"engine": "vosk"}})
        assert isinstance(t, VoskTranscriber) and t.supports_live_streaming
        t = create_transcriber(
            {"stt": {"engine": "whisper", "whisper": {"model": "small.en"}}})
        assert isinstance(t, WhisperTranscriber)
        assert t.model_size == "small.en" and not t.supports_live_streaming


class TestWhisperStreamDelta:
    def test_delta_is_suffix_when_text_extends(self):
        t = _make_transcriber()
        t._last_stream_text = "hello world"
        assert t._extract_delta("hello world how are you") == "how are you"

    def test_revision_returns_full_text(self):
        # Whisper revised an earlier word: no common prefix, so the full
        # corrected text is returned (callers must not blind-append).
        t = _make_transcriber()
        t._last_stream_text = "hello wold"
        assert t._extract_delta("hello world how") == "hello world how"

    def test_first_delta_is_entire_text(self):
        t = _make_transcriber()
        assert t._extract_delta("hello") == "hello"


def _write_topology(root, cpu: int, package: int, core: int) -> None:
    topo = root / f"cpu{cpu}" / "topology"
    topo.mkdir(parents=True)
    (topo / "physical_package_id").write_text(f"{package}\n")
    (topo / "core_id").write_text(f"{core}\n")


class TestPhysicalCoreCount:
    def test_counts_smt_siblings_once(self, tmp_path):
        # 6 cores x 2 threads, like the Ryzen 5 5600G.
        for cpu in range(12):
            _write_topology(tmp_path, cpu, package=0, core=cpu % 6)
        assert physical_core_count(str(tmp_path)) == 6

    def test_falls_back_to_cpu_count_without_topology(self, tmp_path, monkeypatch):
        monkeypatch.setattr("os.cpu_count", lambda: 3)
        assert physical_core_count(str(tmp_path)) == 3


class _FakeParakeetModel:
    def __init__(self, text="Hello world."):
        self.text = text
        self.calls: list[int] = []  # sample count of each recognize() call
        self.sample_rates: list[int] = []

    def recognize(self, waveform, sample_rate=16000):
        assert waveform.dtype == np.float32
        self.calls.append(len(waveform))
        self.sample_rates.append(sample_rate)
        return self.text


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    """Stand-in huggingface_hub: snapshot_download records its calls and
    "downloads" the requested files into a per-revision directory; with
    ``cached`` False a local-only lookup finds nothing."""
    hub = types.SimpleNamespace(calls=[], cached=True)

    def snapshot_download(repo, *, revision, allow_patterns, local_files_only):
        hub.calls.append((repo, revision, tuple(allow_patterns), local_files_only))
        path = tmp_path / "hub" / repo.replace("/", "--") / revision
        if local_files_only and not hub.cached:
            raise FileNotFoundError(f"{repo}@{revision} is not cached")
        if not local_files_only or not path.exists():
            # A download, or the first look at a cache that already has it.
            path.mkdir(parents=True, exist_ok=True)
            for name in allow_patterns:
                if "?" not in name:
                    (path / name).write_text("x")
        return str(path)

    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return hub


@pytest.fixture
def fake_onnx_asr(monkeypatch, fake_hub):
    """Stand-in onnx_asr module recording load_model() arguments."""
    module = types.SimpleNamespace(loads=[], model=_FakeParakeetModel())

    def load_model(name, path=None, **kwargs):
        module.loads.append((name, {"path": path, **kwargs}))
        return module.model

    module.load_model = load_model
    monkeypatch.setitem(sys.modules, "onnx_asr", module)
    return module


class TestParakeetTranscriber:
    def test_is_batch_only(self):
        assert ParakeetTranscriber.supports_live_streaming is False

    def test_load_model_configures_int8_cpu_threads(self, fake_onnx_asr):
        t = ParakeetTranscriber(cpu_threads=6)
        t.load_model()

        name, kwargs = fake_onnx_asr.loads[0]
        assert name == "nemo-parakeet-tdt-0.6b-v2"
        assert kwargs["quantization"] == "int8"
        assert kwargs["providers"] == ["CPUExecutionProvider"]
        assert kwargs["sess_options"].intra_op_num_threads == 6
        assert kwargs["sess_options"].inter_op_num_threads == 1

    def test_empty_quantization_loads_float_model(self, fake_onnx_asr):
        ParakeetTranscriber(quantization="", cpu_threads=2).load_model()
        assert fake_onnx_asr.loads[0][1]["quantization"] is None

    def test_cpu_threads_defaults_to_physical_cores(self, monkeypatch):
        monkeypatch.setattr(
            "verbal_code.transcriber.physical_core_count", lambda: 6
        )
        assert ParakeetTranscriber().cpu_threads == 6

    def test_empty_audio_returns_empty_without_inference(self, fake_onnx_asr):
        t = ParakeetTranscriber(cpu_threads=2)
        t.load_model()
        warmup_calls = len(fake_onnx_asr.model.calls)
        assert t.transcribe_batch(np.array([], dtype=np.float32)) == ""
        assert len(fake_onnx_asr.model.calls) == warmup_calls

    def test_short_clip_is_one_call(self, fake_onnx_asr):
        t = ParakeetTranscriber(cpu_threads=2)
        t.load_model()
        fake_onnx_asr.model.calls.clear()
        assert t.transcribe_batch(np.zeros(5 * 16000, dtype=np.float32)) == (
            "Hello world."
        )
        assert fake_onnx_asr.model.calls == [5 * 16000]

    def test_long_clip_is_chunked_and_joined(self, fake_onnx_asr):
        t = ParakeetTranscriber(cpu_threads=2)
        t.load_model()
        fake_onnx_asr.model.calls.clear()
        text = t.transcribe_batch(np.zeros(60 * 16000, dtype=np.float32))

        assert len(fake_onnx_asr.model.calls) == 3
        assert all(n <= 25 * 16000 for n in fake_onnx_asr.model.calls)
        assert sum(fake_onnx_asr.model.calls) == 60 * 16000
        assert text == "Hello world. Hello world. Hello world."

    def test_capture_rate_is_passed_for_resampling(self, fake_onnx_asr):
        # onnx-asr resamples from the rate it is told; claiming 16 kHz for
        # 48 kHz capture would garble the audio (MCC-124).
        t = ParakeetTranscriber(cpu_threads=2, sample_rate=48000)
        t.load_model()
        t.transcribe_batch(np.zeros(48000, dtype=np.float32))
        assert set(fake_onnx_asr.model.sample_rates) == {48000}

    def test_transcribe_loads_lazily(self, fake_onnx_asr):
        t = ParakeetTranscriber(cpu_threads=2)
        t.transcribe_batch(np.zeros(16000, dtype=np.float32))
        assert len(fake_onnx_asr.loads) == 1

    def test_unload_releases_model(self, fake_onnx_asr):
        t = ParakeetTranscriber(cpu_threads=2)
        t.load_model()
        t.unload_model()
        assert t._model is None

    def test_110m_model_loads_by_type_from_its_pinned_repo(
        self, fake_onnx_asr, fake_hub
    ):
        # onnx-asr has no alias for the 110M model (MCC-130).
        ParakeetTranscriber("nemo-parakeet-tdt_ctc-110m", cpu_threads=2).load_model()
        name, kwargs = fake_onnx_asr.loads[0]
        assert name == "nemo-conformer-tdt"
        repo, revision, _, _ = fake_hub.calls[0]
        assert (repo, revision) == (
            "OpenVoiceOS/nvidia-parakeet-tdt_ctc-110m-onnx",
            "40cd0e28e787fc8a2635abf5258e0f886b5304a9",
        )
        assert kwargs["path"].endswith(revision)


class TestParakeetPinnedExports:
    """Every catalog model loads from a pinned commit (MCC-222): the 0.6B
    repos' December 2026 re-exports transcribe to empty text."""

    def test_every_catalog_model_is_pinned_to_a_full_commit(self):
        assert set(PARAKEET_EXPORTS) == set(AVAILABLE_MODELS["parakeet"])
        for export in PARAKEET_EXPORTS.values():
            assert len(export.revision) == 40
            int(export.revision, 16)

    def test_known_good_revisions(self):
        assert PARAKEET_EXPORTS["nemo-parakeet-tdt-0.6b-v2"].revision.startswith(
            "adf8a747"
        )
        assert PARAKEET_EXPORTS["nemo-parakeet-tdt-0.6b-v3"].revision.startswith(
            "96a516af"
        )

    def test_cached_snapshot_loads_without_network(self, fake_onnx_asr, fake_hub):
        ParakeetTranscriber(cpu_threads=2).load_model()
        assert [c[3] for c in fake_hub.calls] == [True]
        name, kwargs = fake_onnx_asr.loads[0]
        assert name == "nemo-parakeet-tdt-0.6b-v2"
        assert kwargs["path"].endswith("adf8a747f5575a5305f17542fba5c695b2adea18")

    def test_missing_snapshot_is_downloaded_at_the_pinned_commit(
        self, fake_onnx_asr, fake_hub
    ):
        fake_hub.cached = False
        ParakeetTranscriber("nemo-parakeet-tdt-0.6b-v3", cpu_threads=2).load_model()
        assert [(c[1], c[3]) for c in fake_hub.calls] == [
            ("96a516af41686ac16739edcdf3f3292d8cab5789", True),
            ("96a516af41686ac16739edcdf3f3292d8cab5789", False),
        ]

    def test_only_the_selected_quantization_is_fetched(self):
        assert parakeet_files("int8") == [
            "config.json", "vocab.txt",
            "encoder-model.int8.onnx", "decoder_joint-model.int8.onnx",
            "encoder-model.int8.onnx?data", "decoder_joint-model.int8.onnx?data",
        ]
        assert "encoder-model.onnx" in parakeet_files(None)

    def test_model_outside_the_catalog_loads_by_name(self, fake_onnx_asr, fake_hub):
        ParakeetTranscriber("nemo-parakeet-rnnt-0.6b", cpu_threads=2).load_model()
        assert fake_onnx_asr.loads[0][0] == "nemo-parakeet-rnnt-0.6b"
        assert fake_onnx_asr.loads[0][1]["path"] is None
        assert fake_hub.calls == []


class TestParakeetDownload:
    """install.sh pre-downloads the model via these (MCC-130), at the
    pinned commit (MCC-222)."""

    def test_cached_model_is_reported_downloaded_offline(self, fake_hub):
        assert ParakeetTranscriber(cpu_threads=2).is_model_downloaded() is True
        assert [c[3] for c in fake_hub.calls] == [True]

    def test_missing_files_mean_not_downloaded(self, fake_hub):
        fake_hub.cached = False
        assert ParakeetTranscriber(cpu_threads=2).is_model_downloaded() is False
        assert [c[3] for c in fake_hub.calls] == [True]

    def test_incomplete_snapshot_is_not_downloaded(self, fake_hub, tmp_path):
        t = ParakeetTranscriber(cpu_threads=2)
        path = t._snapshot(local_files_only=True)
        os.remove(os.path.join(path, "encoder-model.int8.onnx"))
        assert t.is_model_downloaded() is False

    def test_download_fetches_only_the_selected_quantization(self, fake_hub):
        fake_hub.cached = False
        ParakeetTranscriber(
            "nemo-parakeet-tdt_ctc-110m", quantization="", cpu_threads=2
        ).download_model()
        repo, revision, patterns, local_only = fake_hub.calls[-1]
        assert repo == "OpenVoiceOS/nvidia-parakeet-tdt_ctc-110m-onnx"
        assert local_only is False
        assert patterns == tuple(parakeet_files(None))


class TestDefaultDownload:
    def test_loads_then_releases_the_model(self):
        events = []

        class Engine(TranscriberBase):
            def load_model(self):
                events.append("load")

            def unload_model(self):
                events.append("unload")

            def transcribe_batch(self, audio):
                return ""

            def reset(self):
                pass

        engine = Engine()
        assert engine.is_model_downloaded() is False
        engine.download_model()
        assert events == ["load", "unload"]


class TestWhisperThreads:
    @pytest.fixture
    def fake_faster_whisper(self, monkeypatch):
        module = types.SimpleNamespace(constructed=[])

        class WhisperModel:
            def __init__(self, model_size, **kwargs):
                module.constructed.append((model_size, kwargs))

        class BatchedInferencePipeline:
            def __init__(self, model):
                self.model = model

            def transcribe(self, audio, **kwargs):
                return [], None

        module.WhisperModel = WhisperModel
        module.BatchedInferencePipeline = BatchedInferencePipeline
        monkeypatch.setitem(sys.modules, "faster_whisper", module)
        # No GPU: the CPU path, independent of the host.
        monkeypatch.setattr("verbal_code.transcriber.cuda_device_count",
                            lambda: (0, ""))
        return module

    def test_load_model_passes_cpu_threads(self, fake_faster_whisper):
        WhisperTranscriber(cpu_threads=6).load_model()
        model_size, kwargs = fake_faster_whisper.constructed[0]
        assert model_size == "distil-small.en"
        assert kwargs["cpu_threads"] == 6

    def test_cpu_threads_defaults_to_physical_cores(self, monkeypatch):
        monkeypatch.setattr(
            "verbal_code.transcriber.physical_core_count", lambda: 6
        )
        assert WhisperTranscriber().cpu_threads == 6

    def test_menu_models_are_known_to_faster_whisper(self):
        from faster_whisper import available_models

        assert {"distil-medium.en", "distil-large-v3.5"} <= set(
            AVAILABLE_MODELS["whisper"]
        )
        assert set(AVAILABLE_MODELS["whisper"]) <= set(available_models())


# The MCC-42 contract in one table: only engines whose streamed text is final
# may claim live streaming, since the app injects that text as it arrives.
_LIVE_STREAMING_CONTRACT = {
    "parakeet": False,
    "sherpa": True,
    "whisper": False,
    "moonshine": False,
    "vosk": True,
    "transcribe_cpp": False,
}


class TestEngineContract:
    def test_every_engine_has_a_declared_contract(self):
        assert set(_LIVE_STREAMING_CONTRACT) == set(AVAILABLE_MODELS)

    @pytest.mark.parametrize("engine", list(_LIVE_STREAMING_CONTRACT))
    def test_live_streaming_flag(self, engine):
        t = create_transcriber({"stt": {"engine": engine}})
        assert isinstance(t, TranscriberBase)
        assert t.supports_live_streaming is _LIVE_STREAMING_CONTRACT[engine]

    @pytest.mark.parametrize("engine", list(_LIVE_STREAMING_CONTRACT))
    def test_every_engine_can_unload(self, engine):
        # Constructed but never loaded: unloading must still be safe, since
        # a model switch may unload a transcriber whatever its state.
        create_transcriber({"stt": {"engine": engine}}).unload_model()


class _GpuFakeWhisper:
    """A faster_whisper stand-in whose GPU path can be made to fail."""

    def __init__(self):
        self.constructed: list[tuple[str, dict]] = []
        self.fail_construct_on_cuda = False
        self.fail_warmup_on_cuda = False
        self.fail_transcribe_on_cuda = False
        fake = self

        class WhisperModel:
            def __init__(self, model_size, **kwargs):
                fake.constructed.append((model_size, kwargs))
                self.device = kwargs["device"]
                if self.device == "cuda" and fake.fail_construct_on_cuda:
                    raise RuntimeError("HIP error: out of memory\nmore detail")

        class BatchedInferencePipeline:
            def __init__(self, model):
                self.model = model

            def transcribe(self, audio, **kwargs):
                on_cuda = self.model.device == "cuda"
                warmup = kwargs.get("beam_size") == 1
                if on_cuda and warmup and fake.fail_warmup_on_cuda:
                    raise RuntimeError("hipErrorNoBinaryForGpu")
                if on_cuda and not warmup and fake.fail_transcribe_on_cuda:
                    raise RuntimeError("HIP error: an illegal memory access")
                info = types.SimpleNamespace(language="en", language_probability=1.0)
                return [_FakeSegment(f"heard on {self.model.device}")], info

        self.module = types.SimpleNamespace(
            WhisperModel=WhisperModel, BatchedInferencePipeline=BatchedInferencePipeline
        )

    def devices(self) -> list[str]:
        return [kwargs["device"] for _, kwargs in self.constructed]


@pytest.fixture
def gpu_whisper(monkeypatch):
    fake = _GpuFakeWhisper()
    monkeypatch.setitem(sys.modules, "faster_whisper", fake.module)
    monkeypatch.setattr("verbal_code.transcriber.cuda_device_count", lambda: (1, ""))
    monkeypatch.setattr(WhisperTranscriber, "_gpu_label",
                        lambda self: f"cuda, 8.9, idx {self.device_index}")
    fake.vram = {"total": 16 * 1024**3, "used": 1024**3}
    _fake_detect(monkeypatch, fake.vram)
    return fake


def _fake_detect(monkeypatch, vram):
    """gpu.detect() answering with an RTX 4070 at index 0 (and 1)."""
    from verbal_code import gpu

    def detect(**kwargs):
        devices = [
            gpu.GpuDevice(vendor="nvidia", name="RTX 4070", pci_id="10de:2786",
                          target="8.9", vram_total=vram["total"],
                          vram_used=vram["used"], index=i, supported=True)
            for i in (0, 1)
        ]
        return gpu.GpuReport("nvidia", devices, True, "ok", "cuda", chosen=devices[0])
    monkeypatch.setattr(gpu, "detect", detect)
    # The cheap re-read retry_gpu() uses sees the same numbers (MCC-206).
    monkeypatch.setattr(gpu, "free_vram",
                        lambda device, **kwargs: vram["total"] - vram["used"])


def _warnings(caplog):
    return [r for r in caplog.records if r.levelname in ("WARNING", "ERROR")]


class TestWhisperGpu:
    def test_auto_uses_the_gpu_with_float16(self, gpu_whisper, caplog):
        t = WhisperTranscriber(cpu_threads=6)
        with caplog.at_level("INFO"):
            t.load_model()
        assert (t.device, t.compute_type) == ("cuda", "float16")
        assert gpu_whisper.constructed[0][1]["compute_type"] == "float16"
        assert t.fallback_reason is None
        assert ("Whisper: model=distil-small.en device=cuda(cuda, 8.9, idx 0) "
                "compute_type=float16") in caplog.text

    def test_gpu_construct_failure_falls_back_to_cpu_int8(self, gpu_whisper, caplog):
        gpu_whisper.fail_construct_on_cuda = True
        t = WhisperTranscriber(cpu_threads=6)
        with caplog.at_level("INFO"):
            t.load_model()
        assert gpu_whisper.devices() == ["cuda", "cpu"]
        assert gpu_whisper.constructed[1][1]["compute_type"] == "int8"
        assert (t.device, t.compute_type) == ("cpu", "int8")
        assert t.fallback_reason == (
            "GPU load failed (RuntimeError: HIP error: out of memory)"
        )
        warnings = _warnings(caplog)
        assert len(warnings) == 1 and warnings[0].levelname == "WARNING"
        assert "falling back to CPU int8" in warnings[0].getMessage()
        assert "verbal-code --doctor" in warnings[0].getMessage()
        assert t.fallback_notify  # MCC-206: a fallback under auto notifies too

    def test_warmup_failure_on_gpu_falls_back(self, gpu_whisper):
        gpu_whisper.fail_warmup_on_cuda = True
        t = WhisperTranscriber()
        t.load_model()
        assert gpu_whisper.devices() == ["cuda", "cpu"]
        assert t.device == "cpu"
        assert "hipErrorNoBinaryForGpu" in t.fallback_reason

    def test_explicit_cuda_fallback_is_an_error_and_notifies(self, gpu_whisper,
                                                             caplog):
        gpu_whisper.fail_construct_on_cuda = True
        t = WhisperTranscriber(device="cuda")
        with caplog.at_level("INFO"):
            t.load_model()
        assert t.device == "cpu"
        assert [r.levelname for r in _warnings(caplog)] == ["ERROR"]
        assert t.fallback_notify

    def test_no_gpu_under_auto_is_info_only(self, gpu_whisper, monkeypatch, caplog):
        monkeypatch.setattr("verbal_code.transcriber.cuda_device_count",
                            lambda: (0, ""))
        t = WhisperTranscriber()
        with caplog.at_level("INFO"):
            t.load_model()
        assert gpu_whisper.devices() == ["cpu"]
        assert (t.device, t.compute_type) == ("cpu", "int8")
        assert _warnings(caplog) == []
        assert not t.fallback_notify

    def test_explicit_int8_is_respected_on_gpu(self, gpu_whisper):
        t = WhisperTranscriber(compute_type="int8")
        t.load_model()
        assert (t.device, t.compute_type) == ("cuda", "int8")

    def test_gpu_only_compute_type_becomes_int8_on_fallback(self, gpu_whisper):
        gpu_whisper.fail_construct_on_cuda = True
        t = WhisperTranscriber(compute_type="float16")
        t.load_model()
        assert (t.device, t.compute_type) == ("cpu", "int8")

    def test_cpu_valid_compute_type_survives_fallback(self, gpu_whisper):
        gpu_whisper.fail_construct_on_cuda = True
        t = WhisperTranscriber(compute_type="float32")
        t.load_model()
        assert (t.device, t.compute_type) == ("cpu", "float32")

    def test_device_cpu_never_touches_the_gpu(self, gpu_whisper, monkeypatch):
        monkeypatch.setattr("verbal_code.transcriber.cuda_device_count",
                            lambda: pytest.fail("probed the GPU"))
        t = WhisperTranscriber(device="cpu")
        t.load_model()
        assert gpu_whisper.devices() == ["cpu"]
        assert t.fallback_reason is None

    def test_device_index_is_passed_through(self, gpu_whisper, monkeypatch):
        monkeypatch.setattr("verbal_code.transcriber.cuda_device_count",
                            lambda: (2, ""))
        t = WhisperTranscriber(device_index=1)
        t.load_model()
        assert gpu_whisper.constructed[0][1]["device_index"] == 1
        assert t.device == "cuda"

    def test_device_index_beyond_the_visible_gpus_uses_cpu(self, gpu_whisper):
        t = WhisperTranscriber(device_index=3)
        t.load_model()
        assert t.device == "cpu"
        assert "device_index is 3" in t.fallback_reason

    def test_mid_session_gpu_failure_retries_on_cpu(self, gpu_whisper, caplog):
        gpu_whisper.fail_transcribe_on_cuda = True
        t = WhisperTranscriber()
        t.load_model()
        assert t.device == "cuda"
        audio = np.zeros(16000, dtype=np.float32)
        with caplog.at_level("INFO"):
            assert t.transcribe_batch(audio) == "heard on cpu"
        assert t.device == "cpu" and t.fallback_notify
        assert len(_warnings(caplog)) == 1
        # The rest of the session stays on CPU.
        assert t.transcribe_batch(audio) == "heard on cpu"
        assert gpu_whisper.devices() == ["cuda", "cpu"]

    def test_cpu_failure_is_not_retried(self, gpu_whisper, monkeypatch):
        monkeypatch.setattr("verbal_code.transcriber.cuda_device_count",
                            lambda: (0, ""))
        t = WhisperTranscriber()
        t.load_model()
        t._batched = types.SimpleNamespace(
            transcribe=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        )
        with pytest.raises(RuntimeError, match="boom"):
            t.transcribe_batch(np.zeros(16000, dtype=np.float32))

    def test_config_defaults_for_missing_keys(self):
        t = create_transcriber({"stt": {"engine": "whisper"}})
        assert (t.requested_device, t.requested_compute_type, t.device_index) == (
            "auto", "auto", 0
        )


class TestWhisperOnAnAmdMachine:
    """MCC-257: Whisper runs on the CPU there, and says once which engine
    uses the GPU."""

    @pytest.fixture
    def amd(self, monkeypatch):
        from verbal_code import gpu

        fake = _GpuFakeWhisper()
        monkeypatch.setitem(sys.modules, "faster_whisper", fake.module)
        monkeypatch.setattr("verbal_code.transcriber.cuda_device_count",
                            lambda: (0, ""))
        monkeypatch.setattr(gpu, "amd_gpu_present", lambda: True)
        return fake

    def test_auto_uses_the_cpu_with_one_notice(self, amd, caplog):
        t = WhisperTranscriber()
        with caplog.at_level("INFO"):
            t.load_model()
        assert amd.devices() == ["cpu"]
        assert t.fallback_notify
        assert "Parakeet on Vulkan (the transcribe_cpp engine)" in t.fallback_reason
        assert len(_warnings(caplog)) == 1
        # A reload after an idle release does not notify again.
        t.fallback_notify = False
        t.unload_model()
        t.load_model()
        assert not t.fallback_notify and not t.gpu_retry_pending

    def test_gpu_required_stops_with_the_same_message(self, amd):
        from verbal_code.transcriber import GpuRequiredError

        t = WhisperTranscriber(gpu_required=True)
        with pytest.raises(GpuRequiredError, match="transcribe_cpp engine"):
            t.load_model()
        assert amd.devices() == []

    def test_device_cpu_says_nothing(self, amd, caplog):
        t = WhisperTranscriber(device="cpu")
        t.load_model()
        assert not t.fallback_notify and _warnings(caplog) == []

    def test_a_broken_nvidia_setup_is_not_blamed_on_the_amd_gpu(self, amd,
                                                                monkeypatch):
        from verbal_code import gpu

        monkeypatch.setattr(gpu, "detect", lambda: gpu.GpuReport("nvidia"))
        t = WhisperTranscriber()
        t.load_model()
        assert t.fallback_reason == "no usable GPU"


class TestVramPrecheck:
    """MCC-198: a GPU whose memory another app holds is skipped up front."""

    def test_low_free_vram_warns_and_uses_cpu(self, gpu_whisper, caplog):
        gpu_whisper.vram["used"] = 16 * 1024**3 - 200 * 1024**2  # 200 MiB free
        t = WhisperTranscriber()
        with caplog.at_level("INFO"):
            t.load_model()
        assert gpu_whisper.devices() == ["cpu"]  # the GPU load isn't attempted
        assert t.device == "cpu"
        warnings = _warnings(caplog)
        assert len(warnings) == 1 and warnings[0].levelname == "WARNING"
        message = warnings[0].getMessage()
        assert "200 MiB free" in message and "Ollama" in message
        assert "ollama stop" in message and "OLLAMA_KEEP_ALIVE" in message

    def test_unreadable_vram_never_blocks_the_gpu(self, gpu_whisper):
        gpu_whisper.vram.update(total=None, used=None)
        t = WhisperTranscriber()
        t.load_model()
        assert t.device == "cuda"

    def test_enough_vram_loads_on_gpu(self, gpu_whisper):
        t = WhisperTranscriber(model_size="large-v3-turbo")
        t.load_model()
        assert t.device == "cuda"

    def test_estimates_scale_with_model_and_precision(self):
        from verbal_code.transcriber import whisper_vram_estimate

        small = whisper_vram_estimate("distil-small.en", "float16")
        assert whisper_vram_estimate("large-v3-turbo", "float16") > small
        assert whisper_vram_estimate("distil-small.en", "int8") < small

    @pytest.mark.parametrize(("model", "measured_mib"), [
        ("distil-small.en", 1326),
        ("distil-large-v3.5", 2675),
        ("large-v3-turbo", 2845),
    ])
    def test_estimates_match_measured_peak_vram(self, model, measured_mib):
        """Peak process VRAM on ryan-dev, float16, batch_size 8 (MCC-207):
        the estimate is within 20% of it and never below it."""
        from verbal_code.transcriber import whisper_vram_estimate

        estimate = whisper_vram_estimate(model, "float16") / 1024**2
        assert measured_mib <= estimate <= measured_mib * 1.2


class TestNoSilentFallback:
    """MCC-206: every fallback is visible, low VRAM is retried, and
    gpu_required never loads a CPU model."""

    LOW = 16 * 1024**3 - 200 * 1024**2  # 200 MiB free

    def test_no_gpu_under_auto_stays_silent(self, gpu_whisper, monkeypatch):
        monkeypatch.setattr("verbal_code.transcriber.cuda_device_count",
                            lambda: (0, ""))
        t = WhisperTranscriber()
        t.load_model()
        assert t.device == "cpu" and not t.fallback_notify
        assert not t.gpu_retry_pending

    def test_low_vram_notifies_and_is_retryable(self, gpu_whisper):
        gpu_whisper.vram["used"] = self.LOW
        t = WhisperTranscriber()
        t.load_model()
        assert t.device == "cpu" and t.fallback_notify and t.gpu_retry_pending

    def test_free_vram_rising_moves_back_to_the_gpu(self, gpu_whisper, caplog):
        gpu_whisper.vram["used"] = self.LOW
        t = WhisperTranscriber()
        t.load_model()
        t.fallback_notify = False  # the app showed it

        assert not t.retry_gpu()  # still short: nothing built
        assert gpu_whisper.devices() == ["cpu"]

        gpu_whisper.vram["used"] = 1024**3  # Ollama let go
        with caplog.at_level("INFO"):
            assert t.retry_gpu()
        assert gpu_whisper.devices() == ["cpu", "cuda"]
        assert (t.device, t.compute_type) == ("cuda", "float16")
        assert t.fallback_reason is None and not t.gpu_retry_pending
        assert t.transcribe_batch(np.zeros(16000, np.float32)) == "heard on cuda"
        assert any("moving Whisper back to the GPU" in r.getMessage()
                   for r in caplog.records)
        assert not t.retry_gpu()  # already on the GPU

    def test_other_causes_are_not_retried(self, gpu_whisper):
        gpu_whisper.fail_construct_on_cuda = True
        t = WhisperTranscriber()
        t.load_model()
        assert t.device == "cpu" and not t.gpu_retry_pending
        assert not t.retry_gpu()
        assert gpu_whisper.devices() == ["cuda", "cpu"]

    def test_failed_retry_reloads_cpu_and_does_not_notify_again(self, gpu_whisper):
        gpu_whisper.vram["used"] = self.LOW
        t = WhisperTranscriber()
        t.load_model()
        t.fallback_notify = False
        gpu_whisper.vram["used"] = 1024**3
        gpu_whisper.fail_warmup_on_cuda = True
        assert not t.retry_gpu()
        assert gpu_whisper.devices() == ["cpu", "cuda", "cpu"]
        assert t.device == "cpu" and not t.fallback_notify
        assert t.transcribe_batch(np.zeros(16000, np.float32)) == "heard on cpu"
        # A GPU that fails with VRAM free is broken, not full: no rebuild
        # after every dictation.
        assert not t.gpu_retry_pending and "GPU retry failed" in t.fallback_reason
        assert not t.retry_gpu()
        assert gpu_whisper.devices() == ["cpu", "cuda", "cpu"]

    def test_retry_waits_for_a_transcription_already_started(self, gpu_whisper):
        """The retry can't null the model between transcribe_batch's
        "loaded?" check and the inference."""
        gpu_whisper.vram["used"] = self.LOW
        t = WhisperTranscriber()
        t.load_model()
        gpu_whisper.vram["used"] = 1024**3
        started, results = threading.Event(), []
        retry = threading.Thread(target=lambda: results.append(t.retry_gpu()))
        real = t._transcribe_batch

        def transcribe(audio):
            started.set()
            retry.start()
            retry.join(timeout=0.2)
            assert retry.is_alive()  # blocked on _load_lock
            return real(audio)

        t._transcribe_batch = transcribe
        assert t.transcribe_batch(np.zeros(16000, np.float32)) == "heard on cpu"
        retry.join(timeout=5)
        assert started.is_set() and results == [True] and t.device == "cuda"

    def test_cpu_model_is_freed_before_the_gpu_build(self, gpu_whisper, monkeypatch):
        """Building beside the CPU model strands host heap (MCC-206)."""
        gpu_whisper.vram["used"] = self.LOW
        t = WhisperTranscriber()
        t.load_model()
        gpu_whisper.vram["used"] = 1024**3
        real_build = t._build
        seen = []

        def build(device, compute_type):
            seen.append(t._model)
            return real_build(device, compute_type)

        monkeypatch.setattr(t, "_build", build)
        assert t.retry_gpu()
        assert seen == [None]

    def test_unload_during_retry_waits_and_leaks_nothing(
        self, gpu_whisper, monkeypatch
    ):
        gpu_whisper.vram["used"] = self.LOW
        t = WhisperTranscriber()
        t.load_model()
        gpu_whisper.vram["used"] = 1024**3
        real_build = t._build
        unloader = threading.Thread(target=t.unload_model)

        def build_while_switching(device, compute_type):
            unloader.start()  # a model switch committed and unloads us
            unloader.join(timeout=0.2)
            assert unloader.is_alive()  # blocked until the swap finishes
            return real_build(device, compute_type)

        monkeypatch.setattr(t, "_build", build_while_switching)
        assert t.retry_gpu()
        unloader.join(timeout=5)
        assert not unloader.is_alive()
        assert t._model is None  # unloaded after the swap: nothing leaked

    def test_retry_after_unload_does_nothing(self, gpu_whisper):
        gpu_whisper.vram["used"] = self.LOW
        t = WhisperTranscriber()
        t.load_model()
        t.unload_model()
        gpu_whisper.vram["used"] = 1024**3
        assert not t.retry_gpu()
        assert gpu_whisper.devices() == ["cpu"]

    def test_reload_after_unload_rechecks_vram(self, gpu_whisper):
        gpu_whisper.vram["used"] = self.LOW
        t = WhisperTranscriber()
        t.load_model()
        t.unload_model()
        gpu_whisper.vram["used"] = 1024**3
        t.load_model()  # "on the next model load"
        assert t.device == "cuda"

    def test_gpu_required_low_vram_raises_and_loads_nothing(self, gpu_whisper):
        from verbal_code.transcriber import GpuRequiredError

        gpu_whisper.vram["used"] = self.LOW
        t = WhisperTranscriber(gpu_required=True)
        with pytest.raises(GpuRequiredError, match="not enough free GPU memory"):
            t.load_model()
        assert gpu_whisper.devices() == [] and t._model is None
        # The next dictation tries the GPU again, and gets it once VRAM frees.
        with pytest.raises(GpuRequiredError):
            t.transcribe_batch(np.zeros(16000, np.float32))
        gpu_whisper.vram["used"] = 1024**3
        assert t.transcribe_batch(np.zeros(16000, np.float32)) == "heard on cuda"
        assert gpu_whisper.devices() == ["cuda"]

    def test_gpu_required_without_any_gpu_raises(self, gpu_whisper, monkeypatch):
        from verbal_code.transcriber import GpuRequiredError

        monkeypatch.setattr("verbal_code.transcriber.cuda_device_count",
                            lambda: (0, ""))
        with pytest.raises(GpuRequiredError, match="no usable GPU"):
            WhisperTranscriber(gpu_required=True).load_model()
        assert gpu_whisper.devices() == []

    def test_gpu_required_mid_session_failure_raises_then_retries(self, gpu_whisper):
        from verbal_code.transcriber import GpuRequiredError

        t = WhisperTranscriber(gpu_required=True)
        t.load_model()
        gpu_whisper.fail_transcribe_on_cuda = True
        with pytest.raises(GpuRequiredError, match="GPU transcription failed"):
            t.transcribe_batch(np.zeros(16000, np.float32))
        assert t._model is None and "cpu" not in gpu_whisper.devices()
        gpu_whisper.fail_transcribe_on_cuda = False
        assert t.transcribe_batch(np.zeros(16000, np.float32)) == "heard on cuda"

    def test_config_key_reaches_the_transcriber(self):
        from verbal_code.transcriber import create_transcriber

        cfg = {"stt": {"engine": "whisper", "whisper": {"gpu_required": True}}}
        assert create_transcriber(cfg).gpu_required is True
        assert create_transcriber({"stt": {"engine": "whisper"}}).gpu_required is False


class TestHostRamTuning:
    """MCC-211: onnxruntime memory options, the GPU thread cap, and
    per-engine imports."""

    @pytest.fixture
    def fake_ort(self, monkeypatch):
        class SessionOptions:
            def __init__(self):
                self.enable_cpu_mem_arena = True
                self.enable_mem_pattern = True

        module = types.SimpleNamespace(SessionOptions=SessionOptions)
        monkeypatch.setitem(sys.modules, "onnxruntime", module)
        return module

    @pytest.mark.parametrize(("onnx_cfg", "arena", "pattern"), [
        ({}, True, True),
        ({"cpu_mem_arena": False}, False, True),
        ({"mem_pattern": False}, True, False),
        ({"cpu_mem_arena": False, "mem_pattern": False}, False, False),
    ])
    def test_onnx_options_reach_the_parakeet_session(
        self, fake_onnx_asr, fake_ort, onnx_cfg, arena, pattern
    ):
        cfg = {"stt": {"engine": "parakeet", "onnx": onnx_cfg, "cpu_threads": 2}}
        create_transcriber(cfg).load_model()
        options = fake_onnx_asr.loads[0][1]["sess_options"]
        assert (options.enable_cpu_mem_arena, options.enable_mem_pattern) == (
            arena, pattern)

    def test_defaults_match_the_constants(self):
        from verbal_code.transcriber import (
            ONNX_CPU_MEM_ARENA_DEFAULT,
            ONNX_MEM_PATTERN_DEFAULT,
        )

        t = create_transcriber({"stt": {"engine": "parakeet"}})
        assert (t.cpu_mem_arena, t.mem_pattern) == (
            ONNX_CPU_MEM_ARENA_DEFAULT, ONNX_MEM_PATTERN_DEFAULT)

    def test_whisper_on_gpu_caps_unset_threads(self, gpu_whisper, monkeypatch):
        from verbal_code.transcriber import WHISPER_GPU_CPU_THREADS

        monkeypatch.setattr("verbal_code.transcriber.physical_core_count",
                            lambda: 6)
        WhisperTranscriber().load_model()
        assert gpu_whisper.constructed[0][1]["device"] == "cuda"
        assert gpu_whisper.constructed[0][1]["cpu_threads"] == WHISPER_GPU_CPU_THREADS

    def test_cpu_fallback_keeps_the_full_thread_count(self, gpu_whisper, monkeypatch):
        monkeypatch.setattr("verbal_code.transcriber.physical_core_count",
                            lambda: 6)
        gpu_whisper.fail_construct_on_cuda = True
        WhisperTranscriber().load_model()
        assert [(k["device"], k["cpu_threads"]) for _, k in gpu_whisper.constructed] \
            == [("cuda", 2), ("cpu", 6)]

    def test_explicit_threads_are_respected_on_the_gpu(self, gpu_whisper):
        WhisperTranscriber(cpu_threads=6).load_model()
        assert gpu_whisper.constructed[0][1]["cpu_threads"] == 6

    @pytest.mark.parametrize(("engine", "forbidden"), [
        ("whisper", ("onnx_asr", "sherpa_onnx", "transcribe_cpp")),
        ("parakeet", ("sherpa_onnx", "ctranslate2", "faster_whisper",
                      "transcribe_cpp")),
        ("sherpa", ("onnx_asr", "ctranslate2", "faster_whisper",
                    "transcribe_cpp")),
        # MCC-231: validation only finds the package; nothing imports it
        # (it starts the native runtime) until a model loads.
        ("transcribe_cpp", ("onnx_asr", "sherpa_onnx", "ctranslate2",
                            "faster_whisper", "transcribe_cpp")),
    ])
    def test_only_the_selected_engine_is_imported(self, engine, forbidden, tmp_path):
        """Validation, construction and the tray's engine list import no other
        engine's library (checked in a fresh interpreter)."""
        import json
        import subprocess

        code = (
            "import json, sys\n"
            "from verbal_code.app import validate_config, _gpu_engines\n"
            "from verbal_code.transcriber import create_transcriber, "
            "installed_engines, current_selection\n"
            f"cfg = {{'stt': {{'engine': {engine!r}}}, "
            "'audio': {'sample_rate': 16000}}\n"
            "validate_config(cfg); create_transcriber(cfg); installed_engines()\n"
            "current_selection(cfg); _gpu_engines(cfg)\n"
            f"print(json.dumps([m for m in {list(forbidden)!r} if m in sys.modules]))\n"
        )
        # validate_config only find_spec()s transcribe_cpp, so an empty stand-in
        # package lets this run where the real wheels aren't installed (CI).
        fake_lib = tmp_path / "fake_lib"
        (fake_lib / "transcribe_cpp").mkdir(parents=True)
        (fake_lib / "transcribe_cpp" / "__init__.py").write_text("")
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                                text=True, timeout=120, cwd=str(tmp_path),
                                env={**os.environ, "HOME": str(tmp_path),
                                     "PYTHONPATH": os.pathsep.join(
                                         [str(fake_lib), repo])})
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout.strip().splitlines()[-1]) == []
