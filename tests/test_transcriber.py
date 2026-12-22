import os
import sys
import types

import numpy as np
import pytest

from verbal_code.transcriber import (
    AVAILABLE_MODELS,
    PARAKEET_EXPORTS,
    ParakeetTranscriber,
    TranscriberBase,
    apply_selection,
    create_transcriber,
    current_selection,
    installed_engines,
    parakeet_files,
    physical_core_count,
)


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
        cfg = {"stt": {"engine": "parakeet", "parakeet": {"model": "m"}}}
        assert current_selection(cfg) == ("parakeet", "m")

    def test_apply_selection_round_trips(self):
        cfg: dict = {}
        apply_selection(cfg, "parakeet", "m")
        assert current_selection(cfg) == ("parakeet", "m")

    def test_apply_selection_preserves_other_settings(self):
        cfg = {"stt": {"parakeet": {"quantization": ""}}}
        apply_selection(cfg, "parakeet", "m")
        assert cfg["stt"]["parakeet"]["quantization"] == ""
        assert cfg["stt"]["parakeet"]["model"] == "m"

    def test_installed_engines_includes_core_engines_in_dev_env(self):
        # onnx-asr is a core dependency (MCC-118).
        for engine in ("parakeet",):
            assert engine in installed_engines()

    def test_available_models_cover_installed_engines(self):
        for engine in installed_engines():
            assert AVAILABLE_MODELS[engine]

    @pytest.mark.parametrize("engine", ["parakeet", "transcribe_cpp"])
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

    @pytest.mark.parametrize("engine", ["parakeet", "transcribe_cpp"])
    def test_cpu_threads_reaches_engine(self, engine):
        t = create_transcriber({"stt": {"engine": engine, "cpu_threads": 3}})
        assert t.cpu_threads == 3

    @pytest.mark.parametrize("engine", ["parakeet", "transcribe_cpp"])
    def test_cpu_threads_unset_uses_physical_cores(self, engine, monkeypatch):
        monkeypatch.setattr(
            "verbal_code.transcriber.physical_core_count", lambda: 6
        )
        assert create_transcriber({"stt": {"engine": engine}}).cpu_threads == 6

    def test_an_unknown_engine_is_an_error(self):
        with pytest.raises(ValueError, match="nonsense"):
            create_transcriber({"stt": {"engine": "nonsense"}})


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


# The MCC-42 contract in one table: only engines whose streamed text is final
# may claim live streaming, since the app injects that text as it arrives.
_LIVE_STREAMING_CONTRACT = {
    "parakeet": False,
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


class TestHostRamTuning:
    """MCC-211: onnxruntime memory options and per-engine imports."""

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

    @pytest.mark.parametrize(("engine", "forbidden"), [
        ("parakeet", ("transcribe_cpp",)),
        # MCC-231: validation only finds the package; nothing imports it
        # (it starts the native runtime) until a model loads.
        ("transcribe_cpp", ("onnx_asr", "transcribe_cpp")),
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
