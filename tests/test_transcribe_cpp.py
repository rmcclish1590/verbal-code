"""The transcribe_cpp engine (MCC-231), against a fake ``transcribe_cpp``
module: no Vulkan, no native library, no model file."""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import threading
import tomllib
import types

import numpy as np
import pytest

from verbal_code import gguf_models, tcpp_wheels
from verbal_code.gguf_models import GgufModel

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAYLOAD = b"GGUF-fake-model"


class FakeTc:
    """Stands in for the transcribe_cpp package: records every call."""

    def __init__(self, devices=None, load_kind="vulkan"):
        self.devices = devices if devices is not None else [
            self.device("vulkan", "igpu", "AMD Radeon Graphics (RADV RENOIR)"),
            self.device("vulkan", "gpu", "AMD Radeon RX 9060 XT (RADV GFX1200)",
                        "0000:12:00.0", "00000000-1200-0000-0000-000000000000"),
            self.device("cpu", "cpu", "CPU"),
        ]
        self.load_kind = load_kind
        self.log_handler = None
        self.loaded: list[tuple[str, str, object]] = []
        self.runs: list[int] = []
        self.sessions: list[dict] = []
        self.closed: list[str] = []
        self.concurrent = 0
        self.max_concurrent = 0
        self.text = "Hello from the GPU."
        self.fail_load: Exception | None = None
        self.no_mmap: list[bool] = []
        self.fail_transcribe: Exception | None = None
        #: Models loaded on the CPU, apart from the GPU's in ``loaded``.
        self.cpu: list[types.SimpleNamespace] = []
        self.fail_cpu: Exception | None = None
        self.vocabulary: list[list[str] | None] = []  # per run, warm-up too
        self.takes_vocabulary = True
        fake = self

        class CpuSession:
            def __init__(self, record, n_threads):
                self.record = record
                record.n_threads = n_threads

            def run(self, pcm, vocabulary=None):
                fake.vocabulary.append(vocabulary)
                if pcm.any():
                    if fake.fail_cpu is not None:
                        raise fake.fail_cpu
                    self.record.audio.append(len(pcm))
                return types.SimpleNamespace(text=" Hello from the CPU. ")

            def close(self):
                pass

        class Session:
            def __init__(self, n_threads):
                fake.sessions.append({"n_threads": n_threads})

            def run(self, pcm, vocabulary=None):
                fake.vocabulary.append(vocabulary)
                assert pcm.dtype == np.float32 and pcm.flags["C_CONTIGUOUS"]
                warmup = not pcm.any()
                if fake.fail_transcribe is not None and not warmup:
                    raise fake.fail_transcribe
                fake.concurrent += 1
                fake.max_concurrent = max(fake.max_concurrent, fake.concurrent)
                try:
                    fake.runs.append(len(pcm))
                    return types.SimpleNamespace(text=f" {fake.text} ")
                finally:
                    fake.concurrent -= 1

            def close(self):
                fake.closed.append("session")

        class Model:
            def __init__(self, path, *, backend, device, no_mmap=False):
                self.cpu = None
                if backend == "cpu":
                    assert device is None
                    self.cpu = types.SimpleNamespace(
                        path=path, audio=[], n_threads=None, unloaded=False)
                    fake.cpu.append(self.cpu)
                    self.device = fake.device("cpu", "cpu", "CPU")
                    return
                if fake.fail_load is not None:
                    raise fake.fail_load
                fake.loaded.append((path, backend, device))
                fake.no_mmap.append(no_mmap)
                self.device = types.SimpleNamespace(
                    kind=fake.load_kind, description=device.description,
                    name=device.name, device_id=device.device_id,
                    device_uuid=device.device_uuid)

            def supports(self, feature):
                return feature == "vocabulary" and fake.takes_vocabulary

            def session(self, *, n_threads):
                if self.cpu is not None:
                    return CpuSession(self.cpu, n_threads)
                return Session(n_threads)

            def close(self):
                if self.cpu is not None:
                    self.cpu.unloaded = True
                    return
                fake.closed.append("model")

        self.module = types.SimpleNamespace(
            Model=Model, backends=lambda: list(fake.devices),
            set_log_callback=self._set_log_callback)

    @staticmethod
    def device(kind, device_type, description, device_id=None, uuid=None,
               memory_total=8 << 30, memory_free=0):
        return types.SimpleNamespace(kind=kind, device_type=device_type,
                                     description=description, name=description,
                                     device_id=device_id, device_uuid=uuid,
                                     memory_total=memory_total,
                                     memory_free=memory_free)

    def _set_log_callback(self, handler):
        self.log_handler = handler


@pytest.fixture
def fake_tc(monkeypatch):
    fake = FakeTc()
    monkeypatch.setitem(sys.modules, "transcribe_cpp", fake.module)
    # Re-import the engine module against this fake: drop it from the
    # module cache and from the package's attributes.
    import verbal_code

    monkeypatch.delitem(sys.modules, "verbal_code.tcpp_engine", raising=False)
    monkeypatch.delattr(verbal_code, "tcpp_engine", raising=False)
    return fake


@pytest.fixture(autouse=True)
def in_process_engine(monkeypatch):
    """These tests run tcpp_engine.Engine in-process against the fake
    library; tests/test_tcpp_worker.py covers the worker process."""
    import importlib

    from verbal_code.transcriber import TranscribeCppTranscriber

    def engine(*args, **kwargs):
        return importlib.import_module("verbal_code.tcpp_engine").Engine(
            *args, **kwargs)

    monkeypatch.setattr(TranscribeCppTranscriber, "engine_factory",
                        staticmethod(engine))


@pytest.fixture
def fake_cpu(fake_tc):
    """The models loaded on the CPU, in order (MCC-260)."""
    return fake_tc.cpu


@pytest.fixture
def model_file(monkeypatch, tmp_path):
    """A verified fake GGUF under the allow-list's default model name."""
    entry = GgufModel(repo="example/x", revision="a" * 40,
                      filename="parakeet-fake.gguf", size=len(PAYLOAD),
                      sha256=hashlib.sha256(PAYLOAD).hexdigest())
    monkeypatch.setattr(gguf_models, "GGUF_MODELS",
                        {"parakeet-tdt-0.6b-v2": entry})
    (tmp_path / entry.filename).write_bytes(PAYLOAD)
    monkeypatch.setattr(gguf_models, "DEFAULT_GGUF_CACHE_DIR", str(tmp_path))
    return str(tmp_path / entry.filename)


def _transcriber(**kwargs):
    from verbal_code.transcriber import create_transcriber

    return create_transcriber({"stt": {"engine": "transcribe_cpp", **kwargs}})


class TestVocabularyHints:
    """The dictionary's terms as hints (MCC-253)."""

    AUDIO = np.ones(16000, np.float32)

    def _dictate(self, terms, **tcpp):
        t = _transcriber(transcribe_cpp=tcpp)
        t.vocabulary = lambda: list(terms)
        t.transcribe_batch(self.AUDIO)
        return t

    def test_terms_are_passed(self, fake_tc, model_file):
        self._dictate(["Liatrio", "Kubernetes"])
        assert fake_tc.vocabulary[-1] == ["Liatrio", "Kubernetes"]

    def test_an_edit_counts_on_the_next_dictation(self, fake_tc, model_file,
                                                  tmp_path):
        from verbal_code.app import dictionary_terms
        from verbal_code.dictionary import DictionaryStore

        store = DictionaryStore(str(tmp_path / "dictionary.json"))
        store.add("Liatrio", variants=["lee at treo"])
        t = _transcriber()
        t.vocabulary = lambda: dictionary_terms(store)
        t.transcribe_batch(self.AUDIO)
        assert fake_tc.vocabulary[-1] == ["Liatrio"]  # not its variants
        store.add("Kubernetes")
        store.add("Candidate", enabled=False)
        t.transcribe_batch(self.AUDIO)
        assert fake_tc.vocabulary[-1] == ["Kubernetes", "Liatrio"]

    def test_the_cpu_fallback_gets_them_too(self, fake_tc, model_file):
        fake_tc.fail_transcribe = RuntimeError("vk::DeviceLostError")
        t = self._dictate(["Liatrio"])
        assert t.device == "cpu" and len(fake_tc.cpu) == 1
        assert fake_tc.vocabulary[-1] == ["Liatrio"]

    def test_the_setting_turns_them_off(self, fake_tc, model_file):
        self._dictate(["Liatrio"], vocabulary_hints=False)
        assert fake_tc.vocabulary[-1] is None

    def test_unsupported_model_runs_without_and_says_so_once(
            self, fake_tc, model_file, caplog):
        fake_tc.takes_vocabulary = False
        with caplog.at_level(logging.INFO):
            t = self._dictate(["Liatrio"])
            t.transcribe_batch(self.AUDIO)
        assert fake_tc.vocabulary[-1] is None
        assert t.device == "vulkan"
        assert caplog.text.count("takes no vocabulary hints") == 1

    def test_a_bad_term_or_dictionary_is_not_a_gpu_failure(
            self, fake_tc, model_file, caplog):
        t = self._dictate(["Good", "bad\0term", "  "])
        assert fake_tc.vocabulary[-1] == ["Good"]
        t.vocabulary = lambda: 1 / 0
        assert t.transcribe_batch(self.AUDIO) == fake_tc.text
        assert t.device == "vulkan"

    def test_terms_are_never_logged(self, fake_tc, model_file, caplog):
        with caplog.at_level(logging.DEBUG):
            self._dictate(["Liatrio"])
            # What transcribe.cpp 0.6.0 prints for a term it can't write.
            fake_tc.log_handler(2, "parakeet: vocabulary term 'o'neil@example.com'"
                                   " has characters the model cannot write; skipped")
        assert "Liatrio" not in caplog.text and "neil" not in caplog.text
        assert "vocabulary term '...' has characters" in caplog.text


class TestLoad:
    def test_loads_the_verified_file_on_the_discrete_vulkan_gpu(
            self, fake_tc, model_file):
        t = _transcriber()
        t.load_model()
        path, backend, device = fake_tc.loaded[0]
        assert (path, backend) == (model_file, "vulkan")
        assert device.device_type == "gpu" and "9060" in device.description
        assert t.device == "vulkan"

    def test_weights_are_memory_mapped(self, fake_tc, model_file):
        # MCC-239: passed explicitly, and never True.
        _transcriber().load_model()
        assert fake_tc.no_mmap == [False]

    def test_no_mmap_in_the_environment_is_warned_about(
            self, fake_tc, model_file, monkeypatch, caplog):
        monkeypatch.setenv("TRANSCRIBE_NO_MMAP", "1")
        _transcriber().load_model()
        assert "TRANSCRIBE_NO_MMAP is set" in caplog.text

    def test_sessions_use_two_threads_by_default(self, fake_tc, model_file):
        _transcriber().load_model()
        assert fake_tc.sessions == [{"n_threads": 2}]

    def test_threads_are_configurable(self, fake_tc, model_file):
        _transcriber(transcribe_cpp={"n_threads": 4}).load_model()
        assert fake_tc.sessions == [{"n_threads": 4}]

    def test_one_warm_up_runs_before_load_returns(self, fake_tc, model_file):
        _transcriber().load_model()
        assert fake_tc.runs == [16000]  # one second of silence

    def test_opens_exactly_the_recorded_device(self, fake_tc, model_file):
        from verbal_code import vulkan

        with open(vulkan.STAMP_FILE, "w") as f:
            f.write("version=0.1.0\nvulkan_device=igpu-uuid\n")
        fake_tc.devices[0] = FakeTc.device(
            "vulkan", "igpu", "AMD Radeon Graphics (RADV RENOIR)", uuid="igpu-uuid")
        _transcriber().load_model()
        assert fake_tc.loaded[0][2].device_uuid == "igpu-uuid"

    def test_a_recorded_device_that_is_gone_falls_back_naming_it(
            self, fake_tc, model_file, fake_cpu):
        from verbal_code import vulkan

        with open(vulkan.STAMP_FILE, "w") as f:
            f.write("vulkan_device=00000000-0300-0000-0000-000000000000\n")
        t = _transcriber()
        t.load_model()
        assert fake_tc.loaded == []
        assert t.device == "cpu" and len(fake_cpu) == 1
        assert t.fallback_reason == (
            "Vulkan device 00000000-0300-0000-0000-000000000000 not found")

    def test_no_vulkan_gpu_falls_back(self, fake_tc, model_file, fake_cpu):
        fake_tc.devices = [FakeTc.device("cpu", "cpu", "CPU")]
        t = _transcriber()
        t.load_model()
        assert fake_tc.loaded == []
        assert t.device == "cpu" and t.fallback_reason.startswith("no Vulkan GPU")
        assert fake_cpu[0].path == model_file  # the same file

    def test_a_model_that_lands_off_vulkan_falls_back(
            self, fake_tc, model_file, fake_cpu):
        fake_tc.load_kind = "cpu"
        t = _transcriber()
        t.load_model()
        assert fake_tc.closed == ["model"]
        assert t.device == "cpu" and "not Vulkan" in t.fallback_reason

    def test_a_file_that_fails_its_check_is_never_loaded(
            self, fake_tc, model_file):
        with open(model_file, "wb") as f:
            f.write(b"X" * len(PAYLOAD))
        with pytest.raises(gguf_models.GgufVerificationError):
            _transcriber().load_model()
        assert fake_tc.loaded == []
        assert not os.path.exists(model_file)


class TestTranscribe:
    def test_batch_returns_stripped_text(self, fake_tc, model_file):
        t = _transcriber()
        t.load_model()
        assert t.transcribe_batch(np.zeros(32000, np.float32)) == \
            "Hello from the GPU."

    def test_lazy_load_on_first_transcription(self, fake_tc, model_file):
        t = _transcriber()
        assert t.transcribe_batch(np.zeros(16000, np.float32))
        assert len(fake_tc.loaded) == 1

    def test_pieces_of_up_to_30_s(self, fake_tc, model_file):
        # MCC-243: a 26-29 s dictation stays whole (cutting it at 25 s lost
        # words); a longer one is cut at a quiet point into pieces <= 30 s.
        t = _transcriber()
        t.load_model()
        fake_tc.runs.clear()
        t.transcribe_batch(np.full(int(16000 * 29.5), 0.1, np.float32))
        assert fake_tc.runs == [int(16000 * 29.5)]
        fake_tc.runs.clear()
        t.transcribe_batch(np.full(16000 * 70, 0.1, np.float32))
        assert len(fake_tc.runs) == 3 and max(fake_tc.runs) <= 16000 * 30
        assert sum(fake_tc.runs) == 16000 * 70

    def test_too_short_is_empty(self, fake_tc, model_file):
        t = _transcriber()
        t.load_model()
        assert t.transcribe_batch(np.zeros(100, np.float32)) == ""

    def test_one_compute_call_at_a_time(self, fake_tc, model_file):
        t = _transcriber()
        t.load_model()
        threads = [threading.Thread(
            target=t.transcribe_batch, args=(np.zeros(16000, np.float32),))
            for _ in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert fake_tc.max_concurrent == 1

    def test_transcript_text_is_never_logged(self, fake_tc, model_file, caplog):
        fake_tc.text = "my secret passphrase"
        caplog.set_level(logging.DEBUG, logger="verbal_code")
        t = _transcriber()
        t.load_model()
        t.transcribe_batch(np.zeros(32000, np.float32))
        assert "secret" not in caplog.text


class TestUnload:
    def test_unload_closes_session_then_model(self, fake_tc, model_file):
        t = _transcriber()
        t.load_model()
        t.unload_model()
        assert fake_tc.closed == ["session", "model"]
        t.unload_model()  # twice is harmless
        assert fake_tc.closed == ["session", "model"]

    def test_reload_after_unload(self, fake_tc, model_file):
        t = _transcriber()
        t.load_model()
        t.unload_model()
        t.transcribe_batch(np.zeros(16000, np.float32))
        assert len(fake_tc.loaded) == 2


class TestLibraryLog:
    def test_library_lines_go_to_the_app_logger_at_debug(self, fake_tc, caplog):
        import verbal_code.tcpp_engine  # noqa: F401 — installs the callback

        caplog.set_level(logging.DEBUG, logger="verbal_code")
        fake_tc.log_handler(2, "ggml_vulkan: Found 1 Vulkan devices\n")
        record = caplog.records[-1]
        assert record.name == "verbal_code.transcribe_cpp"
        assert record.levelno == logging.DEBUG
        assert record.getMessage() == "ggml_vulkan: Found 1 Vulkan devices"


class TestDownload:
    def test_is_model_downloaded_and_download(self, model_file, tmp_path):
        t = _transcriber()
        assert t.is_model_downloaded()
        os.remove(model_file)
        assert not t.is_model_downloaded()


class TestWheels:
    def test_pyproject_pins_match(self):
        with open(os.path.join(REPO, "pyproject.toml"), "rb") as f:
            project = tomllib.load(f)["project"]
        extra = project["optional-dependencies"]["transcribe-cpp"]
        assert sorted(extra) == sorted(
            f"{w.distribution}=={tcpp_wheels.VERSION}" for w in tcpp_wheels.WHEELS)
        # Never a core dependency: pip would install it unverified.
        assert not any(d.startswith("transcribe-cpp")
                       for d in project["dependencies"])

    def test_requirements_admit_only_the_pinned_hashes(self):
        lines = tcpp_wheels.requirements().splitlines()
        assert lines == [
            "transcribe-cpp==0.6.0 --hash=sha256:332a5bd73a62b6d63d6b2f06e4b52d9b"
            "3c2322de3674ba34609e75947cfae6b1",
            "transcribe-cpp-native==0.6.0 --hash=sha256:3e3bad2ba39de3ba6ebd3e9b"
            "ee2a7a8bc50cf90e016394ba5be4d9703af90fbb",
        ]

    def test_install_requires_hashes_and_installs_no_dependencies(self):
        calls = []

        def run(cmd, **kwargs):
            calls.append(cmd)
            with open(cmd[-1]) as f:
                assert f.read() == tcpp_wheels.requirements()
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        ok, message = tcpp_wheels.install(run)
        assert ok and "SHA-256 verified" in message
        cmd = calls[0]
        assert {"--require-hashes", "--no-deps", "--only-binary=:all:"} <= set(cmd)
        assert not os.path.exists(cmd[-1])  # the temp file is removed

    def test_hash_mismatch_is_a_clear_message(self):
        def run(cmd, **kwargs):
            return types.SimpleNamespace(
                returncode=1, stdout="",
                stderr="ERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE "
                       "REQUIREMENTS FILE.\n    transcribe-cpp-native==0.6.0")

        ok, message = tcpp_wheels.install(run)
        assert not ok
        assert "did not match its pinned SHA-256" in message

    def test_ensure_skips_when_current(self, monkeypatch):
        monkeypatch.setattr(tcpp_wheels, "installed_versions",
                            lambda: {w.distribution: "0.6.0"
                                     for w in tcpp_wheels.WHEELS})

        def run(cmd, **kwargs):
            raise AssertionError("pip ran")

        assert tcpp_wheels.ensure(run)[0]

    def test_ensure_installs_a_wrong_version(self, monkeypatch):
        monkeypatch.setattr(tcpp_wheels, "installed_versions",
                            lambda: {"transcribe-cpp": "0.5.0",
                                     "transcribe-cpp-native": "0.6.0"})
        ran = []

        def run(cmd, **kwargs):
            ran.append(cmd)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        assert tcpp_wheels.ensure(run)[0] and ran


class TestAppIntegration:
    def test_device_label_says_gpu(self):
        from verbal_code.app import device_label

        assert device_label(types.SimpleNamespace(device="vulkan")) == "GPU"

    def test_n_threads_bounds(self):
        from verbal_code.app import _assert_numeric_values

        _assert_numeric_values({"stt": {"transcribe_cpp": {"n_threads": 2}}})
        for bad in (0, 65, 1.5, True):
            with pytest.raises(SystemExit):
                _assert_numeric_values({"stt": {"transcribe_cpp": {"n_threads": bad}}})

    def test_requires_16_khz(self):
        from verbal_code.app import _assert_sample_rate_supported

        _assert_sample_rate_supported({"audio": {"sample_rate": 16000}})
        with pytest.raises(SystemExit):
            _assert_sample_rate_supported({"audio": {"sample_rate": 48000}})

    def test_the_model_menu_offers_pinned_files(self):
        from verbal_code.transcriber import AVAILABLE_MODELS

        assert AVAILABLE_MODELS["transcribe_cpp"] == ["parakeet-tdt-0.6b-v2"]
        assert set(AVAILABLE_MODELS["transcribe_cpp"]) <= set(gguf_models.GGUF_MODELS)


class TestCpuFallback:
    """MCC-233: the fallback, to the same model on the CPU."""

    def test_a_failed_load_falls_back_and_asks_for_one_notice(
            self, fake_tc, model_file, fake_cpu):
        fake_tc.fail_load = RuntimeError("vk::DeviceLostError\ndetails")
        t = _transcriber(cpu_threads=4)
        t.load_model()
        assert t.device == "cpu" and t.compute_type == "Q8_0"
        assert t.fallback_reason == ("GPU load failed (RuntimeError: "
                                     "vk::DeviceLostError)")
        assert t.fallback_notify and t.gpu_retry_pending
        assert fake_cpu[0].n_threads == 4
        assert t.transcribe_batch(np.zeros(16000, np.float32)) == \
            "Hello from the CPU."
        # Unloaded and reloaded for the same cause: no second notice.
        t.fallback_notify = False  # the app consumed it
        t.unload_model()
        t.load_model()
        assert not t.fallback_notify

    def test_a_failure_mid_dictation_retries_the_same_audio_on_the_cpu(
            self, fake_tc, model_file, fake_cpu):
        t = _transcriber()
        t.load_model()
        assert t.device == "vulkan"
        fake_tc.fail_transcribe = RuntimeError("ggml_vulkan: device lost")
        audio = np.ones(24000, np.float32)
        assert t.transcribe_batch(audio) == "Hello from the CPU."
        assert fake_cpu[0].audio == [24000]
        assert t.device == "cpu" and t.fallback_notify
        assert "GPU transcription failed" in t.fallback_reason
        assert fake_tc.closed == ["session", "model"]

    def test_gpu_required_raises_and_loads_nothing(
            self, fake_tc, model_file, fake_cpu):
        from verbal_code.transcriber import GpuRequiredError

        fake_tc.fail_load = RuntimeError("no device")
        t = _transcriber(transcribe_cpp={"gpu_required": True})
        with pytest.raises(GpuRequiredError, match="no device"):
            t.load_model()
        assert fake_cpu == []
        # Mid-dictation too: nothing on the CPU.
        fake_tc.fail_load = None
        t.load_model()
        fake_tc.fail_transcribe = RuntimeError("device lost")
        with pytest.raises(GpuRequiredError):
            t.transcribe_batch(np.ones(16000, np.float32))
        assert fake_cpu == []
        # The next dictation tries the GPU again.
        fake_tc.fail_transcribe = None
        assert t.transcribe_batch(np.ones(16000, np.float32)) == \
            "Hello from the GPU."

    def test_device_cpu_runs_there_without_a_notice(
            self, fake_tc, model_file, fake_cpu):
        t = _transcriber(transcribe_cpp={"device": "cpu"})
        t.load_model()
        assert t.device == "cpu" and fake_tc.loaded == []
        assert not t.fallback_notify and t.fallback_reason is None

    def test_retry_moves_back_and_frees_the_cpu_model(
            self, fake_tc, model_file, fake_cpu):
        fake_tc.fail_load = RuntimeError("busy")
        t = _transcriber()
        t.load_model()
        fake_tc.fail_load = None
        assert t.retry_gpu()
        assert t.device == "vulkan" and t.fallback_reason is None
        assert not t.gpu_retry_pending and fake_cpu[0].unloaded
        assert t.transcribe_batch(np.ones(16000, np.float32)) == \
            "Hello from the GPU."

    def test_a_failed_retry_stays_on_the_cpu_and_stops_retrying(
            self, fake_tc, model_file, fake_cpu):
        fake_tc.fail_load = RuntimeError("busy")
        t = _transcriber()
        t.load_model()
        assert not t.retry_gpu()
        assert t.device == "cpu" and not t.gpu_retry_pending
        assert "GPU retry failed" in t.fallback_reason
        assert not fake_cpu[0].unloaded
        assert not t.retry_gpu()  # no more attempts

    def test_retry_swaps_only_when_the_cpu_model_is_still_loaded(
            self, fake_tc, model_file, fake_cpu, monkeypatch):
        fake_tc.fail_load = RuntimeError("busy")
        t = _transcriber()
        t.load_model()
        fake_tc.fail_load = None
        build = t._build_engine

        def unload_meanwhile(backend="vulkan"):
            engine = build(backend)
            t.unload_model()  # e.g. an idle release while the GPU model built
            return engine

        monkeypatch.setattr(t, "_build_engine", unload_meanwhile)
        assert not t.retry_gpu()
        assert t._engine is None and "model" in fake_tc.closed

    def test_a_failure_on_the_cpu_too_is_reported(
            self, fake_tc, model_file, fake_cpu):
        fake_tc.fail_load = RuntimeError("busy")
        fake_tc.fail_cpu = RuntimeError("out of memory")
        t = _transcriber()
        t.load_model()
        with pytest.raises(RuntimeError, match="out of memory"):
            t.transcribe_batch(np.ones(16000, np.float32))
        fake_tc.fail_cpu = None  # not a crash: the model is still loaded
        assert t.transcribe_batch(np.ones(16000, np.float32)) == \
            "Hello from the CPU."
        assert len(fake_cpu) == 1

    def test_long_audio_is_cut_on_the_cpu_too(
            self, fake_tc, model_file, fake_cpu):
        t = _transcriber(transcribe_cpp={"device": "cpu"})
        assert t.transcribe_batch(np.full(16000 * 70, 0.1, np.float32)) == \
            " ".join(["Hello from the CPU."] * 3)
        assert max(fake_cpu[0].audio) <= 16000 * 30

    def test_device_validation(self):
        from verbal_code.app import _assert_tcpp_device

        _assert_tcpp_device({"stt": {"transcribe_cpp": {"device": "cpu"}}})
        for bad in ({"device": "vulkan"}, {"gpu_required": "yes"},
                    {"device": "cpu", "gpu_required": True}):
            with pytest.raises(SystemExit):
                _assert_tcpp_device({"stt": {"transcribe_cpp": bad}})


class TestAppFallback:
    """The app's side (MCC-233): the tray and one notice per move."""

    def _app(self, transcriber):
        from tests.test_app_dictation import _make_app, _speech

        app = _make_app(_speech(), transcriber)
        app._gpu_retry_lock = threading.Lock()
        return app, _speech

    def test_mid_dictation_failure_types_the_text_and_notifies_per_move(
            self, fake_tc, model_file, fake_cpu):
        from tests.test_app_dictation import _FakeCapture

        t = _transcriber()
        t.load_model()
        fake_tc.fail_transcribe = RuntimeError("device lost")
        app, speech = self._app(t)
        # The retry runs on the dictation thread here, not a new one.
        app._schedule_gpu_retry = lambda: (
            t.gpu_retry_pending and app._retry_gpu())

        def dictate():
            app.capture = _FakeCapture(speech())
            app._recording = True
            app._on_dictation_stop()
            return [n for n in app.tray.notifications if "running on the CPU" in n]

        assert dictate() == ["Parakeet is running on the CPU: GPU transcription "
                             "failed (RuntimeError: device lost) (run "
                             "verbal-code --doctor)"]
        assert app.injector.injected == ["Hello from the CPU. "]
        # The retry after it loaded the GPU model again (it loads fine)...
        assert t.device == "vulkan"
        assert app.tray.notifications[-1] == "Parakeet is back on the GPU"
        # ...which fails again: a second move, a second notice, and no more
        # retries until the model reloads.
        assert len(dictate()) == 2
        assert t.device == "cpu" and not t.gpu_retry_pending
        assert app.tray.device == "CPU"
        assert len(dictate()) == 2  # staying on the CPU: no new notice
        assert app.injector.injected[-1] == "Hello from the CPU. "

    def test_retry_after_a_dictation_moves_back_to_the_gpu(
            self, fake_tc, model_file, fake_cpu):
        fake_tc.fail_load = RuntimeError("busy")
        t = _transcriber()
        t.load_model()
        fake_tc.fail_load = None
        app, _ = self._app(t)
        app._recording = app._processing = False
        app._retry_gpu()
        assert t.device == "vulkan" and app.tray.device == "GPU"
        assert app.tray.notifications[-1] == "Parakeet is back on the GPU"

    def test_gpu_required_leaves_the_error_state(
            self, fake_tc, model_file, fake_cpu):
        t = _transcriber(transcribe_cpp={"gpu_required": True})
        fake_tc.fail_transcribe = RuntimeError("device lost")
        app, _ = self._app(t)
        app._on_dictation_stop()
        assert app.injector.injected == []
        assert app.tray.states[-1] == "error" and app.tray.device == "none"
        assert "GPU required but unavailable" in app.tray.notifications[-1]


MIB = 1024 * 1024


def _sysfs(free_mib, total_mib=16304, pci="0000:12:00.0"):
    """The amdgpu VRAM counters of the fake RX at ``pci``."""
    from verbal_code import vulkan

    base = os.path.join(vulkan.SYSFS_ROOT, "bus/pci/devices", pci)
    os.makedirs(base, exist_ok=True)
    for name, value in (("total", total_mib), ("used", total_mib - free_mib)):
        with open(os.path.join(base, f"mem_info_vram_{name}"), "w") as f:
            f.write(f"{value * MIB}\n")


class TestFootprintAndVram:
    """MCC-241: measured footprint, and free VRAM checked before a load."""

    def test_footprint_is_the_measured_one(self):
        from verbal_code.transcriber import model_footprint

        host, vram = model_footprint("parakeet-tdt-0.6b-v2", on_gpu=True)
        assert host == 150 * MIB and vram == (910 + 128) * MIB
        assert model_footprint("parakeet-tdt-0.6b-v2", on_gpu=False) == (
            1250 * MIB, 0)

    def test_tray_label(self):
        from verbal_code.transcriber import footprint_label

        assert footprint_label("parakeet-tdt-0.6b-v2", True) == (
            "~160 MB RAM, ~1.1 GB VRAM")

    def test_too_little_free_vram_falls_back_naming_both_amounts(
            self, fake_tc, model_file, fake_cpu):
        _sysfs(free_mib=600)
        t = _transcriber()
        t.load_model()
        assert fake_tc.loaded == []  # never tried
        assert t.device == "cpu" and t.fallback_notify
        assert t.fallback_reason.startswith(
            "not enough free VRAM for Parakeet on the GPU (600 MiB free, "
            "~1038 MiB needed)")

    def test_gpu_required_stops_with_the_same_message(
            self, fake_tc, model_file, fake_cpu):
        from verbal_code.transcriber import GpuRequiredError

        _sysfs(free_mib=600)
        t = _transcriber(transcribe_cpp={"gpu_required": True})
        with pytest.raises(GpuRequiredError,
                           match=r"not enough free VRAM .*600 MiB free"):
            t.load_model()
        assert fake_cpu == []

    def test_enough_free_vram_loads(self, fake_tc, model_file):
        _sysfs(free_mib=12729)
        t = _transcriber()
        t.load_model()
        assert t.device == "vulkan"

    def test_without_sysfs_the_vulkan_budget_is_used(
            self, fake_tc, model_file, fake_cpu):
        fake_tc.devices[1].memory_free = 300 * MIB
        t = _transcriber()
        t.load_model()
        assert "300 MiB free" in t.fallback_reason

    def test_unknown_free_vram_lets_the_load_go_ahead(self, fake_tc, model_file):
        t = _transcriber()  # no sysfs counters, no budget
        t.load_model()
        assert t.device == "vulkan"

    def test_retry_waits_for_the_vram_and_then_moves(
            self, fake_tc, model_file, fake_cpu):
        _sysfs(free_mib=600)
        t = _transcriber()
        t.load_model()
        assert not t.retry_gpu()  # still short: keep trying
        assert t.gpu_retry_pending and t.device == "cpu"
        _sysfs(free_mib=4000)  # Ollama let its model go
        assert t.retry_gpu()
        assert t.device == "vulkan" and fake_cpu[0].unloaded


class TestSysfsFreeVram:
    def test_reads_the_amdgpu_counters(self):
        from verbal_code import vulkan

        _sysfs(free_mib=1000)
        assert vulkan.free_vram("0000:12:00.0") == 1000 * MIB
        assert vulkan.free_vram("0000:03:00.0") is None
        assert vulkan.free_vram(None) is None


class TestMemoryEvents:
    """MCC-240: worker start and crash write the "Memory …" line."""

    def test_start_and_retry_report(self, fake_tc, model_file, fake_cpu):
        events = []
        t = _transcriber()
        t.on_memory_event = events.append
        t.load_model()
        assert events == ["after worker start"]
        fake_tc.fail_transcribe = RuntimeError("lost")
        t.transcribe_batch(np.ones(16000, np.float32))
        # Not a crash, so no line for it; the CPU worker's start is one.
        assert events == ["after worker start"] * 2
        fake_tc.fail_transcribe = None
        t.retry_gpu()
        assert events == ["after worker start"] * 3

    def test_a_crash_reports(self, fake_tc, model_file, fake_cpu):
        class Crashed(RuntimeError):
            crashed = True

        events = []
        t = _transcriber()
        t.on_memory_event = events.append
        t.load_model()
        fake_tc.fail_transcribe = Crashed("the transcribe.cpp worker stopped")
        t.transcribe_batch(np.ones(16000, np.float32))
        assert events == ["after worker start", "after worker crash",
                          "after worker start"]

    def test_a_failing_listener_never_fails_the_load(self, fake_tc, model_file):
        def boom(event):
            raise RuntimeError("no /proc")

        t = _transcriber()
        t.on_memory_event = boom
        t.load_model()
        assert t.device == "vulkan"

    def test_the_app_wires_the_line(self, fake_tc, model_file, caplog):
        from verbal_code.app import watch_memory

        caplog.set_level("INFO", logger="verbal_code")
        t = _transcriber()
        watch_memory(t, ("transcribe_cpp", "parakeet-tdt-0.6b-v2"))
        t.load_model()
        line = next(r.getMessage() for r in caplog.records
                    if r.getMessage().startswith("Memory after worker start"))
        assert "engine=transcribe_cpp" in line and "device=vulkan daemon pss=" in line
        assert "| worker" in line


class TestIdleRelease:
    """MCC-236: the release closes the engine (in the app: ends the worker),
    and the next hotkey press reloads it while recording runs."""

    def test_release_then_a_dictation_reloads_without_losing_audio(
            self, fake_tc, model_file, fake_cpu):
        from tests.test_idle_release import _app, _dictate, _speech

        t = _transcriber()
        t.load_model()
        app = _app(t)
        app._on_idle_timeout()
        assert app._released and t._engine is None
        assert fake_tc.closed == ["session", "model"]
        _dictate(app)
        assert len(fake_tc.loaded) == 2  # reloaded on the hotkey press
        # The whole recording reached the engine, none lost to the reload.
        assert fake_tc.runs[-1] == len(_speech())
        assert app.injector.injected == ["Hello from the GPU. "]
        assert not app._released
        app._cancel_idle_timer()


class _GatedModelLoad:
    """Holds the fake library's Model() until ``gate`` is set: a worker
    whose start and load are slow (MCC-237)."""

    def __init__(self, fake_tc, gate):
        self.started = threading.Event()
        original = fake_tc.module.Model
        outer = self

        class Model(original):
            def __init__(self, *args, **kwargs):
                outer.started.set()
                assert gate.wait(5)
                super().__init__(*args, **kwargs)

        fake_tc.module.Model = Model


class TestPressWhileReleased:
    """MCC-237: the press starts the load while the audio records."""

    def _released_app(self, fake_tc):
        from tests.test_idle_release import _app

        t = _transcriber()
        t.load_model()
        app = _app(t)
        app._on_idle_timeout()
        assert app._released
        return app, t

    def test_recording_starts_while_the_load_runs(self, fake_tc, model_file):
        from tests.test_app_dictation import _FakeCapture
        from tests.test_idle_release import _speech

        app, t = self._released_app(fake_tc)
        gate = threading.Event()
        load = _GatedModelLoad(fake_tc, gate)
        app.capture = _FakeCapture(_speech())
        app._on_dictation_start()
        # The press returned with the microphone open and the load running.
        assert app.capture.started
        assert load.started.wait(5) and not gate.is_set()
        # A short dictation: released before the load finishes. It waits,
        # then transcribes everything that was recorded.
        stopper = threading.Thread(target=app._on_dictation_stop)
        stopper.start()
        stopper.join(timeout=0.2)
        assert stopper.is_alive() and app.injector.injected == []
        gate.set()
        stopper.join(timeout=5)
        assert fake_tc.runs[-1] == len(_speech())
        assert app.injector.injected == ["Hello from the GPU. "]
        assert t.device == "vulkan"
        app._cancel_idle_timer()

    def test_a_failed_load_is_transcribed_by_the_cpu_fallback(
            self, fake_tc, model_file, fake_cpu):
        from tests.test_app_dictation import _FakeCapture
        from tests.test_idle_release import _speech

        app, t = self._released_app(fake_tc)
        fake_tc.fail_load = RuntimeError("vk::DeviceLostError")
        app.capture = _FakeCapture(_speech())
        app._on_dictation_start()
        app._on_dictation_stop()
        assert app.injector.injected == ["Hello from the CPU. "]
        assert t.device == "cpu" and fake_cpu[0].audio == [len(_speech())]
        app._cancel_idle_timer()
