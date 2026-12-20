"""The transcribe_cpp engine (MCC-231), against a fake ``transcribe_cpp``
module: no Vulkan, no native library, no model file."""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import threading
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
        fake = self

        class Session:
            def __init__(self, n_threads):
                fake.sessions.append({"n_threads": n_threads})

            def run(self, pcm):
                assert pcm.dtype == np.float32 and pcm.flags["C_CONTIGUOUS"]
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
            def __init__(self, path, *, backend, device):
                fake.loaded.append((path, backend, device))
                self.device = types.SimpleNamespace(
                    kind=fake.load_kind, description=device.description,
                    name=device.name, device_id=device.device_id,
                    device_uuid=device.device_uuid)

            def session(self, *, n_threads):
                return Session(n_threads)

            def close(self):
                fake.closed.append("model")

        self.module = types.SimpleNamespace(
            Model=Model, backends=lambda: list(fake.devices),
            set_log_callback=self._set_log_callback)

    @staticmethod
    def device(kind, device_type, description, device_id=None, uuid=None,
               memory_total=8 << 30):
        return types.SimpleNamespace(kind=kind, device_type=device_type,
                                     description=description, name=description,
                                     device_id=device_id, device_uuid=uuid,
                                     memory_total=memory_total)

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


class TestLoad:
    def test_loads_the_verified_file_on_the_discrete_vulkan_gpu(
            self, fake_tc, model_file):
        t = _transcriber()
        t.load_model()
        path, backend, device = fake_tc.loaded[0]
        assert (path, backend) == (model_file, "vulkan")
        assert device.device_type == "gpu" and "9060" in device.description
        assert t.device == "vulkan"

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

    def test_a_recorded_device_that_is_gone_is_named(self, fake_tc, model_file):
        from verbal_code import vulkan
        from verbal_code.tcpp_engine import NoVulkanDevice

        with open(vulkan.STAMP_FILE, "w") as f:
            f.write("vulkan_device=00000000-0300-0000-0000-000000000000\n")
        with pytest.raises(NoVulkanDevice, match="Vulkan device 00000000-0300-"
                                                 "0000-0000-000000000000 not found"):
            _transcriber().load_model()
        assert fake_tc.loaded == []

    def test_no_vulkan_gpu_fails_clearly(self, fake_tc, model_file):
        fake_tc.devices = [FakeTc.device("cpu", "cpu", "CPU")]
        from verbal_code.tcpp_engine import NoVulkanDevice

        with pytest.raises(NoVulkanDevice, match="no Vulkan GPU"):
            _transcriber().load_model()
        assert fake_tc.loaded == []

    def test_a_model_that_lands_off_vulkan_is_refused(self, fake_tc, model_file):
        fake_tc.load_kind = "cpu"
        from verbal_code.tcpp_engine import NoVulkanDevice

        with pytest.raises(NoVulkanDevice, match="not Vulkan"):
            _transcriber().load_model()
        assert fake_tc.closed == ["model"]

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
        tomllib = pytest.importorskip("tomllib")  # Python 3.11+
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
        assert "rest of Verbal Code is unaffected" in message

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

        _assert_sample_rate_supported("transcribe_cpp",
                                      {"audio": {"sample_rate": 16000}})
        with pytest.raises(SystemExit):
            _assert_sample_rate_supported("transcribe_cpp",
                                          {"audio": {"sample_rate": 48000}})

    def test_in_the_model_menu_and_gpu_capable(self):
        from verbal_code import gpu
        from verbal_code.transcriber import AVAILABLE_MODELS

        assert AVAILABLE_MODELS["transcribe_cpp"] == ["parakeet-tdt-0.6b-v2"]
        assert "transcribe_cpp" in gpu.GPU_CAPABLE_ENGINES
        assert set(AVAILABLE_MODELS["transcribe_cpp"]) <= set(gguf_models.GGUF_MODELS)
