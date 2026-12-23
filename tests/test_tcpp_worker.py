"""The transcribe.cpp worker process (MCC-235).

These run a real worker (``python -m verbal_code.tcpp_worker``) against a
fake ``transcribe_cpp`` module put first on its PYTHONPATH, so no GPU and
no real library is involved. Behaviour is chosen by environment variables
the fake reads.
"""

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

from verbal_code.tcpp_worker import WorkerCrashed, WorkerEngine, WorkerError

UUID = "00000000-1200-0000-0000-000000000000"

FAKE_LIBRARY = '''
import os, sys, time, types

print("ggml_vulkan: Found 1 Vulkan devices", file=sys.stderr)  # import noise
print("stray stdout from the library")  # must not corrupt the protocol
_handler = None


def set_log_callback(handler):
    global _handler
    _handler = handler


def backends():
    return [types.SimpleNamespace(
        kind="vulkan", device_type="gpu", description="Fake GPU (RADV)",
        name="Fake GPU", device_id=None,
        device_uuid="00000000-1200-0000-0000-000000000000",
        memory_total=8 << 30, memory_free=0)]


class _Session:
    def __init__(self, where):
        self.where = where

    def run(self, pcm, vocabulary=None):
        if pcm.any():
            if os.environ.get("FAKE_TC_SLOW"):
                time.sleep(30)
            if os.environ.get("FAKE_TC_FAIL_RUN"):
                raise RuntimeError("vk::DeviceLostError")
        if _handler:
            _handler(2, "fake: ran %d samples" % len(pcm))
        hints = " with " + ", ".join(vocabulary) if vocabulary else ""
        return types.SimpleNamespace(
            text=" heard %d samples%s%s " % (len(pcm), self.where, hints))

    def close(self):
        pass


class Model:
    def __init__(self, path, *, backend, device, no_mmap=False):
        if os.environ.get("FAKE_TC_FAIL_LOAD"):
            raise RuntimeError("fake load failure")
        self.device = device or types.SimpleNamespace(
            kind="cpu", description="CPU", device_uuid=None, device_id=None)
        self.where = " on the CPU" if backend == "cpu" else ""

    def supports(self, feature):
        return feature == "vocabulary"

    def session(self, n_threads):
        return _Session(self.where)

    def close(self):
        pass
'''


@pytest.fixture
def worker_env(tmp_path):
    """An environment whose PYTHONPATH puts the fake library first."""
    lib = tmp_path / "fakelib"
    lib.mkdir()
    (lib / "transcribe_cpp.py").write_text(FAKE_LIBRARY)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(lib), repo])
    for key in ("FAKE_TC_SLOW", "FAKE_TC_FAIL_RUN", "FAKE_TC_FAIL_LOAD"):
        env.pop(key, None)
    return env


def _engine(env, **kwargs):
    return WorkerEngine(str(__file__), device_uuid=UUID, env=env, **kwargs)


def _gone(pid, timeout=10.0):
    """Whether ``pid`` exits (or is reaped) within ``timeout``."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with open(f"/proc/{pid}/stat") as f:
                if f.read().rpartition(")")[2].split()[0] == "Z":
                    return True
        except FileNotFoundError:
            return True
        time.sleep(0.05)
    return False


class TestWorkerEngine:
    def test_loads_transcribes_and_exits_on_close(self, worker_env):
        engine = _engine(worker_env)
        engine.load()
        assert engine.loaded and "Fake GPU" in engine.device
        pid = engine.pid
        assert engine.transcribe(np.ones(16000, np.float32)) == "heard 16000 samples"
        engine.close()
        assert not engine.loaded and _gone(pid)

    def test_worker_logs_reach_the_daemon_log(self, worker_env, caplog):
        caplog.set_level("DEBUG", logger="verbal_code")
        engine = _engine(worker_env)
        engine.load()
        engine.transcribe(np.ones(1600, np.float32))
        engine.close()
        names = {r.name for r in caplog.records}
        assert "verbal_code.transcribe_cpp" in names  # the library's log
        assert any("Found 1 Vulkan devices" in r.getMessage()
                   for r in caplog.records)  # captured import output
        assert any("model on Fake GPU" in r.getMessage() for r in caplog.records)
        # The transcript itself never appears in the log.
        assert not any("heard" in r.getMessage() for r in caplog.records)

    def test_a_load_failure_comes_back_with_its_type(self, worker_env):
        worker_env["FAKE_TC_FAIL_LOAD"] = "1"
        engine = _engine(worker_env)
        with pytest.raises(WorkerError, match="fake load failure") as info:
            engine.load()
        assert info.value.kind == "RuntimeError"
        assert engine.pid is None  # the worker was stopped

    def test_a_vram_shortfall_keeps_its_flags(self, worker_env, tmp_path):
        # 2 GiB needed; the fake device reports nothing, sysfs isn't read
        # for it (no PCI address), so the load goes ahead...
        engine = _engine(worker_env, vram_need=2 << 30)
        engine.load()
        engine.close()
        # ...while a device with a small budget is refused.
        lib = tmp_path / "fakelib" / "transcribe_cpp.py"
        lib.write_text(lib.read_text().replace("memory_free=0",
                                               "memory_free=1 << 30"))
        engine = _engine(worker_env, vram_need=2 << 30)
        with pytest.raises(WorkerError) as info:
            engine.load()
        assert info.value.kind == "NotEnoughVram"
        assert info.value.vram_shortfall and info.value.plain_reason
        assert "1024 MiB free, ~2048 MiB needed" in str(info.value)

    def test_killing_the_worker_mid_call_raises_crashed(self, worker_env):
        worker_env["FAKE_TC_SLOW"] = "1"
        engine = _engine(worker_env)
        engine.load()
        threading.Timer(0.5, os.kill, (engine.pid, signal.SIGKILL)).start()
        with pytest.raises(WorkerCrashed, match="killed by signal 9"):
            engine.transcribe(np.ones(16000, np.float32))
        engine.close()

    def test_the_worker_exits_when_the_daemon_is_killed(self, worker_env, tmp_path):
        script = textwrap.dedent(f"""
            import sys, time
            from verbal_code.tcpp_worker import WorkerEngine
            engine = WorkerEngine({str(__file__)!r}, device_uuid={UUID!r})
            engine.load()
            print(engine.pid, flush=True)
            time.sleep(60)
        """)
        daemon = subprocess.Popen([sys.executable, "-c", script], env=worker_env,
                                  stdout=subprocess.PIPE, text=True)
        try:
            worker = int(daemon.stdout.readline())
            daemon.kill()  # SIGKILL: no cleanup runs in the daemon
            daemon.wait()
            assert _gone(worker, timeout=5)
        finally:
            daemon.kill()
            daemon.stdout.close()


class TestVocabularyHints:
    """The dictionary's terms cross the pipe with each request (MCC-253)."""

    def test_terms_reach_the_worker_per_call(self, worker_env):
        engine = _engine(worker_env)
        engine.load()
        try:
            assert engine.supports_vocabulary
            pcm = np.ones(16000, np.float32)
            assert engine.transcribe(pcm, ["Liatrio", "Zoë"]) == (
                "heard 16000 samples with Liatrio, Zoë")
            assert engine.transcribe(pcm) == "heard 16000 samples"
        finally:
            engine.close()


class TestDaemonNeverImportsTheLibrary:
    def test_load_and_transcribe_in_a_subprocess(self, worker_env):
        script = textwrap.dedent(f"""
            import sys
            import numpy as np
            from verbal_code import gguf_models
            from verbal_code.transcriber import create_transcriber

            gguf_models.ensure_downloaded = lambda name: {str(__file__)!r}
            t = create_transcriber({{"stt": {{"engine": "transcribe_cpp"}}}})
            t.load_model()
            text = t.transcribe_batch(np.ones(16000, np.float32))
            t.unload_model()
            print(t.device, len(text),
                  "transcribe_cpp" in sys.modules,
                  "verbal_code.tcpp_engine" in sys.modules)
        """)
        result = subprocess.run([sys.executable, "-c", script], env=worker_env,
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        assert result.stdout.split() == ["vulkan", "19", "False", "False"]


def _dies_during_the_call(t, monkeypatch) -> None:
    """Kill the worker so the next call finds it dead on the pipe.

    A worker found dead *before* a call is restarted quietly (MCC-242), and
    after SIGKILL whether ``alive`` already sees it is a race. These tests
    are about a crash during the call, so the dead worker still looks
    alive when the call starts.
    """
    engine = t._engine
    os.kill(engine.pid, signal.SIGKILL)
    engine._proc.wait(timeout=5)
    monkeypatch.setattr(type(engine), "alive",
                        property(lambda self: self is engine or
                                 (self._proc is not None
                                  and self._proc.poll() is None)))


def test_a_cpu_worker_never_starts_the_vulkan_driver(worker_env, monkeypatch):
    """MCC-260: the library starts Vulkan when it is imported, so a driver
    that crashes there would take the CPU fallback down too."""
    from verbal_code import tcpp_worker

    seen = []
    real = subprocess.Popen
    monkeypatch.setattr(tcpp_worker.subprocess, "Popen",
                        lambda *a, **k: seen.append(k["env"]) or real(*a, **k))
    for backend in ("cpu", "vulkan"):
        engine = WorkerEngine(__file__, env=worker_env, backend=backend)
        engine.load()
        engine.close()
    assert seen[0]["VK_DRIVER_FILES"] == seen[0]["VK_ICD_FILENAMES"] == os.devnull
    assert "VK_DRIVER_FILES" not in seen[1]


class TestCrashIsAGpuFailure:
    """A crashed worker goes through the MCC-233 fallback."""

    @pytest.fixture
    def transcriber(self, worker_env, monkeypatch):
        from verbal_code import gguf_models
        from verbal_code.transcriber import TranscribeCppTranscriber

        monkeypatch.setattr(gguf_models, "ensure_downloaded",
                            lambda name: str(__file__))
        monkeypatch.setattr(TranscribeCppTranscriber, "engine_factory",
                            staticmethod(lambda *a, **k: WorkerEngine(
                                *a, env=worker_env, **k)))
        return worker_env

    def test_a_killed_worker_falls_back_and_a_retry_starts_a_new_one(
            self, transcriber, monkeypatch):
        import verbal_code.transcriber as transcriber_module

        t = transcriber_module.create_transcriber(
            {"stt": {"engine": "transcribe_cpp"}})
        t.load_model()
        first = t._engine.pid
        _dies_during_the_call(t, monkeypatch)
        assert t.transcribe_batch(np.ones(16000, np.float32)) == \
            "heard 16000 samples on the CPU"
        assert t.device == "cpu" and "worker stopped" in t.fallback_reason
        assert t.fallback_notify and t.gpu_retry_pending
        assert t.retry_gpu()
        assert t._engine.pid != first
        assert t.transcribe_batch(np.ones(16000, np.float32)) == "heard 16000 samples"
        t.unload_model()

    def test_gpu_required_errors_then_the_next_dictation_works(
            self, transcriber, monkeypatch):
        from verbal_code.transcriber import GpuRequiredError, create_transcriber

        t = create_transcriber({"stt": {"engine": "transcribe_cpp",
                                        "transcribe_cpp": {"gpu_required": True}}})
        t.load_model()
        _dies_during_the_call(t, monkeypatch)
        with pytest.raises(GpuRequiredError, match="worker stopped"):
            t.transcribe_batch(np.ones(16000, np.float32))
        assert t._engine is None
        assert t.transcribe_batch(np.ones(16000, np.float32)) == "heard 16000 samples"
        t.unload_model()
