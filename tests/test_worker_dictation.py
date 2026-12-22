"""Whole dictations through the speech worker (MCC-242).

Each scenario drives the real ``VerbalCode`` dictation, idle-release and
model-switch code with ``TranscribeCppTranscriber`` running its model in a
real worker process (``python -m verbal_code.tcpp_worker``). The worker
imports a fake ``transcribe_cpp`` put first on its PYTHONPATH, so no GPU,
model file or microphone is involved. The fake reads its knobs from files
in a control directory on every call, so a test can change how a running
worker behaves: ``load_delay`` / ``run_delay`` (seconds), ``fail_load`` and
``crash_run`` (the worker kills itself mid-transcription).

The fake's text names the number of samples it received, so the assertions
show that no audio was lost. Every test checks the injected text, the app
state and the number of worker processes alive, and the fixture kills any
worker left behind even when a test fails. Transcripts contain the word
"zebra", which must never reach a log line (privacy rule).
"""

import os
import signal
import tempfile
import threading
import time

import numpy as np
import pytest

import verbal_code.transcriber as transcriber_module
from verbal_code import gguf_models, memstats
from verbal_code.address_itn import AddressNormalizer
from verbal_code.app import VerbalCode
from verbal_code.dictionary import DictionaryStore
from verbal_code.dictionary_corrector import DictionaryCorrector
from verbal_code.injector import TextProcessor
from verbal_code.tcpp_worker import WorkerEngine
from verbal_code.transcriber import TranscribeCppTranscriber, create_transcriber

RATE = 16000
SECRET = "zebra"  # in every transcript; never in a log line
TCPP_MODEL = transcriber_module.AVAILABLE_MODELS["transcribe_cpp"][0]
CPU_MODEL = transcriber_module.AVAILABLE_MODELS["parakeet"][0]

FAKE_LIBRARY = '''
import os, sys, time, types

_CTL = os.environ["FAKE_TC_CTL"]
_handler = None


def _knob(name):
    try:
        with open(os.path.join(_CTL, name)) as f:
            return f.read().strip() or "1"
    except FileNotFoundError:
        return None


def set_log_callback(handler):
    global _handler
    _handler = handler


def backends():
    return [types.SimpleNamespace(
        kind="vulkan", device_type="gpu", description="Fake GPU (RADV)",
        name="Fake GPU", device_id=None,
        device_uuid="00000000-1200-0000-0000-000000000000",
        memory_total=8 << 30, memory_free=0)]


WORDS = "zebra crossing over there with some very tall trees beside them".split()


def spoken(samples):
    """The words in so much audio: one each half second."""
    return " ".join(WORDS[i % len(WORDS)] for i in range(samples // 8000))


class ParakeetBufferedStreamOptions:
    def __init__(self, *, left_ms, chunk_ms, right_ms):
        self.chunk = chunk_ms * 16


class _Stream:
    """Commits whole chunks only, so a commit can end inside a word."""

    def __init__(self, family):
        self.chunk, self.samples, self.committed = family.chunk, 0, ""

    def feed(self, pcm):
        if _knob("crash_stream") and self.samples > 16 * 1600:
            os.kill(os.getpid(), 9)
        delay = _knob("feed_delay")
        if delay and pcm.any():
            time.sleep(float(delay))
        self.samples += len(pcm)
        heard = max(0, self.samples // self.chunk - 1) * self.chunk
        text = spoken(heard)
        self.committed = text[:max(0, len(text) - 2)]

    def finalize(self):
        self.committed = spoken(self.samples)

    def text(self):
        return types.SimpleNamespace(committed=self.committed,
                                     full=self.committed)

    def reset(self):
        _Session.busy = False


class _Session:
    busy = False

    def __init__(self, cpu):
        self.cpu = cpu

    def stream(self, *, family):
        if _Session.busy:
            raise RuntimeError("Busy")
        _Session.busy = True
        return _Stream(family)

    def run(self, pcm):
        if _Session.busy:
            raise RuntimeError("Busy")
        if pcm.any():  # the engine's per-load warm-up is silence
            delay = _knob("run_delay")
            if delay:
                time.sleep(float(delay))
            if _knob("crash_cpu_run" if self.cpu else "crash_run"):
                os.kill(os.getpid(), 9)
        if _handler:
            _handler(2, "fake: ran %d samples" % len(pcm))
        if self.cpu:
            text = "cpu zebra heard %d samples" % len(pcm)
            if _knob("streams"):  # the same words as the stream
                text = spoken(len(pcm))
            return types.SimpleNamespace(text=text)
        return types.SimpleNamespace(text=" zebra heard %d samples " % len(pcm))

    def close(self):
        pass


class Model:
    def __init__(self, path, *, backend, device, no_mmap=False):
        self.cpu = backend == "cpu"
        if self.cpu:
            assert device is None
            # A crashing Vulkan driver must not reach this process.
            assert os.environ["VK_DRIVER_FILES"] == os.devnull
            with open(os.path.join(_CTL, "cpu_loads"), "a") as f:
                f.write("x")
            device = types.SimpleNamespace(kind="cpu", description="CPU",
                                           device_uuid=None, device_id=None)
        delay = _knob("load_delay")
        if delay:
            time.sleep(float(delay))
        if _knob("fail_load") and not self.cpu:
            raise RuntimeError("fake load failure")
        self.device = device
        self.capabilities = types.SimpleNamespace(
            supports_streaming=bool(_knob("streams")))

    def session(self, n_threads):
        return _Session(self.cpu)

    def close(self):
        pass
'''


# ── Fakes for everything around the worker ──


class _State:
    def __init__(self, value):
        self.value = value


class _TrayState:
    IDLE = _State("idle")
    LISTENING = _State("listening")
    PROCESSING = _State("processing")
    ERROR = _State("error")


class _FakeTray:
    def __init__(self):
        self.states: list[str] = []
        self.notifications: list[str] = []
        self.device = None
        self.model = None

    def set_state(self, state):
        self.states.append(state.value)

    def notify(self, title, msg):
        self.notifications.append(msg)

    def set_device(self, device):
        self.device = device

    def set_model(self, engine, model):
        self.model = (engine, model)


class _FakeMic:
    """Hands back the audio the test queued for the next dictation."""

    def __init__(self):
        self.next_audio = np.zeros(0, np.float32)
        self.recording = False

    def start(self):
        self.recording = True

    def stop(self):
        self.recording = False
        return self.next_audio

    def get_chunk(self, timeout=0.1):
        return None

    def get_all_chunks(self):
        return []


class _RecordingInjector:
    def __init__(self):
        self.injected: list[str] = []

    def inject(self, text):
        self.injected.append(text)


class _FakeHotkey:
    def stop(self):
        pass


class _CpuParakeet:
    """The onnx Parakeet engine: the "parakeet" entry in the tray.
    ``load_gate``, when set, holds load_model until the test opens it."""

    supports_live_streaming = False
    made: list[_CpuParakeet] = []
    load_gate: threading.Event | None = None

    def __init__(self, model_name=CPU_MODEL, **kwargs):
        self.model_name = model_name
        self.loaded = False
        _CpuParakeet.made.append(self)

    def load_model(self):
        if _CpuParakeet.load_gate is not None:
            _CpuParakeet.load_gate.wait(10)
        self.loaded = True

    def transcribe_batch(self, audio):
        return f"cpu {SECRET} heard {len(audio)} samples"

    def reset(self):
        pass

    def unload_model(self):
        self.loaded = False


# ── Fixtures and helpers ──


def _speech(seconds: float) -> np.ndarray:
    """A steady tone: no silence to trim, no quiet point to cut at."""
    t = np.arange(int(RATE * seconds)) / RATE
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _workers() -> list[int]:
    return memstats.find_worker_pids(os.getpid())


def _wait_for(condition, timeout=10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


class _Rig:
    """The fake library's control directory, plus the app under test."""

    def __init__(self, ctl):
        self.ctl = ctl
        self.app: VerbalCode | None = None

    def set(self, knob, value="1"):
        (self.ctl / knob).write_text(str(value))

    def clear(self, knob):
        (self.ctl / knob).unlink(missing_ok=True)

    @property
    def cpu_loads(self) -> int:
        """How often a worker loaded the model on the CPU."""
        file = self.ctl / "cpu_loads"
        return len(file.read_text()) if file.exists() else 0


@pytest.fixture
def rig(tmp_path, monkeypatch, caplog):
    lib = tmp_path / "fakelib"
    lib.mkdir()
    (lib / "transcribe_cpp.py").write_text(FAKE_LIBRARY)
    ctl = tmp_path / "ctl"
    ctl.mkdir()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, FAKE_TC_CTL=str(ctl),
               PYTHONPATH=os.pathsep.join([str(lib), repo]))
    monkeypatch.setattr(gguf_models, "ensure_downloaded", lambda name: __file__)
    monkeypatch.setattr(TranscribeCppTranscriber, "engine_factory",
                        staticmethod(lambda *a, **k: WorkerEngine(*a, env=env, **k)))
    monkeypatch.setattr(transcriber_module, "ParakeetTranscriber", _CpuParakeet)
    monkeypatch.setattr(_CpuParakeet, "made", [])
    monkeypatch.setattr(_CpuParakeet, "load_gate", None)
    caplog.set_level("DEBUG")
    rig = _Rig(ctl)
    try:
        yield rig
    finally:
        app = rig.app
        if app is not None:
            app._cancel_idle_timer()
            # A GPU retry still running must finish before the unload.
            if app._gpu_retry_lock.acquire(timeout=10):
                app._gpu_retry_lock.release()
            app.transcriber.unload_model()
        for pid in _workers():  # a failed test leaves no stray process
            os.kill(pid, signal.SIGKILL)
        assert _wait_for(lambda: not _workers(), 5)
    # Privacy rule: no transcript in any log line, the worker's included.
    leaked = [r.getMessage() for r in caplog.records if SECRET in r.getMessage()]
    assert not leaked


def _make_app(rig, engine="transcribe_cpp", idle_seconds=0, **tcpp) -> VerbalCode:
    """A bare VerbalCode with the attributes the dictation, idle-release
    and switch paths read (CLAUDE.md → Testing conventions)."""
    app = object.__new__(VerbalCode)
    model = TCPP_MODEL if engine == "transcribe_cpp" else CPU_MODEL
    app.config = {"audio": {"sample_rate": RATE},
                  "stt": {"engine": engine, "model": model,
                          "release_after_idle_seconds": idle_seconds,
                          "transcribe_cpp": dict(tcpp)}}
    app._config_path = str(rig.ctl.parent / "config.yaml")
    app.capture = _FakeMic()
    app.injector = _RecordingInjector()
    app.text_processor = TextProcessor()
    app.tray = _FakeTray()
    app._TrayState = _TrayState
    app.hotkey = _FakeHotkey()
    app._tray_enabled = False
    app._hotkey_mode = "hold"
    app._dictation_lock = threading.Lock()
    app._model_switch_lock = threading.Lock()
    app._gpu_retry_lock = threading.Lock()
    app._lifecycle_lock = threading.Lock()
    app._idle_release_seconds = idle_seconds
    app._idle_timer = None
    app._model_ready = threading.Event()
    app._model_ready.set()
    app._released = False
    app._reload_thread = None
    app._dictation_reloaded = False
    app._switch_fits = lambda config, engine, model: (True, "")
    app._recording = False
    app._processing = False
    app._record_start = 0.0
    app._stream_thread = None
    app._stream_stop = threading.Event()
    app._stream_failure = None
    app._live_text = None
    app._live_blocked = False
    app._streaming_enabled = False
    app._live_injection = False
    app._trim_silence_enabled = True
    app._trim_threshold_db = -40.0
    app._log_transcripts = False
    app._max_record_seconds = 300.0
    app._max_record_timer = None
    app._release_tail_s = 0.0
    app._tail_cancel = threading.Event()
    app._capture_free = threading.Event()
    app._capture_free.set()
    app._press_waiting = False
    app._released_while_waiting = False
    app._dictionary_enabled = True
    app.dictionary_store = DictionaryStore(
        os.path.join(tempfile.mkdtemp(), "dictionary.json"))
    app.dictionary_corrector = DictionaryCorrector(app.dictionary_store)
    app.address_normalizer = AddressNormalizer(on_spelled=app._on_spelled_term)
    app.transcriber = create_transcriber(app.config)
    rig.app = app
    app.transcriber.load_model()  # what start() does
    app._refresh_device()
    app._arm_idle_timer()
    return app


def _dictate(app, seconds, hold=0.0) -> None:
    """Press, speak ``seconds`` of audio (holding the key ``hold`` s), release."""
    app.capture.next_audio = _speech(seconds)
    app._on_hotkey_pressed()
    if hold:
        time.sleep(hold)
    app._on_hotkey_released()


def _settle_retry(app) -> None:
    """Wait for a GPU retry the dictation scheduled to finish."""
    time.sleep(0.05)
    assert app._gpu_retry_lock.acquire(timeout=10)
    app._gpu_retry_lock.release()


def _gpu_text(seconds) -> str:
    return f"{SECRET.capitalize()} heard {int(RATE * seconds)} samples"


def _cpu_text(seconds) -> str:
    return f"Cpu {SECRET} heard {int(RATE * seconds)} samples"


def _texts(app) -> list[str]:
    return [t.strip().rstrip(".") for t in app.injector.injected]


def _assert_settled(app, injected, workers, state="idle", device=None) -> None:
    """The text injected so far, the app at rest, and the workers alive."""
    assert _texts(app) == injected
    assert not app._recording and not app._processing
    assert app._model_ready.is_set() or app._released
    assert app.tray.states[-1] == state
    assert len(_workers()) == workers
    if device is not None:
        assert app.transcriber.device == device


# ── The scenarios ──


def test_1_warm_dictation_injects_once(rig):
    app = _make_app(rig)
    assert len(_workers()) == 1
    _dictate(app, 1.0)
    _assert_settled(app, [_gpu_text(1.0)], workers=1, device="vulkan")
    assert app.tray.device == "GPU" and not app.tray.notifications


def test_2_from_released_the_press_starts_the_worker_and_keeps_all_audio(rig):
    app = _make_app(rig)
    app._on_idle_timeout()
    assert app._released and not _workers() and app.tray.device == "released"
    rig.set("load_delay", 0.3)
    app.capture.next_audio = _speech(2.0)
    app._on_hotkey_pressed()
    # The worker starts while the user speaks, not on release.
    assert _wait_for(lambda: len(_workers()) == 1)
    assert app.capture.recording
    app._on_hotkey_released()
    _assert_settled(app, [_gpu_text(2.0)], workers=1, device="vulkan")
    assert not app._released and app._dictation_reloaded


def test_3_dictation_shorter_than_the_worker_load(rig):
    app = _make_app(rig)
    app._on_idle_timeout()
    rig.set("load_delay", 1.0)
    t0 = time.monotonic()
    _dictate(app, 0.5, hold=0.05)  # released well before the load ends
    assert time.monotonic() - t0 >= 0.9  # it waited for the model
    _assert_settled(app, [_gpu_text(0.5)], workers=1, device="vulkan")


def test_4_press_as_the_idle_timer_fires(rig):
    app = _make_app(rig)
    expected = []
    for i in range(6):
        seconds = 0.5 + i / 10
        expected.append(_gpu_text(seconds))
        barrier = threading.Barrier(2)
        def fire(barrier=barrier):
            barrier.wait()
            app._on_idle_timeout()

        timer = threading.Thread(target=fire)
        timer.start()
        app.capture.next_audio = _speech(seconds)
        barrier.wait()
        app._on_hotkey_pressed()
        timer.join(10)
        app._on_hotkey_released()
        # Whichever came first, the dictation ran on a loaded model.
        _assert_settled(app, expected, workers=1, device="vulkan")
        assert not app._released


def test_5_worker_killed_during_transcription(rig):
    app = _make_app(rig)
    first = _workers()
    rig.set("crash_run")
    _dictate(app, 1.5)
    # The same audio went to the CPU fallback, and was injected once.
    assert _texts(app) == [_cpu_text(1.5)]
    assert first[0] not in _workers()
    assert sum("running on the CPU" in n for n in app.tray.notifications) == 1
    assert "worker stopped" in app.tray.notifications[0]
    # After the dictation the GPU is tried again: a new worker.
    _settle_retry(app)
    rig.clear("crash_run")
    _assert_settled(app, [_cpu_text(1.5)], workers=1, device="vulkan")
    assert _workers() != first
    assert "Parakeet is back on the GPU" in app.tray.notifications
    _dictate(app, 1.0)
    _assert_settled(app, [_cpu_text(1.5), _gpu_text(1.0)], workers=1,
                    device="vulkan")


def test_6_worker_killed_while_idle_the_next_dictation_starts_one(rig):
    app = _make_app(rig)
    [first] = _workers()
    os.kill(first, signal.SIGKILL)
    # Its /proc cmdline empties before it can be reaped: wait until the
    # app's own poll() sees it gone too, or the dictation can still reach
    # the dead pipe and take the CPU fallback (seen once in CI).
    assert _wait_for(lambda: not _workers()
                     and not app.transcriber._engine.alive)
    _dictate(app, 1.0)
    # A new worker, on the GPU: not a fallback, no notification.
    _assert_settled(app, [_gpu_text(1.0)], workers=1, device="vulkan")
    assert _workers() != [first]
    assert not app.tray.notifications and not rig.cpu_loads


def test_7_load_fails_on_reload_falls_back_notifies_once_then_retries(rig):
    app = _make_app(rig)
    app._on_idle_timeout()
    rig.set("fail_load")
    _dictate(app, 1.0)
    _settle_retry(app)  # the retry fails the same way: stays on the CPU
    _assert_settled(app, [_cpu_text(1.0)], workers=1, device="cpu")
    fallbacks = [n for n in app.tray.notifications if "running on the CPU" in n]
    assert len(fallbacks) == 1 and "fake load failure" in fallbacks[0]
    assert not app.transcriber.gpu_retry_pending  # no flapping
    _dictate(app, 0.5)  # a second dictation doesn't notify again
    assert sum("running on the CPU" in n for n in app.tray.notifications) == 1
    # Fixed by the next load: an idle release, then a press.
    rig.clear("fail_load")
    app._on_idle_timeout()
    _dictate(app, 0.8)
    _assert_settled(app, [_cpu_text(1.0), _cpu_text(0.5), _gpu_text(0.8)],
                    workers=1, device="vulkan")


def test_7b_gpu_retry_after_the_dictation_moves_back(rig):
    rig.set("fail_load")
    app = _make_app(rig)  # the first load fails: CPU from the start
    assert app.transcriber.device == "cpu" and len(_workers()) == 1
    rig.clear("fail_load")  # the cause went away before the dictation ended
    _dictate(app, 1.0)
    _settle_retry(app)
    _assert_settled(app, [_cpu_text(1.0)], workers=1, device="vulkan")
    assert sum("running on the CPU" in n for n in app.tray.notifications) == 1
    assert app.tray.notifications[-1] == "Parakeet is back on the GPU"
    assert app.tray.device == "GPU"


def test_7c_the_cpu_worker_dies(rig):
    app = _make_app(rig, device="cpu")
    [first] = _workers()
    # During a dictation: nothing is left to fall back to, so it is an error.
    rig.set("crash_cpu_run")
    _dictate(app, 1.0)
    _assert_settled(app, [], workers=0, state="error")
    rig.clear("crash_cpu_run")
    _dictate(app, 1.0)  # the next one starts a new worker
    _assert_settled(app, [_cpu_text(1.0)], workers=1, device="cpu")
    # While idle: the next dictation doesn't notice.
    [second] = _workers()
    os.kill(second, signal.SIGKILL)
    assert _wait_for(lambda: not app.transcriber._cpu.alive)
    _dictate(app, 0.5)
    _assert_settled(app, [_cpu_text(1.0), _cpu_text(0.5)], workers=1,
                    device="cpu")
    assert len({first, second, *_workers()}) == 3


def test_8_gpu_required_with_a_failing_worker(rig):
    rig.set("fail_load")
    with pytest.raises(transcriber_module.GpuRequiredError):
        _make_app(rig, gpu_required=True)
    app = rig.app
    _dictate(app, 1.0)
    _assert_settled(app, [], workers=0, state="error")
    assert "GPU required but unavailable" in app.tray.notifications[-1]
    assert not rig.cpu_loads  # no fallback model, ever
    # The next dictation tries the GPU again.
    rig.clear("fail_load")
    _dictate(app, 1.0)
    _assert_settled(app, [_gpu_text(1.0)], workers=1, device="vulkan")


def test_9_switch_requested_during_a_dictation_is_refused(rig):
    app = _make_app(rig)
    app.capture.next_audio = _speech(1.0)
    app._on_hotkey_pressed()
    app._switch_model("parakeet", CPU_MODEL)
    assert app.tray.notifications[-1] == ("Finish the current dictation before "
                                          "switching models")
    app._on_hotkey_released()
    _assert_settled(app, [_gpu_text(1.0)], workers=1, device="vulkan")
    assert app.config["stt"]["engine"] == "transcribe_cpp"


def test_9b_dictation_while_switching_to_the_worker_engine(rig):
    app = _make_app(rig, engine="parakeet")
    old = app.transcriber
    assert not _workers()
    rig.set("load_delay", 1.0)
    switch = threading.Thread(target=app._switch_model,
                              args=("transcribe_cpp", TCPP_MODEL))
    switch.start()
    assert _wait_for(lambda: len(_workers()) == 1)  # the new worker is loading
    _dictate(app, 1.0)  # waits for the switch, then runs on the old model
    switch.join(10)
    _assert_settled(app, [_cpu_text(1.0)], workers=0)
    assert app.transcriber is old and old.loaded
    assert app.config["stt"]["engine"] == "parakeet"
    assert "model switch cancelled" in app.tray.notifications[-1]
    # The switch works once nothing is in the way, and back again.
    rig.clear("load_delay")
    app._switch_model("transcribe_cpp", TCPP_MODEL)
    assert len(_workers()) == 1 and not old.loaded
    _dictate(app, 1.0)
    app._switch_model("parakeet", CPU_MODEL)
    _assert_settled(app, [_cpu_text(1.0), _gpu_text(1.0)], workers=0)
    assert app.config["stt"]["engine"] == "parakeet"


def test_9c_dictation_while_switching_away_from_the_worker(rig):
    app = _make_app(rig)
    tcpp = app.transcriber
    gate = threading.Event()
    _CpuParakeet.load_gate = gate
    switch = threading.Thread(target=app._switch_model,
                              args=("parakeet", CPU_MODEL))
    switch.start()
    assert _wait_for(lambda: not _workers())  # unloaded first (MCC-241)
    app.capture.next_audio = _speech(1.0)
    app._on_hotkey_pressed()
    threading.Timer(0.2, gate.set).start()
    app._on_hotkey_released()  # waits for the switch to give the model back
    switch.join(10)
    _assert_settled(app, [_gpu_text(1.0)], workers=1, device="vulkan")
    assert app.transcriber is tcpp
    assert app.config["stt"]["engine"] == "transcribe_cpp"


def test_10_twenty_dictations_with_idle_releases_between(rig):
    app = _make_app(rig, idle_seconds=0.3)
    expected = []
    for i in range(20):
        seconds = 0.4 + i / 20
        _dictate(app, seconds)
        expected.append(_gpu_text(seconds))
        assert len(_workers()) <= 1
        if i % 4 == 3:  # let the real idle timer release the model
            assert _wait_for(lambda: app._released, 5)
            assert _wait_for(lambda: not _workers(), 5)
    _assert_settled(app, expected, workers=len(_workers()))
    assert len(app.injector.injected) == 20
    assert app.tray.states.count("error") == 0


def test_11_shutdown_with_a_worker_running_leaves_no_process(rig):
    app = _make_app(rig)
    assert len(_workers()) == 1
    app.capture.next_audio = _speech(1.0)
    app._on_hotkey_pressed()  # even in the middle of a dictation
    app.stop()
    assert not _workers()
    assert app.injector.injected == [] and not app.capture.recording


# ── Live typing (MCC-256) ──


def _spoken(samples) -> str:
    scope: dict = {}
    source = FAKE_LIBRARY[FAKE_LIBRARY.index("WORDS ="):
                          FAKE_LIBRARY.index("class ParakeetBuffered")]
    exec(source, scope)
    return scope["spoken"](samples)


def _said(seconds) -> str:
    text = _spoken(int(RATE * seconds))
    return text[0].upper() + text[1:] + " "


class _LiveMic(_FakeMic):
    """Hands out ``next_audio`` in capture-sized chunks when told to."""

    def __init__(self):
        super().__init__()
        self.available = 0  # samples "spoken" so far
        self.read = 0

    def start(self):
        super().start()
        self.read = 0

    def say(self, seconds):
        self.available = int(RATE * seconds)

    def get_chunk(self, timeout=0.1):
        if self.read >= self.available:
            time.sleep(0.005)
            return None
        chunk = self.next_audio[self.read:min(self.read + 1024, self.available)]
        self.read += len(chunk)
        return chunk

    def stop(self):
        self.available = len(self.next_audio)
        return super().stop()

    def get_all_chunks(self):
        rest = self.next_audio[self.read:]
        self.read = len(self.next_audio)
        return [rest[i:i + 1024] for i in range(0, len(rest), 1024)]


class _Keys(_FakeHotkey):
    """A listener that can tell typed keys from the user's, or can't."""

    def __init__(self, can=True):
        self.can, self.typing = can, False

    def before_typing(self):
        self.typing = self.can
        return self.can

    def after_typing(self):
        self.typing = False


def _live_app(rig, **kwargs) -> VerbalCode:
    rig.set("streams")
    app = _make_app(rig, **kwargs)
    app.config["stt"]["streaming_enabled"] = True
    app.transcriber.unload_model()
    app.transcriber = create_transcriber(app.config)
    assert app.transcriber.model_name == "parakeet-unified-en-0.6b"
    app._streaming_enabled = app._live_injection = True
    app.transcriber.load_model()
    app._refresh_device()
    app.capture, app.hotkey = _LiveMic(), _Keys()
    return app


def _typed(app) -> str:
    return "".join(app.injector.injected)


def test_live_1_types_while_speaking_and_the_rest_on_release(rig):
    app = _live_app(rig)
    app.capture.next_audio = _speech(5.0)
    app._on_hotkey_pressed()
    app.capture.say(4.0)
    assert _wait_for(lambda: "there" in _typed(app))
    assert app._recording and app.hotkey.typing
    assert _said(5.0).startswith(_typed(app))
    app._on_hotkey_released()
    assert _typed(app) == _said(5.0)
    assert len(app.injector.injected) >= 3
    assert not app.hotkey.typing and app.tray.states[-1] == "idle"
    assert app.transcriber.device == "vulkan" and not app.tray.notifications
    # A second dictation starts from nothing.
    app.injector.injected.clear()
    _dictate(app, 2.0)
    assert _typed(app) == _said(2.0)


def test_live_2_release_during_a_chunk(rig):
    app = _live_app(rig)
    rig.set("feed_delay", 0.05)
    app.capture.next_audio = _speech(3.3)
    app._on_hotkey_pressed()
    app.capture.say(3.0)
    time.sleep(0.3)  # feeds are still running
    app._on_hotkey_released()
    assert _typed(app) == _said(3.3)


def test_live_3_worker_killed_mid_stream(rig):
    app = _live_app(rig)
    app.capture.next_audio = _speech(6.0)
    app._on_hotkey_pressed()
    app.capture.say(3.0)
    assert _wait_for(lambda: "over" in _typed(app))
    before = _typed(app)
    rig.set("crash_stream")
    app.capture.say(4.0)
    assert _wait_for(lambda: app.transcriber.stream_lost)
    assert not rig.cpu_loads  # no model loads while the user speaks
    rig.clear("crash_stream")
    app._on_hotkey_released()
    # What was typed stays, the CPU supplies the rest, nothing twice.
    assert _typed(app) == _said(6.0) and _typed(app).startswith(before)
    assert sum("running on the CPU" in n for n in app.tray.notifications) == 1
    _settle_retry(app)  # then back to the GPU, and live again
    assert app.transcriber.device == "vulkan"
    app.injector.injected.clear()
    _dictate(app, 2.5)
    assert _typed(app) == _said(2.5) and not app.transcriber.stream_lost


def test_live_4_from_released_loses_no_audio(rig):
    app = _live_app(rig)
    app._on_idle_timeout()
    assert app._released and not _workers()
    rig.set("load_delay", 0.4)
    app.capture.next_audio = _speech(4.0)
    app._on_hotkey_pressed()
    app.capture.say(3.0)  # all of it before the model is there
    assert _wait_for(lambda: "over" in _typed(app))
    app._on_hotkey_released()
    assert _typed(app) == _said(4.0) and app._dictation_reloaded


def test_live_5_no_gpu_types_everything_on_release(rig):
    rig.set("fail_load")
    app = _live_app(rig)
    assert app.transcriber.device == "cpu"
    _dictate(app, 3.0)
    assert app.injector.injected == [_said(3.0)]


def test_live_6_gpu_required_fails_visibly_and_keeps_what_was_typed(rig):
    app = _live_app(rig, gpu_required=True)
    app.capture.next_audio = _speech(6.0)
    app._on_hotkey_pressed()
    app.capture.say(3.0)
    assert _wait_for(lambda: "over" in _typed(app))
    rig.set("crash_stream")
    app.capture.say(5.0)
    assert _wait_for(lambda: app.transcriber.stream_lost)
    app._on_hotkey_released()
    assert _said(6.0).startswith(_typed(app).strip())
    assert app.tray.states[-1] == "error" and not rig.cpu_loads
    assert "GPU required" in app.tray.notifications[-1]


def test_live_7_a_listener_that_cannot_tell_keys_apart_waits(rig, caplog):
    """Wayland in hold mode: typing would press shortcuts."""
    app = _live_app(rig)
    app.hotkey = _Keys(can=False)
    app.capture.next_audio = _speech(4.0)
    app._on_hotkey_pressed()
    app.capture.say(3.5)
    assert _wait_for(lambda: app._live_blocked)
    assert app.injector.injected == []
    app._on_hotkey_released()
    assert app.injector.injected == [_said(4.0)]
    # Toggle mode holds no key, so it types there too.
    app.injector.injected.clear()
    app._hotkey_mode = "toggle"
    app._on_hotkey_pressed()
    app.capture.say(3.5)
    assert _wait_for(lambda: "over" in _typed(app))
    app._on_hotkey_pressed()
    assert _typed(app) == _said(4.0)


def test_live_8_a_failed_injection_is_typed_with_the_next_piece(rig):
    app = _live_app(rig)
    works, inject = [False], app.injector.inject

    def flaky(text):
        if not works[0]:
            works[0] = True
            raise RuntimeError("xdotool failed")
        inject(text)

    app.injector.inject = flaky
    _dictate(app, 5.0)
    assert _typed(app) == _said(5.0)


def test_live_9_warm_up_waits_for_a_live_dictation(rig):
    app = _live_app(rig)
    app.capture.next_audio = _speech(4.0)
    app._on_hotkey_pressed()
    app.capture.say(3.0)
    assert _wait_for(lambda: "over" in _typed(app))
    warm = threading.Thread(target=app.transcriber.warm_shaders)
    warm.start()
    time.sleep(0.2)
    app._on_hotkey_released()
    warm.join(10)
    assert _typed(app) == _said(4.0) and not app.transcriber.stream_lost
