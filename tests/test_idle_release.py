"""Idle model release (MCC-208): unload after inactivity, reload on the next
hotkey press while the user speaks, never during a dictation or a switch."""

from __future__ import annotations

import threading
import time

import pytest

from tests.test_app_dictation import _FakeCapture, _make_app, _speech
from verbal_code import memstats
from verbal_code.app import validate_config


class _Engine:
    """A batch engine that tracks load/unload and refuses to transcribe
    while unloaded (as a real one would have to load lazily)."""

    supports_live_streaming = False

    def __init__(self, load_gate: threading.Event | None = None):
        self.loaded = True
        self.loads = 0
        self.unloads = 0
        self.events: list[str] = []
        self._gate = load_gate

    def load_model(self):
        if self._gate is not None:
            self._gate.wait(5)
        self.loads += 1
        self.loaded = True
        self.events.append("load")

    def unload_model(self):
        self.unloads += 1
        self.loaded = False
        self.events.append("unload")

    def transcribe_batch(self, audio):
        assert self.loaded, "transcribed while released"
        self.events.append("transcribe")
        return "hello world"

    def reset(self):
        return None


def _app(engine, seconds=60):
    app = _make_app(_speech(), engine)
    app.config = {"audio": {"sample_rate": 16000},
                  "stt": {"engine": "parakeet",
                          "release_after_idle_seconds": seconds}}
    app._idle_release_seconds = seconds
    app._model_switch_lock = threading.Lock()
    app._hotkey_mode = "hold"
    app._recording = False
    app._max_record_seconds = 0
    return app


def _dictate(app):
    app.capture = _FakeCapture(_speech())
    app._on_dictation_start()
    app._on_dictation_stop()


@pytest.fixture
def trims(monkeypatch):
    calls = []
    monkeypatch.setattr(memstats, "trim_heap", lambda: calls.append(1) or True)
    return calls


class TestRelease:
    def test_unset_key_never_arms_a_timer(self):
        app = _app(_Engine(), seconds=0)
        app._arm_idle_timer()
        assert app._idle_timer is None
        _dictate(app)
        assert app._idle_timer is None

    def test_timeout_unloads_trims_and_shows_released(self, trims, caplog):
        caplog.set_level("INFO", logger="verbal_code")
        engine = _Engine()
        app = _app(engine)
        app._on_idle_timeout()
        assert engine.unloads == 1 and app._released
        assert not app._model_ready.is_set()
        assert app.tray.device == "released"
        assert trims  # malloc_trim after the unload
        assert any(r.getMessage().startswith(
                   "Memory after idle release: engine=parakeet")
                   for r in caplog.records)
        app._on_idle_timeout()  # already released: nothing more
        assert engine.unloads == 1

    def test_real_timer_fires_after_the_idle_period(self, trims):
        engine = _Engine()
        app = _app(engine, seconds=0.05)
        app._arm_idle_timer()
        timer = app._idle_timer
        # _released flips under the lock before the unload runs, so wait for
        # the timer thread itself rather than polling the flag.
        timer.join(3)
        assert not timer.is_alive()
        assert app._released and engine.unloads == 1
        assert app._idle_timer is not None  # cleared only by cancel/re-arm
        app._arm_idle_timer()  # released: no new timer
        assert app._idle_timer is None

    @pytest.mark.parametrize("flag", ["_recording", "_processing"])
    def test_never_during_a_dictation(self, flag, trims):
        engine = _Engine()
        app = _app(engine)
        setattr(app, flag, True)
        app._on_idle_timeout()
        assert engine.unloads == 0 and not app._released

    def test_never_during_a_model_switch(self, trims):
        engine = _Engine()
        app = _app(engine, seconds=3600)
        app._model_switch_lock.acquire()  # a switch is loading
        try:
            app._on_idle_timeout()
        finally:
            app._model_switch_lock.release()
        assert engine.unloads == 0 and not app._released
        assert app._idle_timer is not None  # re-armed for later
        app._cancel_idle_timer()

    def test_a_dictation_restarts_the_countdown(self, trims):
        app = _app(_Engine(), seconds=3600)
        app._arm_idle_timer()
        first = app._idle_timer
        _dictate(app)
        assert app._idle_timer is not None and app._idle_timer is not first
        assert not first.is_alive() or first.finished.is_set()
        app._cancel_idle_timer()


class TestReload:
    def test_hotkey_press_reloads_and_no_audio_is_lost(self, trims, caplog):
        caplog.set_level("INFO", logger="verbal_code")
        engine = _Engine()
        app = _app(engine)
        app._on_idle_timeout()

        _dictate(app)
        assert engine.loads == 1
        assert engine.events == ["unload", "load", "transcribe"]
        assert app.injector.injected == ["Hello world "]
        assert not app._released and app._model_ready.is_set()
        assert app.tray.device == "CPU"
        latency = [r.getMessage() for r in caplog.records
                   if r.getMessage().startswith("dictation_latency_ms=")]
        assert latency and latency[-1].endswith(" model_reload=1")
        app._cancel_idle_timer()

        # The next dictation has no reload, and its latency line says so.
        _dictate(app)
        assert engine.loads == 1
        latency = [r.getMessage() for r in caplog.records
                   if r.getMessage().startswith("dictation_latency_ms=")]
        assert "model_reload" not in latency[-1]
        app._cancel_idle_timer()

    def test_transcription_waits_for_a_slow_reload(self, trims):
        gate = threading.Event()
        engine = _Engine(load_gate=gate)
        app = _app(engine)
        app._on_idle_timeout()

        app.capture = _FakeCapture(_speech())
        app._on_dictation_start()  # reload starts, blocked on the gate
        stopper = threading.Thread(target=app._on_dictation_stop)
        stopper.start()
        stopper.join(timeout=0.2)
        assert stopper.is_alive()  # waiting for the model, not transcribing
        assert "transcribe" not in engine.events
        gate.set()
        stopper.join(timeout=5)
        assert engine.events == ["unload", "load", "transcribe"]
        assert app.injector.injected == ["Hello world "]
        app._cancel_idle_timer()

    def test_failed_reload_is_reported_and_transcription_still_tries(self, trims):
        engine = _Engine()
        app = _app(engine)
        app._on_idle_timeout()

        def broken():
            raise RuntimeError("disk gone")

        engine.load_model = broken
        app.capture = _FakeCapture(_speech())
        app._on_dictation_start()
        app._on_dictation_stop()
        # transcribe_batch is still called (and fails: the engine is unloaded)
        assert app.tray.states[-1] == "error"
        assert app._model_ready.is_set() and not app._released
        assert app.tray.device == "none"
        assert any("Reloading the model failed: disk gone" in msg
                   for msg in app.tray.notifications)
        app._cancel_idle_timer()

    def test_release_waits_for_the_lifecycle_lock_before_committing(self, trims):
        """The idle release marks the model released only once it owns
        _lifecycle_lock, so a press can't start a reload that loads first
        and then has its fresh model unloaded under it."""
        engine = _Engine()
        app = _app(engine)
        app._lifecycle_lock.acquire()  # a load/unload is in flight
        idle = threading.Thread(target=app._on_idle_timeout, daemon=True)
        try:
            idle.start()
            time.sleep(0.1)
            assert not app._released  # nothing committed yet
            app.capture = _FakeCapture(_speech())
            app._on_dictation_start()  # model still loaded: no reload
        finally:
            app._lifecycle_lock.release()
        idle.join(5)
        assert engine.unloads == 0  # it saw the dictation and backed off
        app._on_dictation_stop()
        assert engine.events == ["transcribe"]
        assert engine.loaded and not app._released
        app._cancel_idle_timer()

    def test_switch_click_while_busy_says_so(self):
        app = _app(_Engine())
        app._model_switch_lock.acquire()  # an idle release is unloading
        try:
            app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")
        finally:
            app._model_switch_lock.release()
        assert any("try again" in msg for msg in app.tray.notifications)

    def test_switch_while_released_ends_the_released_state(
        self, trims, monkeypatch, tmp_path
    ):
        import verbal_code.transcriber as transcriber_module

        old = _Engine()
        app = _app(old)
        app._config_path = str(tmp_path / "config.yaml")
        app._on_idle_timeout()
        monkeypatch.setattr(transcriber_module, "create_transcriber",
                            lambda config: _Engine())
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")
        assert "error" not in app.tray.states
        assert app.transcriber is not old
        assert not app._released and app._model_ready.is_set()
        assert app._idle_timer is not None
        app._cancel_idle_timer()


class _LiveEngine(_Engine):
    """A streaming engine whose recognizer must be loaded before any chunk."""

    supports_live_streaming = True
    stream_lost = False

    def __init__(self, load_gate=None):
        super().__init__(load_gate)
        self.chunks = 0

    def transcribe_stream(self, chunk):
        assert self.loaded, "chunk fed before the recognizer loaded"
        self.chunks += 1
        return iter(())

    def stream_finalize(self):
        return "hello world"


class _ChunkCapture(_FakeCapture):
    def __init__(self, n):
        super().__init__(_speech())
        self._queue = [_speech(0.064) for _ in range(n)]

    def get_chunk(self, timeout=0.1):
        if not self._queue:
            time.sleep(timeout / 10)
            return None
        return self._queue.pop(0)

    def get_all_chunks(self):
        rest, self._queue = self._queue, []
        return rest


def test_live_engine_buffers_chunks_until_the_reload_finishes(trims):
    gate = threading.Event()
    engine = _LiveEngine(load_gate=gate)
    app = _app(engine)
    app._live_injection = app._streaming_enabled = True
    app._on_idle_timeout()

    app.capture = _ChunkCapture(10)
    app._on_dictation_start()
    time.sleep(0.2)
    assert engine.chunks == 0  # waiting for the recognizer
    gate.set()
    app._on_dictation_stop()
    assert engine.chunks == 10  # every chunk was fed, none lost
    assert app.injector.injected == ["Hello world "]
    app._cancel_idle_timer()


def test_failed_live_reload_fails_the_dictation_visibly(trims, caplog):
    """A live engine that can't load mid-dictation must not end in an
    empty success (MCC-39): the stream thread's error reaches the tray."""
    caplog.set_level("INFO", logger="verbal_code")
    engine = _LiveEngine()
    app = _app(engine)
    app._live_injection = app._streaming_enabled = True
    app._on_idle_timeout()

    def broken():
        raise RuntimeError("model cache gone")

    engine.load_model = broken
    engine.transcribe_stream = lambda chunk: broken()
    app.capture = _ChunkCapture(3)
    app._on_dictation_start()
    time.sleep(0.1)
    app._on_dictation_stop()
    assert app.tray.states[-1] == "error"
    assert any("Live transcription failed" in msg
               for msg in app.tray.notifications)
    assert app.injector.injected == []
    assert not any(r.getMessage().startswith("dictation_latency_ms=")
                   for r in caplog.records)
    assert app._stream_failure is None  # cleared for the next dictation
    app._cancel_idle_timer()


class TestConfig:
    @pytest.mark.parametrize("value", [-1, "soon", True, 10 * 86400])
    def test_bad_values_exit(self, value, caplog):
        cfg = {"stt": {"engine": "parakeet", "release_after_idle_seconds": value}}
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config(cfg)
        assert "stt.release_after_idle_seconds" in caplog.text

    @pytest.mark.parametrize("value", [None, 0, 300, 90.5])
    def test_valid_values_load(self, value):
        validate_config({"stt": {"engine": "parakeet",
                                 "release_after_idle_seconds": value}})


def test_trim_runs_after_a_switch_unload(trims, monkeypatch, tmp_path):
    import verbal_code.transcriber as transcriber_module

    app = _app(_Engine(), seconds=0)
    app._config_path = str(tmp_path / "config.yaml")
    monkeypatch.setattr(transcriber_module, "create_transcriber",
                        lambda config: _Engine())
    app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")
    assert trims


class TestAutoDefault:
    """MCC-236: 60 s for transcribe_cpp unless the config says otherwise."""

    @pytest.mark.parametrize(("stt", "expected"), [
        ({"engine": "transcribe_cpp"}, 60),
        ({"engine": "transcribe_cpp", "release_after_idle_seconds": "auto"}, 60),
        ({"engine": "parakeet"}, 0),
        ({"engine": "parakeet", "release_after_idle_seconds": "auto"}, 0),
        ({}, 0),
        # An explicit value always wins, null and 0 included.
        ({"engine": "transcribe_cpp", "release_after_idle_seconds": None}, 0),
        ({"engine": "transcribe_cpp", "release_after_idle_seconds": 0}, 0),
        ({"engine": "transcribe_cpp", "release_after_idle_seconds": 300}, 300),
        ({"engine": "parakeet", "release_after_idle_seconds": 600}, 600),
    ])
    def test_seconds(self, stt, expected):
        from verbal_code.app import idle_release_seconds

        assert idle_release_seconds({"stt": stt}) == expected

    def test_auto_is_valid(self):
        validate_config({"stt": {"engine": "parakeet",
                                 "release_after_idle_seconds": "auto"}})

    def test_the_template_says_auto(self):
        import os

        import yaml

        path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "config.yaml")
        with open(path) as f:
            assert yaml.safe_load(f)["stt"]["release_after_idle_seconds"] == "auto"

    def test_a_switch_follows_the_engine(self, monkeypatch, tmp_path):
        import verbal_code.transcriber as transcriber_module

        app = _app(_Engine(), seconds=0)
        app.config["stt"]["release_after_idle_seconds"] = "auto"
        app._config_path = str(tmp_path / "config.yaml")
        monkeypatch.setattr(transcriber_module, "create_transcriber",
                            lambda config: _Engine())
        app._switch_model("transcribe_cpp", "parakeet-tdt-0.6b-v2")
        assert app._idle_release_seconds == 60 and app._idle_timer is not None
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v2")
        assert app._idle_release_seconds == 0
        app._cancel_idle_timer()
