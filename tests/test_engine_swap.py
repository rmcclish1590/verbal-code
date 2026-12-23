"""Per-engine dictation flow (MCC-125): drives ``_on_dictation_start`` /
``_on_dictation_stop`` with a spy transcriber that carries the engine's real
``supports_live_streaming``.
"""

import os
import tempfile
import threading

import numpy as np
import pytest

from verbal_code.address_itn import AddressNormalizer
from verbal_code.app import VerbalCode
from verbal_code.dictionary import DictionaryStore
from verbal_code.dictionary_corrector import DictionaryCorrector
from verbal_code.injector import TextProcessor
from verbal_code.transcriber import create_transcriber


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
        self.model: tuple[str, str] | None = None

    def set_state(self, state):
        self.states.append(state.value)

    def notify(self, title, msg):
        self.notifications.append(msg)

    def set_device(self, device):
        self.device = device

    def set_model(self, engine, model):
        self.model = (engine, model)


# --- Per-engine dictation flow ------------------------------------------------

_CHUNK = 1024
_SILENCE = np.zeros(8000, dtype=np.float32)  # 0.5s, trimmed before batch


def _speech(seconds=1.0):
    t = np.arange(int(16000 * seconds)) / 16000
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


class _ChunkedCapture:
    """Serves a recording chunk by chunk, like AudioCapture's read cursor."""

    def __init__(self, audio):
        self.audio = audio
        self._chunks = [audio[i : i + _CHUNK] for i in range(0, len(audio), _CHUNK)]
        self._pos = 0
        self._lock = threading.Lock()

    def start(self):
        pass

    def stop(self):
        return self.audio

    def get_chunk(self, timeout=0.1):
        with self._lock:
            if self._pos < len(self._chunks):
                self._pos += 1
                return self._chunks[self._pos - 1]
        threading.Event().wait(timeout)
        return None

    def get_all_chunks(self):
        with self._lock:
            rest = self._chunks[self._pos :]
            self._pos = len(self._chunks)
            return rest

    @property
    def chunk_count(self):
        return len(self._chunks)


class _SpyTranscriber:
    stream_lost = False

    def __init__(self, supports_live_streaming):
        self.supports_live_streaming = supports_live_streaming
        self.stream_chunks = 0
        self.finalize_calls = 0
        self.batch_audio: list[np.ndarray] = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def transcribe_stream(self, chunk):
        self.stream_chunks += 1
        return iter(())

    def stream_finalize(self):
        self.finalize_calls += 1
        return "tail words"

    def transcribe_batch(self, audio):
        self.batch_audio.append(audio)
        return "batch words"


class _FakeInjector:
    def __init__(self):
        self.injected: list[str] = []

    def inject(self, text):
        self.injected.append(text)


def _make_dictation_app(live, audio):
    real = create_transcriber({"stt": {"streaming_enabled": live}})
    app = object.__new__(VerbalCode)
    app.config = {"audio": {"sample_rate": 16000}}
    app.capture = _ChunkedCapture(audio)
    app.transcriber = _SpyTranscriber(real.supports_live_streaming)
    app.injector = _FakeInjector()
    app.text_processor = TextProcessor()
    app.tray = _FakeTray()
    app._TrayState = _TrayState
    app._dictation_lock = threading.Lock()
    app._gpu_retry_lock = threading.Lock()
    app._idle_release_seconds = 0
    app._idle_timer = None
    app._lifecycle_lock = threading.Lock()
    app._model_ready = threading.Event()
    app._model_ready.set()
    app._released = False
    app._reload_thread = None
    app._dictation_reloaded = False
    app._recording = False
    app._processing = False
    app._record_start = 0.0
    app._stream_thread = None
    app._stream_stop = threading.Event()
    app._stream_failure = None
    app._live_text = None
    app._live_blocked = False
    app._streaming_enabled = True
    app._live_injection = app.transcriber.supports_live_streaming
    app._trim_silence_enabled = True
    app._trim_threshold_db = -40.0
    app._log_transcripts = False
    app._max_record_seconds = 0  # no watchdog timer thread
    app._max_record_timer = None
    app._release_tail_s = 0.0
    app._tail_cancel = threading.Event()
    app._capture_free = threading.Event()
    app._capture_free.set()
    app._press_waiting = False
    app._released_while_waiting = False
    app._hotkey_mode = "hold"
    app._dictionary_enabled = False
    app.address_normalizer = AddressNormalizer()
    app.dictionary_store = DictionaryStore(
        os.path.join(tempfile.mkdtemp(), "dictionary.json"))
    app.dictionary_corrector = DictionaryCorrector(app.dictionary_store)
    app.hotkey = object()  # can't tell typed keys apart: types on release
    return app


@pytest.mark.parametrize("live", [False, True])
def test_dictation_follows_engine_streaming_contract(live):
    audio = np.concatenate([_SILENCE, _speech(), _SILENCE])
    app = _make_dictation_app(live, audio)
    spy = app.transcriber

    app._on_dictation_start()
    thread = app._stream_thread
    if live:
        assert thread is not None and thread.is_alive()
    else:
        assert thread is None  # MCC-42: no streaming loop for batch
    app._on_dictation_stop()

    # No orphaned streaming thread or busy state survives the dictation.
    assert app._stream_thread is None
    assert thread is None or not thread.is_alive()
    assert app._processing is False and app._recording is False
    assert spy.resets == 1

    if live:
        assert spy.stream_chunks == app.capture.chunk_count  # every chunk fed
        assert spy.finalize_calls == 1
        assert spy.batch_audio == []
        assert app.injector.injected == ["Tail words "]
    else:
        assert spy.stream_chunks == 0
        assert spy.finalize_calls == 0
        assert len(spy.batch_audio) == 1
        # trim_silence ran first: the leading/trailing silence is gone.
        assert len(spy.batch_audio[0]) < len(audio)
        assert app.injector.injected == ["Batch words "]
    assert app.tray.states[-1] == "idle"


def test_processing_flag_clears_when_transcription_fails():
    app = _make_dictation_app(False, _speech())

    def explode(audio):
        raise RuntimeError("engine exploded")

    app.transcriber.transcribe_batch = explode
    app._on_dictation_start()
    app._on_dictation_stop()

    assert app._processing is False
    assert app.tray.states[-1] == "error"
