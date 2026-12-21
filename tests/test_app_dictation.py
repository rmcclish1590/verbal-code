"""Dictation orchestration tests (MCC-25) — bare VerbalCode with fakes.

Covers the _on_dictation_stop pipeline end to end: guard clauses, silence
trimming, transcription failure, successful injection, and the live-streaming
finish path.
"""

import os
import tempfile
import threading
import time

import numpy as np
import pytest

from verbal_code.address_itn import AddressNormalizer
from verbal_code.app import VerbalCode
from verbal_code.dictionary import DictionaryStore
from verbal_code.dictionary_corrector import DictionaryCorrector
from verbal_code.injector import TextProcessor


class _TrayState:
    class _S:
        def __init__(self, value):
            self.value = value

    IDLE = _S("idle")
    LISTENING = _S("listening")
    PROCESSING = _S("processing")
    ERROR = _S("error")


class _FakeTray:
    def __init__(self):
        self.states = []
        self.notifications = []

    def set_state(self, state):
        self.states.append(state.value)

    def notify(self, title, msg):
        self.notifications.append(msg)

    def set_device(self, device):
        self.device = device

    def set_model(self, engine, model):
        self.model = (engine, model)


class _FakeCapture:
    def __init__(self, audio):
        self.audio = audio
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True
        return self.audio

    def get_chunk(self, timeout=0.1):
        return None

    def get_all_chunks(self):
        return []


class _FakeTranscriber:
    supports_live_streaming = False

    def __init__(self, text="hello world", fail=False, tail=""):
        self.text = text
        self.fail = fail
        self.tail = tail
        self.batch_calls = 0

    def transcribe_batch(self, audio):
        self.batch_calls += 1
        if self.fail:
            raise RuntimeError("engine exploded")
        return self.text

    def stream_finalize(self):
        return self.tail

    def reset(self):
        return None


class _FakeInjector:
    def __init__(self):
        self.injected = []

    def inject(self, text):
        self.injected.append(text)


def _make_app(audio, transcriber, live=False):
    app = object.__new__(VerbalCode)
    app.config = {"audio": {"sample_rate": 16000}}
    app.capture = _FakeCapture(audio)
    app.transcriber = transcriber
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
    app._switch_fits = lambda config, engine, model: (True, "")
    app._recording = True
    app._processing = False
    app._record_start = 0.0
    app._stream_thread = None
    app._stream_stop = threading.Event()
    app._stream_failure = None
    app._live_injection = live
    app._streaming_enabled = live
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
    app._hotkey_mode = "hold"
    app._dictionary_enabled = True
    app.dictionary_store = DictionaryStore(
        os.path.join(tempfile.mkdtemp(), "dictionary.json")
    )
    app.dictionary_corrector = DictionaryCorrector(app.dictionary_store)
    app.address_normalizer = AddressNormalizer(on_spelled=app._on_spelled_term)
    return app


def _speech(seconds=1.0):
    t = np.arange(int(16000 * seconds)) / 16000
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


class TestDictationStop:
    def test_happy_path_injects_processed_text(self):
        app = _make_app(_speech(), _FakeTranscriber(text="hello world"))
        app._on_dictation_stop()

        assert app.injector.injected == ["Hello world "]
        assert app.transcriber.batch_calls == 1
        assert app.tray.states[-1] == "idle"
        assert not app._recording
        assert app.capture.stopped

    def test_no_active_recording_is_a_noop(self):
        app = _make_app(_speech(), _FakeTranscriber())
        app._recording = False
        app._on_dictation_stop()

        assert app.transcriber.batch_calls == 0
        assert app.injector.injected == []

    def test_short_audio_skips_transcription(self):
        app = _make_app(_speech(seconds=0.1), _FakeTranscriber())
        app._on_dictation_stop()

        assert app.transcriber.batch_calls == 0
        assert app.injector.injected == []
        assert app.tray.states[-1] == "idle"

    def test_pure_silence_skips_transcription(self):
        silence = np.zeros(16000, dtype=np.float32)
        app = _make_app(silence, _FakeTranscriber())
        app._on_dictation_stop()

        assert app.transcriber.batch_calls == 0
        assert app.tray.states[-1] == "idle"

    def test_transcription_failure_sets_error_state(self):
        app = _make_app(_speech(), _FakeTranscriber(fail=True))
        app._on_dictation_stop()

        assert app.injector.injected == []
        assert app.tray.states[-1] == "error"
        assert any("failed" in n.lower() for n in app.tray.notifications)

    def test_empty_transcription_is_not_injected(self):
        app = _make_app(_speech(), _FakeTranscriber(text="   "))
        app._on_dictation_stop()

        assert app.injector.injected == []
        assert app.tray.states[-1] == "idle"

    def test_trim_disabled_passes_raw_audio(self):
        silence = np.zeros(16000, dtype=np.float32)
        app = _make_app(silence, _FakeTranscriber(text="ok"))
        app._trim_silence_enabled = False
        app._on_dictation_stop()

        assert app.transcriber.batch_calls == 1  # silence still transcribed


class TestLiveDictationStop:
    def test_live_path_flushes_tail_and_skips_batch(self):
        transcriber = _FakeTranscriber(tail="last words")
        transcriber.supports_live_streaming = True
        app = _make_app(_speech(), transcriber, live=True)
        app._on_dictation_stop()

        assert transcriber.batch_calls == 0
        assert app.injector.injected == ["Last words "]
        assert app.tray.states[-1] == "idle"

    def test_live_path_with_empty_tail_goes_idle(self):
        transcriber = _FakeTranscriber(tail="")
        transcriber.supports_live_streaming = True
        app = _make_app(_speech(), transcriber, live=True)
        app._on_dictation_stop()

        assert app.injector.injected == []
        assert app.tray.states[-1] == "idle"

    def test_live_path_joins_stream_thread(self):
        transcriber = _FakeTranscriber(tail="")
        transcriber.supports_live_streaming = True
        app = _make_app(_speech(), transcriber, live=True)
        ran = threading.Event()

        def _fake_stream():
            ran.wait(2.0)

        thread = threading.Thread(target=_fake_stream)
        thread.start()
        app._stream_thread = thread
        ran.set()
        app._on_dictation_stop()

        assert app._stream_thread is None
        assert not thread.is_alive()


class TestStreamingThreadGating:
    """MCC-42: streaming runs only when its text can be injected live.

    For engines with revisable partials the loop would re-transcribe the
    whole session every interval (O(n²) CPU) just to produce debug logs.
    """

    def test_no_stream_thread_without_live_injection(self):
        app = _make_app(_speech(), _FakeTranscriber())
        app._recording = False
        app._streaming_enabled = True  # on, but the engine can't inject live
        app._live_injection = False
        app._max_record_seconds = 0
        app._on_dictation_start()
        try:
            assert app._stream_thread is None
            assert app.capture.started
        finally:
            app._recording = False

    def test_stream_thread_starts_with_live_injection(self):
        transcriber = _FakeTranscriber()
        transcriber.supports_live_streaming = True
        app = _make_app(_speech(), transcriber, live=True)
        app._recording = False
        app._max_record_seconds = 0
        app._on_dictation_start()
        try:
            assert app._stream_thread is not None
        finally:
            app._join_stream_thread()
            app._recording = False


class TestMaxRecordingDuration:
    """MCC-41: a forgotten toggle-mode recording must not grow forever."""

    def test_watchdog_stops_recording_and_transcribes(self):
        app = _make_app(_speech(), _FakeTranscriber(text="captured anyway"))
        app._on_max_duration_reached()

        assert app.capture.stopped
        assert not app._recording
        assert app.transcriber.batch_calls == 1
        assert app.injector.injected == ["Captured anyway "]
        assert any(
            "Maximum recording length" in n for n in app.tray.notifications
        )

    def test_watchdog_is_a_noop_when_not_recording(self):
        app = _make_app(_speech(), _FakeTranscriber())
        app._recording = False
        app._on_max_duration_reached()

        assert not app.capture.stopped
        assert app.transcriber.batch_calls == 0
        assert app.tray.notifications == []

    def test_normal_stop_cancels_the_watchdog(self):
        app = _make_app(_speech(), _FakeTranscriber())
        timer = threading.Timer(3600, lambda: None)
        timer.daemon = True
        timer.start()
        app._max_record_timer = timer
        app._on_dictation_stop()

        assert app._max_record_timer is None
        timer.join(timeout=1.0)  # cancelled timer thread exits promptly
        assert not timer.is_alive()


class _Mic:
    """A microphone with a clock (MCC-247): ``heard`` is what it delivered
    by the release; after ``release()`` it keeps hearing ``after`` until
    the stream stops. Opening a second stream is an error."""

    def __init__(self, heard, after=None, sample_rate=16000):
        self.heard = heard
        self.after = (after if after is not None
                      else np.full(sample_rate * 3, 0.25, np.float32))
        self.sample_rate = sample_rate
        self.open = True  # the helper's app is already recording
        self.released_at = None
        self.stopped_at = None
        self.starts = 0

    def release(self):
        self.released_at = time.monotonic()

    def start(self):
        assert not self.open, "two streams open"
        self.open = True
        self.starts += 1

    def stop(self):
        assert self.open
        self.open = False
        self.stopped_at = time.monotonic()
        since = self.stopped_at - (self.released_at or self.stopped_at)
        audio = np.concatenate(
            [self.heard, self.after[: int(since * self.sample_rate)]])
        self.released_at = None
        return audio

    def get_chunk(self, timeout=0.1):
        return None

    def get_all_chunks(self):
        return []


class _AudioSpy(_FakeTranscriber):
    def __init__(self):
        super().__init__()
        self.audio = []

    def transcribe_batch(self, audio):
        self.audio.append(audio)
        return super().transcribe_batch(audio)


def _tail_app(tail_s=0.3, heard=None):
    app = _make_app(None, _AudioSpy())
    app.capture = _Mic(_speech() if heard is None else heard)
    app._trim_silence_enabled = False  # count every sample the engine gets
    app._release_tail_s = tail_s
    return app


def _release(app):
    app.capture.release()
    app._on_dictation_stop()


class TestReleaseTail:
    """MCC-247: the microphone keeps recording after the release."""

    def test_records_the_tail_after_the_release(self):
        app = _tail_app(0.3)
        _release(app)
        (audio,) = app.transcriber.audio
        tail = len(audio) - 16000
        assert 0.3 * 16000 <= tail < 0.45 * 16000
        assert np.all(audio[16000:] == 0.25)  # what followed the release
        assert app.injector.injected == ["Hello world "]

    def test_zero_turns_the_tail_off(self):
        app = _tail_app(0.0)
        _release(app)
        (audio,) = app.transcriber.audio
        assert len(audio) == 16000

    def test_processing_shows_at_the_release(self):
        app = _tail_app(0.5)
        worker = threading.Thread(target=_release, args=(app,))
        worker.start()
        time.sleep(0.15)
        assert app.tray.states[-1] == "processing"
        assert app.capture.open  # still recording the tail
        assert not app._recording and app._processing
        worker.join()
        assert app.tray.states[-1] == "idle"

    def test_watchdog_stop_adds_no_tail(self):
        app = _tail_app(1.0)
        app.capture.release()
        t0 = time.monotonic()
        app._on_max_duration_reached()
        assert app.capture.stopped_at - t0 < 0.2
        (audio,) = app.transcriber.audio
        assert len(audio) < 16000 + 0.2 * 16000

    def test_latency_still_counts_from_the_release(self, caplog):
        app = _tail_app(0.3)
        with caplog.at_level("INFO", logger="verbal_code"):
            _release(app)
        (ms,) = [int(r.message.split("=")[1]) for r in caplog.records
                 if r.message.startswith("dictation_latency_ms=")]
        assert ms >= 300

    def test_a_tap_is_still_too_short(self):
        app = _tail_app(0.3, heard=_speech(seconds=0.1))
        _release(app)
        assert app.transcriber.batch_calls == 0
        assert app.tray.states[-1] == "idle"

    def test_a_press_during_the_tail_ends_it_and_keeps_its_audio(self):
        app = _tail_app(1.0)
        first = threading.Thread(target=_release, args=(app,))
        first.start()
        time.sleep(0.2)
        t0 = time.monotonic()
        app._on_dictation_start()  # the next dictation, mid-tail
        assert time.monotonic() - t0 < 0.5  # it didn't sit out the tail
        assert app._recording
        assert app.capture.starts == 1  # one stream at a time (_Mic asserts)
        first.join()
        (audio,) = app.transcriber.audio
        # The first dictation kept what followed its release, up to the press.
        assert 0.15 * 16000 <= len(audio) - 16000 <= 0.45 * 16000
        # The second one records and transcribes normally.
        app.capture.heard = _speech()
        _release(app)
        assert len(app.transcriber.audio) == 2
        assert app._capture_free.is_set()

    def test_live_press_during_the_tail_finishes_the_first_stream_first(self):
        """A live engine: the first dictation's stream thread is drained
        and its last text flushed before the next press resets the engine
        or opens the microphone again."""
        events = []

        class _LiveMic(_Mic):
            def __init__(self):
                super().__init__(_speech())
                self.open = False

            def start(self):
                events.append("capture start")
                super().start()

            def stop(self):
                events.append("capture stop")
                return super().stop()

        class _Live(_FakeTranscriber):
            supports_live_streaming = True

            def transcribe_stream(self, chunk):
                return iter(())

            def stream_finalize(self):
                events.append("finalize")
                return "first tail" if events.count("finalize") == 1 else ""

            def reset(self):
                events.append("reset")

        app = _make_app(None, _Live(), live=True)
        app.capture = _LiveMic()
        app._release_tail_s = 1.0
        app._recording = False
        app._on_dictation_start()
        first_thread = app._stream_thread
        assert first_thread is not None
        events.clear()

        first = threading.Thread(target=_release, args=(app,), daemon=True)
        first.start()
        time.sleep(0.2)
        app._on_dictation_start()  # mid-tail
        second_thread = app._stream_thread
        try:
            first.join(timeout=10)
            assert not first.is_alive()
            assert events[:4] == ["capture stop", "finalize", "reset",
                                  "capture start"]
            assert not first_thread.is_alive()
            assert second_thread is not first_thread and second_thread.is_alive()
            assert app.injector.injected == ["First tail "]
            # The second dictation still streams, then ends normally.
            second = threading.Thread(target=_release, args=(app,), daemon=True)
            second.start()
            second.join(timeout=10)
            assert not second.is_alive()
            assert not second_thread.is_alive()
        finally:  # a failure mustn't leave a dictation running
            app._stream_stop.set()
            if app._max_record_timer is not None:
                app._max_record_timer.cancel()

    def test_press_in_the_tail_during_a_reload_does_not_deadlock(self):
        """A live engine whose model is reloading after an idle release:
        the first dictation's stream waits for the model, and the reload
        needs _dictation_lock before it reports ready, so a press that
        waits for the tail must not hold that lock (review of MCC-247)."""

        class _Live(_FakeTranscriber):
            supports_live_streaming = True

            def transcribe_stream(self, chunk):
                return iter(())

            def stream_finalize(self):
                return ""

            def reset(self):
                pass

            def load_model(self):
                time.sleep(0.5)

        app = _make_app(None, _Live(), live=True)
        app.capture = _Mic(_speech())
        app.capture.open = False
        app._release_tail_s = 0.3
        app._recording = False
        app._released = True
        app._model_ready.clear()
        try:
            app._on_dictation_start()  # starts the reload
            first = threading.Thread(target=_release, args=(app,), daemon=True)
            first.start()
            time.sleep(0.1)
            second = threading.Thread(target=app._on_dictation_start, daemon=True)
            second.start()  # mid-tail, mid-reload
            second.join(timeout=3)
            first.join(timeout=3)
            assert not second.is_alive() and not first.is_alive()
            assert app._model_ready.is_set()
            assert app._recording and app.capture.open
            _release(app)
            assert not app._recording
        finally:
            app._stream_stop.set()
            app._model_ready.set()
            if app._max_record_timer is not None:
                app._max_record_timer.cancel()

    def test_release_while_a_press_waits_for_the_tail_records_nothing(self):
        """A press and release that both land while the last dictation's
        capture is still closing must not leave a recording running."""
        app = _make_app(None, _FakeTranscriber())
        app.capture = _Mic(_speech())
        app.capture.open = False
        app._recording = False
        app._capture_free.clear()  # the last dictation's tail is closing
        press = threading.Thread(target=app._on_dictation_start, daemon=True)
        press.start()
        time.sleep(0.1)
        assert app._tail_cancel.is_set() and app._press_waiting
        release = threading.Thread(target=app._on_dictation_stop, daemon=True)
        release.start()
        release.join(timeout=5)
        app._capture_free.set()
        press.join(timeout=5)
        assert not release.is_alive() and not press.is_alive()
        assert not app._recording and not app.capture.open
        assert not app._press_waiting
        # The next press starts normally.
        app._on_dictation_start()
        assert app._recording and app.capture.open
        _release(app)

    def test_toggle_press_while_a_press_waits_cancels_it(self):
        app = _make_app(None, _FakeTranscriber())
        app._hotkey_mode = "toggle"
        app.capture = _Mic(_speech())
        app.capture.open = False
        app._recording = False
        app._capture_free.clear()
        press = threading.Thread(target=app._on_hotkey_pressed, daemon=True)
        press.start()
        time.sleep(0.1)
        stop = threading.Thread(target=app._on_hotkey_pressed, daemon=True)
        stop.start()  # the second toggle press
        stop.join(timeout=5)
        app._capture_free.set()
        press.join(timeout=5)
        assert not stop.is_alive() and not press.is_alive()
        assert not app._recording and not app.capture.open

    @pytest.mark.parametrize("mode,events,records", [
        ("hold", "P", True),
        ("hold", "PR", False),
        ("hold", "PRP", True),  # the key is down again: record
        ("hold", "PRPR", False),
        ("toggle", "P", True),
        ("toggle", "PP", False),
        ("toggle", "PPP", True),  # on, off, on
    ])
    def test_presses_and_releases_while_a_press_waits(self, mode, events, records):
        """Hotkey events that land while a press waits for the last
        dictation's capture to close: the outcome is what the keys say."""
        app = _make_app(None, _FakeTranscriber())
        app._hotkey_mode = mode
        app.capture = _Mic(_speech())
        app.capture.open = False
        app._recording = False
        app._capture_free.clear()  # the last dictation's tail is closing
        first = threading.Thread(target=app._on_hotkey_pressed, daemon=True)
        first.start()
        deadline = time.monotonic() + 5
        while not app._press_waiting and time.monotonic() < deadline:
            time.sleep(0.01)
        assert app._press_waiting
        for event in events[1:]:
            handler = (app._on_hotkey_pressed if event == "P"
                       else app._on_hotkey_released)
            t = threading.Thread(target=handler, daemon=True)
            t.start()
            t.join(timeout=5)
            assert not t.is_alive()
        app._capture_free.set()
        first.join(timeout=5)
        assert not first.is_alive()
        assert app._recording is records and app.capture.open is records
        assert not app._press_waiting
        if records:
            _release(app)

    def test_the_watchdog_never_cancels_a_waiting_press(self):
        app = _make_app(None, _FakeTranscriber())
        app.capture = _Mic(_speech())
        app.capture.open = False
        app._recording = False
        app._capture_free.clear()
        press = threading.Thread(target=app._on_dictation_start, daemon=True)
        press.start()
        deadline = time.monotonic() + 5
        while not app._press_waiting and time.monotonic() < deadline:
            time.sleep(0.01)
        app._on_dictation_stop(tail=False)  # a late watchdog
        app._capture_free.set()
        press.join(timeout=5)
        assert app._recording and app.capture.open
        _release(app)

    def test_capture_failure_still_ends_the_dictation(self):
        app = _tail_app(0.0)

        def boom():
            raise RuntimeError("stream died")

        app.capture.stop = boom
        with pytest.raises(RuntimeError):
            app._on_dictation_stop()
        assert not app._processing
        assert app._capture_free.is_set()


class TestBatchAudioLogLine:
    """MCC-246: one line per batch dictation says what the trim took from
    each end and how loud the end was; never any text."""

    @staticmethod
    def _lines(caplog):
        return [r.message for r in caplog.records
                if r.message.startswith("Batch audio:")]

    def test_one_line_per_batch_dictation(self, caplog):
        quiet = np.zeros(8000, dtype=np.float32)
        audio = np.concatenate([quiet, _speech(), quiet, quiet, quiet, quiet])
        app = _make_app(audio, _FakeTranscriber(text="my secret password"))
        with caplog.at_level("INFO", logger="verbal_code"):
            app._on_dictation_stop()
        (line,) = self._lines(caplog)
        # 0.5 s of leading silence less the 150 ms padding; 2.0 s of trailing
        # silence less the 1 s hangover (MCC-248).
        assert line.startswith("Batch audio: trimmed 0.33s from the start, "
                               "1.00s from the end; last 300 ms at -inf dBFS")
        assert not any("secret" in r.message for r in caplog.records)

    def test_logged_when_nothing_is_trimmed(self, caplog):
        app = _make_app(_speech(), _FakeTranscriber(text="ok"))
        app._trim_silence_enabled = False
        with caplog.at_level("INFO", logger="verbal_code"):
            app._on_dictation_stop()
        (line,) = self._lines(caplog)
        assert line.startswith("Batch audio: trimmed 0.00s from the start, "
                               "0.00s from the end; last 300 ms at -9.0 dBFS")

    def test_logged_before_a_no_speech_skip(self, caplog):
        app = _make_app(np.zeros(16000, dtype=np.float32), _FakeTranscriber())
        with caplog.at_level("INFO", logger="verbal_code"):
            app._on_dictation_stop()
        (line,) = self._lines(caplog)
        assert "1.00s from the end" in line
        assert app.transcriber.batch_calls == 0

    def test_live_dictation_logs_no_batch_line(self, caplog):
        transcriber = _FakeTranscriber(tail="last words")
        transcriber.supports_live_streaming = True
        app = _make_app(_speech(), transcriber, live=True)
        with caplog.at_level("INFO", logger="verbal_code"):
            app._on_dictation_stop()
        assert self._lines(caplog) == []


class TestTranscriptLogging:
    """MCC-38: transcript content must stay out of the logs by default."""

    def test_transcript_text_not_logged_by_default(self, caplog):
        app = _make_app(_speech(), _FakeTranscriber(text="my secret password"))
        with caplog.at_level("DEBUG", logger="verbal_code"):
            app._on_dictation_stop()
        assert not any("secret password" in r.message for r in caplog.records)
        assert any(
            r.message == "Transcribed 19 chars" for r in caplog.records
        )  # "My secret password " after processing

    def test_transcript_text_logged_when_opted_in(self, caplog):
        app = _make_app(_speech(), _FakeTranscriber(text="hello world"))
        app._log_transcripts = True
        with caplog.at_level("INFO", logger="verbal_code"):
            app._on_dictation_stop()
        assert any("Hello world" in r.message for r in caplog.records)

    def test_stream_text_not_logged_by_default(self, caplog):
        app = _make_app(_speech(), _FakeTranscriber())
        app.transcriber.transcribe_stream = lambda chunk: iter(["stream secret"])
        with caplog.at_level("DEBUG", logger="verbal_code"):
            app._emit_stream_text(np.zeros(160, dtype=np.float32))
        assert not any("stream secret" in r.message for r in caplog.records)
        assert any("13 chars" in r.message for r in caplog.records)

    def test_stream_text_logged_when_opted_in(self, caplog):
        app = _make_app(_speech(), _FakeTranscriber())
        app._log_transcripts = True
        app.transcriber.transcribe_stream = lambda chunk: iter(["stream words"])
        with caplog.at_level("DEBUG", logger="verbal_code"):
            app._emit_stream_text(np.zeros(160, dtype=np.float32))
        assert any("stream words" in r.message for r in caplog.records)


class TestDictationLatencyLogging:
    def test_successful_cycle_logs_latency(self, caplog):
        app = _make_app(_speech(), _FakeTranscriber(text="hello"))
        with caplog.at_level("INFO", logger="verbal_code"):
            app._on_dictation_stop()
        lines = [
            r.message for r in caplog.records if "dictation_latency_ms=" in r.message
        ]
        assert len(lines) == 1
        latency = int(lines[0].split("=")[1])
        assert 0 <= latency < 60_000

    def test_skipped_cycle_logs_no_latency(self, caplog):
        app = _make_app(_speech(seconds=0.1), _FakeTranscriber())
        with caplog.at_level("INFO", logger="verbal_code"):
            app._on_dictation_stop()
        assert not any("dictation_latency_ms=" in r.message for r in caplog.records)

    def test_failed_transcription_logs_no_latency(self, caplog):
        app = _make_app(_speech(), _FakeTranscriber(fail=True))
        with caplog.at_level("INFO", logger="verbal_code"):
            app._on_dictation_stop()
        assert not any("dictation_latency_ms=" in r.message for r in caplog.records)

    def test_failed_injection_logs_no_latency(self, caplog):
        app = _make_app(_speech(), _FakeTranscriber(text="hello"))

        def _boom(text):
            raise RuntimeError("no display")

        app.injector.inject = _boom
        with caplog.at_level("INFO", logger="verbal_code"):
            app._on_dictation_stop()
        assert not any("dictation_latency_ms=" in r.message for r in caplog.records)

    def test_live_cycle_logs_latency(self, caplog):
        transcriber = _FakeTranscriber(tail="last words")
        transcriber.supports_live_streaming = True
        app = _make_app(_speech(), transcriber, live=True)
        with caplog.at_level("INFO", logger="verbal_code"):
            app._on_dictation_stop()
        assert any("dictation_latency_ms=" in r.message for r in caplog.records)

    def test_live_cycle_with_empty_tail_still_logs(self, caplog):
        transcriber = _FakeTranscriber(tail="")
        transcriber.supports_live_streaming = True
        app = _make_app(_speech(), transcriber, live=True)
        with caplog.at_level("INFO", logger="verbal_code"):
            app._on_dictation_stop()
        assert any("dictation_latency_ms=" in r.message for r in caplog.records)


class TestAddressPass:
    """MCC-189: spoken addresses are written out before injection."""

    def test_spoken_address_is_injected_written(self):
        app = _make_app(_speech(), _FakeTranscriber(text="Ryan at Liatrill.com"))
        app._on_dictation_stop()
        assert app.injector.injected == ["ryan@liatrill.com "]

    def test_disabled_pass_leaves_the_words(self):
        app = _make_app(_speech(), _FakeTranscriber(text="ryan at liatrio dot com"))
        app.address_normalizer = None
        app._on_dictation_stop()
        assert app.injector.injected == ["Ryan at liatrio dot com "]

    def test_colon_inside_an_address_is_not_punctuation(self):
        app = _make_app(
            _speech(),
            _FakeTranscriber(text="see http colon slash slash localhost colon 8080"),
        )
        app._on_dictation_stop()
        assert app.injector.injected == ["See http://localhost:8080 "]


class TestAddressDictionaryIntegration:
    """MCC-192: the dictionary spells the words, address ITN the structure."""

    def test_dictionary_term_fixes_a_misheard_domain(self):
        app = _make_app(_speech(), _FakeTranscriber(text="Ryan at Liatreo.com"))
        app.dictionary_store.add("liatrio")
        app._on_dictation_stop()
        assert app.injector.injected == ["ryan@liatrio.com "]

    def test_split_domain_with_a_spurious_at_is_repaired_first(self):
        app = _make_app(
            _speech(), _FakeTranscriber(text="ryan at lee at treo dot com")
        )
        app.dictionary_store.add("Liatrio", variants=["lee at treo"], address=True)
        app._on_dictation_stop()
        assert app.injector.injected == ["ryan@liatrio.com "]

    def test_mixed_case_term_is_lowercase_in_the_address(self):
        app = _make_app(_speech(), _FakeTranscriber(text="ryan at lia trio dot com"))
        app.dictionary_store.add("LiaTrio", address=True)
        app._on_dictation_stop()
        assert app.injector.injected == ["ryan@liatrio.com "]

    def test_dictionary_runs_before_address_itn(self, monkeypatch):
        app = _make_app(_speech(), _FakeTranscriber(text="x"))
        calls = []
        monkeypatch.setattr(
            app, "_apply_dictionary", lambda t: calls.append("dictionary") or t
        )
        monkeypatch.setattr(
            app.address_normalizer,
            "normalize",
            lambda t: calls.append("address") or t,
        )
        app._postprocess("ryan at liatrio dot com")
        assert calls == ["dictionary", "address"]

    def test_reversed_order_would_lose_the_domain(self):
        # Why the order matters: ITN first turns the spurious "at" into "@",
        # and the dictionary can no longer find "lee at treo".
        store = DictionaryStore(os.path.join(tempfile.mkdtemp(), "d.json"))
        store.add("Liatrio", variants=["lee at treo"], address=True)
        corrector = DictionaryCorrector(store)
        text = "ryan at lee at treo dot com"
        itn_first = corrector.correct(AddressNormalizer().normalize(text))
        assert "liatrio" not in itn_first.lower()

    def test_spelled_term_becomes_a_disabled_candidate(self, caplog):
        app = _make_app(
            _speech(),
            _FakeTranscriber(text="ryan at m c c l i s h dot com"),
        )
        with caplog.at_level("INFO", logger="verbal_code"):
            app._on_dictation_stop()
        assert app.injector.injected == ["ryan@mcclish.com "]
        entry = app.dictionary_store.lookup("mcclish")
        assert entry is not None
        assert (entry.source, entry.enabled, entry.address) == (
            "spelled",
            False,
            True,
        )
        assert "mcclish" not in caplog.text

    def test_spelled_term_is_offered_once(self):
        app = _make_app(_speech(), _FakeTranscriber(text="m c c l i s h at x dot io"))
        app._on_dictation_stop()
        app._recording = True
        app._on_dictation_stop()
        assert [e.term for e in app.dictionary_store.entries] == ["mcclish"]

    def test_existing_term_is_not_replaced_by_a_candidate(self):
        app = _make_app(_speech(), _FakeTranscriber(text="m c c l i s h at x dot io"))
        app.dictionary_store.add("McClish")
        app._on_dictation_stop()
        entry = app.dictionary_store.lookup("mcclish")
        assert (entry.term, entry.source, entry.enabled) == ("McClish", "manual", True)


class TestGpuFallbackMidSession:
    """MCC-197: a GPU failure during a dictation must not lose it."""

    @pytest.fixture
    def whisper_on_gpu(self, monkeypatch):
        import sys
        import types

        from verbal_code.transcriber import WhisperTranscriber

        devices: list[str] = []

        class WhisperModel:
            def __init__(self, model_size, **kwargs):
                self.device = kwargs["device"]
                devices.append(self.device)

        class BatchedInferencePipeline:
            def __init__(self, model):
                self.model = model

            def transcribe(self, audio, **kwargs):
                if self.model.device == "cuda" and kwargs.get("beam_size") != 1:
                    raise RuntimeError("HIP error: an illegal memory access")
                seg = types.SimpleNamespace(text="hello world")
                info = types.SimpleNamespace(language="en", language_probability=1.0)
                return [seg], info

        module = types.SimpleNamespace(
            WhisperModel=WhisperModel,
            BatchedInferencePipeline=BatchedInferencePipeline,
        )
        monkeypatch.setitem(sys.modules, "faster_whisper", module)
        monkeypatch.setattr("verbal_code.transcriber.cuda_device_count",
                            lambda: (1, ""))
        monkeypatch.setattr("verbal_code.transcriber._replaced_rocm_reason",
                            lambda: None)
        monkeypatch.setattr(WhisperTranscriber, "_gpu_label", lambda self: "idx 0")
        monkeypatch.setattr(WhisperTranscriber, "_vram_shortfall", lambda self: None)
        transcriber = WhisperTranscriber(cpu_threads=2)
        transcriber.load_model()
        assert transcriber.device == "cuda"
        return transcriber, devices

    def test_dictation_is_retried_on_cpu_and_later_ones_stay_there(
        self, whisper_on_gpu
    ):
        transcriber, devices = whisper_on_gpu
        app = _make_app(_speech(), transcriber)

        app._on_dictation_stop()

        assert app.injector.injected == ["Hello world "]
        assert app.tray.states[-1] == "idle"
        assert transcriber.device == "cpu"
        # The notification names the cause (MCC-206), and the tray shows CPU.
        assert app.tray.notifications == [
            "Whisper is running on the CPU: GPU transcription failed "
            "(RuntimeError: HIP error: an illegal memory access) "
            "(run verbal-code --doctor)"
        ]
        assert app.tray.device == "CPU"
        assert not transcriber.gpu_retry_pending  # not a low-VRAM cause

        # The next dictation runs on the CPU model; no second notification.
        app.capture = _FakeCapture(_speech())
        app._recording = True
        app._on_dictation_stop()
        # (Capitalisation carries across dictations: no sentence end yet.)
        assert app.injector.injected == ["Hello world ", "hello world "]
        assert devices == ["cuda", "cpu"]
        assert len(app.tray.notifications) == 1

    def test_engines_without_gpu_never_notify(self):
        app = _make_app(_speech(), _FakeTranscriber(text="hello world"))
        app._on_dictation_stop()
        assert app.tray.notifications == []


class _InlineThread:
    """threading.Thread stand-in that runs the target on start()."""

    def __init__(self, target, args=(), daemon=None):
        self._target, self._args = target, args

    def start(self):
        self._target(*self._args)


class TestNoSilentCpuFallback:
    """MCC-206: device indicator, notification under auto, GPU retry and
    gpu_required, end to end through the app."""

    LOW = 16 * 1024**3 - 200 * 1024**2

    @pytest.fixture
    def gpu(self, monkeypatch):
        import sys

        from tests.test_transcriber import _fake_detect, _GpuFakeWhisper
        from verbal_code.transcriber import WhisperTranscriber

        fake = _GpuFakeWhisper()
        monkeypatch.setitem(sys.modules, "faster_whisper", fake.module)
        monkeypatch.setattr("verbal_code.transcriber.cuda_device_count",
                            lambda: (1, ""))
        monkeypatch.setattr("verbal_code.transcriber._replaced_rocm_reason",
                            lambda: None)
        monkeypatch.setattr(WhisperTranscriber, "_gpu_label", lambda self: "idx 0")
        fake.vram = {"total": 16 * 1024**3, "used": 1024**3}
        _fake_detect(monkeypatch, fake.vram)
        monkeypatch.setattr("verbal_code.app.threading.Thread", _InlineThread)
        return fake

    def test_low_vram_under_auto_notifies_once_then_returns_to_gpu(self, gpu):
        from verbal_code.transcriber import WhisperTranscriber

        gpu.vram["used"] = self.LOW
        transcriber = WhisperTranscriber(cpu_threads=2)
        transcriber.load_model()
        app = _make_app(_speech(), transcriber)
        app._refresh_device()
        app._report_gpu_fallback()  # what start() does after the load
        assert app.tray.device == "CPU"
        assert len(app.tray.notifications) == 1
        assert app.tray.notifications[0].startswith(
            "Whisper is running on the CPU: not enough free GPU memory")

        # Still short after a dictation: stays on CPU, no new notification.
        app._on_dictation_stop()
        assert app.injector.injected == ["Heard on cpu "]
        assert transcriber.device == "cpu" and len(app.tray.notifications) == 1

        # VRAM frees up: the retry after the next dictation moves to the GPU.
        gpu.vram["used"] = 1024**3
        app.capture = _FakeCapture(_speech())
        app._recording = True
        app._on_dictation_stop()
        assert app.injector.injected[-1] == "heard on cpu "  # this one: CPU
        assert transcriber.device == "cuda"
        assert app.tray.device == "GPU"
        assert app.tray.notifications[-1] == "Whisper is back on the GPU"

        app.capture = _FakeCapture(_speech())
        app._recording = True
        app._on_dictation_stop()
        assert app.injector.injected[-1] == "heard on cuda "

    def test_no_retry_while_a_dictation_is_in_flight(self, gpu):
        from verbal_code.transcriber import WhisperTranscriber

        gpu.vram["used"] = self.LOW
        transcriber = WhisperTranscriber(cpu_threads=2)
        transcriber.load_model()
        gpu.vram["used"] = 1024**3
        app = _make_app(_speech(), transcriber)
        for flag in ("_recording", "_processing"):
            app._recording = app._processing = False
            setattr(app, flag, True)
            app._retry_gpu()
            assert transcriber.device == "cpu"
        app._recording = app._processing = False
        app._retry_gpu()
        assert transcriber.device == "cuda"

    def test_gpu_required_dictation_ends_with_a_visible_error(self, gpu):
        from verbal_code.transcriber import WhisperTranscriber

        transcriber = WhisperTranscriber(cpu_threads=2, gpu_required=True)
        transcriber.load_model()
        gpu.fail_transcribe_on_cuda = True
        app = _make_app(_speech(), transcriber)

        app._on_dictation_stop()
        assert app.injector.injected == []
        assert app.tray.states[-1] == "error"
        assert app.tray.device == "none"
        assert app.tray.notifications[-1].startswith(
            "GPU required but unavailable: GPU transcription failed")
        assert "cpu" not in gpu.devices()

        # The next dictation retries the GPU.
        gpu.fail_transcribe_on_cuda = False
        app.capture = _FakeCapture(_speech())
        app._recording = True
        app._on_dictation_stop()
        assert app.injector.injected == ["Heard on cuda "]
        assert app.tray.device == "GPU"

    def test_gpu_required_at_startup_keeps_the_app_running(self, gpu):
        from verbal_code.transcriber import WhisperTranscriber

        gpu.vram["used"] = self.LOW
        app = _make_app(_speech(), WhisperTranscriber(gpu_required=True))
        app.config = {"stt": {"engine": "whisper"}}
        app._tray_enabled = True
        app.tray.start = lambda: None

        class Hotkey:
            started = False

            def start(self):
                Hotkey.started = True

        app.hotkey = Hotkey()
        app._hotkey_modifiers, app._hotkey_key, app._hotkey_mode = (
            ["ctrl"], "alt", "hold")
        app.start()
        assert Hotkey.started
        assert app.tray.states[-1] == "error" and app.tray.device == "none"
        assert "GPU required but unavailable" in app.tray.notifications[-1]
        assert gpu.devices() == []


class _BadFileTranscriber(_FakeTranscriber):
    """A transcriber whose model file fails its check (MCC-230)."""

    device = "vulkan"

    def __init__(self, bad_loads=1):
        super().__init__(text="hello world")
        self.bad_loads = bad_loads

    def _check(self):
        from verbal_code.gguf_models import GgufVerificationError

        if self.bad_loads:
            self.bad_loads -= 1
            raise GgufVerificationError(
                "The parakeet-tdt-0.6b-v2 model file failed its check (size is "
                "10 bytes, expected 729,574,912) and was removed; it downloads "
                "again on the next load")

    def load_model(self):
        self._check()

    def transcribe_batch(self, audio):
        self._check()
        return super().transcribe_batch(audio)


class TestBadModelFile:
    def test_a_bad_file_at_startup_is_a_notification_not_a_crash(self):
        app = _make_app(_speech(), _BadFileTranscriber())
        app.config = {"stt": {"engine": "transcribe_cpp"}}
        app._tray_enabled = True
        app.tray.start = lambda: None

        class Hotkey:
            def start(self):
                pass

        app.hotkey = Hotkey()
        app._hotkey_modifiers, app._hotkey_key, app._hotkey_mode = (
            ["ctrl"], "alt", "hold")
        app.start()
        assert app.tray.states[-1] == "error"
        assert "failed its check" in app.tray.notifications[-1]
        # The next dictation downloads it again and works.
        app._on_dictation_stop()
        assert app.injector.injected == ["Hello world "]

    def test_a_bad_file_mid_dictation_is_reported(self):
        app = _make_app(_speech(), _BadFileTranscriber())
        app._on_dictation_stop()
        assert app.injector.injected == []
        assert app.tray.states[-1] == "error"
        assert "failed its check" in app.tray.notifications[-1]


class TestPreInjectDelay:
    """The settle delay counts from the hotkey release (MCC-243): it is
    there for the modifiers, which a slow transcription already outlasted."""

    @pytest.fixture
    def slept(self, monkeypatch):
        import verbal_code.app as app_module

        calls = []
        monkeypatch.setattr(app_module.time, "sleep", calls.append)
        return calls

    def test_no_wait_once_the_release_is_older_than_the_delay(self, slept):
        import time

        app = _make_app(_speech(), _FakeTranscriber())
        assert app._inject_text("hi", released_at=time.monotonic() - 0.2)
        assert slept == [] and app.injector.injected == ["hi"]

    def test_waits_out_the_rest_of_the_delay(self, slept):
        import time

        from verbal_code.app import _PRE_INJECT_DELAY_SECONDS

        app = _make_app(_speech(), _FakeTranscriber())
        app._inject_text("hi", released_at=time.monotonic() - 0.01)
        assert len(slept) == 1
        assert 0 < slept[0] <= _PRE_INJECT_DELAY_SECONDS - 0.01 + 1e-3

    def test_without_a_release_time_the_whole_delay(self, slept):
        from verbal_code.app import _PRE_INJECT_DELAY_SECONDS

        app = _make_app(_speech(), _FakeTranscriber())
        app._inject_text("hi")
        assert slept == [_PRE_INJECT_DELAY_SECONDS]
