import numpy as np
import pytest

from verbal_code.audio import (
    end_threshold_db,
    prepare_batch_audio,
    speech_bounds,
    split_at_quiet_points,
    trim_silence,
)

SAMPLE_RATE = 16000


def _tone(seconds: float, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _silence(seconds: float, amplitude: float = 0.001) -> np.ndarray:
    rng = np.random.default_rng(0)
    n = int(SAMPLE_RATE * seconds)
    return (amplitude * rng.standard_normal(n)).astype(np.float32)


class TestTrimSilence:
    def test_trims_leading_and_trailing_silence(self):
        audio = np.concatenate([_silence(1.0), _tone(0.5), _silence(1.0)])
        trimmed = trim_silence(audio, SAMPLE_RATE)
        # Speech plus at most the padding on each side survives.
        assert len(trimmed) < len(audio)
        assert len(trimmed) >= int(SAMPLE_RATE * 0.5)
        assert np.max(np.abs(trimmed)) == np.max(np.abs(audio))

    def test_keeps_padding_around_speech(self):
        audio = np.concatenate([_silence(1.0), _tone(0.5), _silence(3.0)])
        start, end = speech_bounds(audio, SAMPLE_RATE, padding_ms=150)
        # 150 ms before the speech; the 1 s hangover after it (MCC-248).
        assert abs(start - SAMPLE_RATE * 0.85) <= 480
        assert abs(end - SAMPLE_RATE * 2.5) <= 480

    def test_all_speech_left_untouched(self):
        audio = _tone(1.0)
        trimmed = trim_silence(audio, SAMPLE_RATE)
        assert len(trimmed) == len(audio)

    def test_pure_silence_returns_empty(self):
        audio = _silence(2.0)
        trimmed = trim_silence(audio, SAMPLE_RATE)
        assert len(trimmed) == 0

    def test_audio_shorter_than_one_frame_unchanged(self):
        audio = _tone(0.001)  # 16 samples, below the 30ms frame
        trimmed = trim_silence(audio, SAMPLE_RATE)
        assert np.array_equal(trimmed, audio)

    def test_empty_input_unchanged(self):
        audio = np.array([], dtype=np.float32)
        trimmed = trim_silence(audio, SAMPLE_RATE)
        assert len(trimmed) == 0

    def test_threshold_is_configurable(self):
        quiet_speech = _tone(0.5, amplitude=0.005)  # ~-46 dBFS
        audio = np.concatenate([_silence(1.0, amplitude=0.0001), quiet_speech])
        assert len(trim_silence(audio, SAMPLE_RATE, threshold_db=-40.0)) == 0
        assert len(trim_silence(audio, SAMPLE_RATE, threshold_db=-50.0)) > 0


class TestSplitAtQuietPoints:
    def test_short_audio_is_one_piece(self):
        audio = _tone(3.0)
        pieces = split_at_quiet_points(audio, SAMPLE_RATE, max_seconds=25)
        assert len(pieces) == 1
        assert np.array_equal(pieces[0], audio)

    def test_cut_lands_in_the_pause(self):
        # 22s of speech, a 0.5s pause, then 10s more: the cut must fall in
        # the pause, not at the fixed 25s stride (mid-word).
        audio = np.concatenate([_tone(22.0), _silence(0.5), _tone(10.0)])
        pieces = split_at_quiet_points(audio, SAMPLE_RATE, max_seconds=25)
        assert len(pieces) == 2
        cut_seconds = len(pieces[0]) / SAMPLE_RATE
        assert 22.0 <= cut_seconds <= 22.5

    def test_pieces_respect_max_and_cover_everything(self):
        audio = _tone(70.0)  # no pauses at all: still bounded
        pieces = split_at_quiet_points(audio, SAMPLE_RATE, max_seconds=25)
        assert all(len(p) <= 25 * SAMPLE_RATE for p in pieces)
        assert sum(len(p) for p in pieces) == len(audio)
        assert np.array_equal(np.concatenate(pieces), audio)


class _FakeStatus:
    def __bool__(self):
        return False


def _push(capture, samples):
    """Feed a chunk through the sounddevice callback path."""
    indata = samples.reshape(-1, 1)
    capture._callback(indata, len(samples), None, _FakeStatus())


def _make_capture():
    from verbal_code.audio import AudioCapture

    capture = AudioCapture()
    capture._running = True  # buffer logic only; no real stream
    return capture


class TestSingleBufferCapture:
    def test_chunks_stored_once_and_read_in_order(self):
        capture = _make_capture()
        first = np.ones(4, dtype=np.float32)
        second = np.full(4, 2, dtype=np.float32)
        _push(capture, first)
        _push(capture, second)

        assert np.array_equal(capture.get_chunk(timeout=0), first)
        assert np.array_equal(capture.get_chunk(timeout=0), second)
        assert len(capture._chunks) == 2  # still in place for the batch path

    def test_get_chunk_returns_none_when_drained(self):
        capture = _make_capture()
        _push(capture, np.ones(4, dtype=np.float32))
        capture.get_chunk(timeout=0)
        assert capture.get_chunk(timeout=0) is None

    def test_get_all_chunks_returns_only_unread(self):
        capture = _make_capture()
        for value in (1, 2, 3):
            _push(capture, np.full(4, value, dtype=np.float32))
        capture.get_chunk(timeout=0)  # consume the first

        remaining = capture.get_all_chunks()
        assert [chunk[0] for chunk in remaining] == [2, 3]
        assert capture.get_all_chunks() == []

    def test_reading_does_not_affect_full_session_audio(self):
        capture = _make_capture()
        for value in (1, 2):
            _push(capture, np.full(4, value, dtype=np.float32))
        capture.get_chunk(timeout=0)
        capture.get_all_chunks()

        with capture._chunk_ready:
            session = np.concatenate(capture._chunks)
        assert len(session) == 8  # both chunks intact for batch transcription

    def test_get_chunk_wakes_on_new_chunk(self):
        import threading

        capture = _make_capture()
        result = []

        def reader():
            result.append(capture.get_chunk(timeout=2.0))

        thread = threading.Thread(target=reader)
        thread.start()
        _push(capture, np.full(4, 7, dtype=np.float32))
        thread.join(timeout=3.0)
        assert not thread.is_alive()
        assert result and result[0] is not None and result[0][0] == 7


class TestPrepareBatchAudio:
    """What the app hands a batch engine, and its log line (MCC-246)."""

    def test_reports_what_each_end_lost(self):
        audio = np.concatenate([_silence(1.0), _tone(0.5), _silence(2.0)])
        batch = prepare_batch_audio(audio, SAMPLE_RATE)
        start, end = speech_bounds(audio, SAMPLE_RATE)
        assert np.array_equal(batch.audio, audio[start:end])
        assert batch.trimmed_start_s == pytest.approx(start / SAMPLE_RATE)
        assert batch.trimmed_end_s == pytest.approx((len(audio) - end) / SAMPLE_RATE)
        # 1 s of silence minus the 150 ms padding, and 2 s minus the 1 s
        # hangover (MCC-248), give or take a frame.
        assert 0.8 < batch.trimmed_start_s < 0.9
        assert 0.95 < batch.trimmed_end_s < 1.05

    def test_tail_level_is_the_last_300_ms_before_trimming(self):
        # Speech ends 0.2 s before the recording does: the window holds
        # 100 ms of the tone (RMS -9 dBFS) and 200 ms of near silence.
        audio = np.concatenate([_tone(1.0), np.zeros(int(0.2 * SAMPLE_RATE),
                                                     np.float32)])
        batch = prepare_batch_audio(audio, SAMPLE_RATE)
        expected = 20 * np.log10(0.5 / np.sqrt(2) * np.sqrt(1 / 3))
        assert batch.tail_dbfs == pytest.approx(expected, abs=0.1)

    def test_trim_disabled_keeps_everything(self):
        audio = np.concatenate([_silence(1.0), _tone(0.5), _silence(1.0)])
        batch = prepare_batch_audio(audio, SAMPLE_RATE, trim=False)
        assert batch.audio is audio
        assert (batch.trimmed_start_s, batch.trimmed_end_s) == (0.0, 0.0)

    def test_silence_is_empty_and_counts_as_trimmed_from_the_end(self):
        batch = prepare_batch_audio(_silence(2.0), SAMPLE_RATE)
        assert batch.silent
        assert batch.trimmed_end_s == pytest.approx(2.0)

    def test_log_line_has_levels_and_durations_only(self):
        audio = np.concatenate([_silence(1.0), _tone(0.5), _silence(1.0)])
        line = prepare_batch_audio(audio, SAMPLE_RATE).log_line()
        assert line.startswith("Batch audio: trimmed 0.")
        assert "s from the start, " in line
        assert "s from the end; last 300 ms at -" in line
        assert line.endswith(" dBFS")

    def test_digital_silence_logs_minus_infinity(self):
        batch = prepare_batch_audio(np.zeros(SAMPLE_RATE, np.float32), SAMPLE_RATE)
        assert batch.tail_dbfs == float("-inf")
        assert batch.log_line().endswith("last 300 ms at -inf dBFS")


def _word(seconds: float, dbfs: float) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (10 ** (dbfs / 20) * np.sqrt(2) * np.sin(2 * np.pi * 180 * t)).astype(
        np.float32)


def _room(seconds: float, dbfs: float = -66.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(SAMPLE_RATE * seconds)
    return (10 ** (dbfs / 20) * rng.standard_normal(n)).astype(np.float32)


def _kept(audio: np.ndarray, **kw) -> tuple[float, float]:
    start, end = speech_bounds(audio, SAMPLE_RATE, **kw)
    return start / SAMPLE_RATE, end / SAMPLE_RATE


class TestTrailingTrim:
    """MCC-248: quiet last words survive the trailing trim."""

    def test_threshold_below_the_end_minimum_never_drops_all_speech(self):
        """vad.trim_threshold_db below END_THRESHOLD_MIN_DB (-75): frames
        between the two still count, so the end search always finds one
        (review of MCC-248: IndexError at -80 dB)."""
        sr = 16000
        rng = np.random.default_rng(0)
        quiet = (rng.standard_normal(2 * sr) * 10 ** (-78 / 20)).astype(np.float32)
        start, end = speech_bounds(quiet, sr, threshold_db=-80.0)
        assert 0 <= start < end <= len(quiet)
        assert end_threshold_db(np.array([-78.0, -77.0]), -80.0) == -80.0

    def test_quiet_last_two_words_are_kept(self):
        # The issue's case: a 2 s phrase at -20 dBFS, then two words at
        # -42 and -44 dBFS that the old -40 dBFS trim deleted (4.0 -> 2.31 s).
        audio = np.concatenate([_room(0.3), _word(2.0, -20), _room(0.25),
                                _word(0.35, -42), _room(0.25), _word(0.35, -44),
                                _room(0.5)])
        _, end = _kept(audio)
        assert end >= 3.5 - 0.03  # both words, through the last one's end

    def test_fading_tail(self):
        # The voice fades 6 dB per 0.2 s, from -25 to -55 dBFS.
        fade = np.concatenate([_word(0.2, -25 - 6 * i) for i in range(6)])
        audio = np.concatenate([_room(0.5), _word(1.0, -20), fade, _room(3.0)])
        _, end = _kept(audio)
        # Everything above the room's floor (-66) + 10 dB, i.e. to -55
        # dBFS, plus the 500 ms padding.
        assert end >= 0.5 + 1.0 + 1.2 + 0.5 - 0.03

    def test_quiet_microphone(self):
        # The whole dictation is quiet: peaks just over the threshold, the
        # last word at -50 dBFS over a -70 dBFS room.
        audio = np.concatenate([_room(0.5, -70), _word(1.0, -38),
                                _room(0.2, -70), _word(0.4, -50),
                                _room(2.0, -70)])
        start, end = _kept(audio)
        assert start == pytest.approx(0.35, abs=0.03)
        assert end >= 2.1 + 0.5 - 0.03

    def test_padding_after_the_last_voiced_frame_is_500_ms(self):
        audio = np.concatenate([_room(0.5), _word(1.0, -20), _room(0.2),
                                _word(1.0, -50), _room(3.0)])
        _, end = _kept(audio)
        assert end == pytest.approx(2.7 + 0.5, abs=0.03)

    def test_short_recording_keeps_all_it_has(self):
        audio = np.concatenate([_word(1.0, -20), _room(0.2)])
        assert _kept(audio)[1] == pytest.approx(1.2)

    def test_long_trailing_silence_is_still_cut(self):
        # A held key: 10 s of room noise after the last word.
        audio = np.concatenate([_room(0.5), _word(1.5, -20), _room(10.0)])
        _, end = _kept(audio)
        assert end == pytest.approx(2.0 + 1.0, abs=0.03)  # the 1 s hangover

    def test_noisy_room_keeps_the_threshold(self):
        # A -45 dBFS room: floor + 10 dB would be -35, louder than the
        # -40 threshold, so the threshold stays in charge and the noise is
        # cut after the hangover.
        audio = np.concatenate([_room(0.5, -45), _word(1.0, -20),
                                _room(5.0, -45)])
        _, end = _kept(audio)
        assert end == pytest.approx(1.5 + 1.0, abs=0.03)

    def test_leading_trim_is_unchanged(self):
        audio = np.concatenate([_room(1.0), _word(0.2, -45), _room(0.3),
                                _word(1.0, -20), _room(1.0)])
        # The quiet word before the speech is below -40 dBFS: still trimmed
        # from the start, which keeps 150 ms before the first loud frame.
        start, _ = _kept(audio)
        assert start == pytest.approx(1.5 - 0.15, abs=0.03)

    def test_no_speech_is_still_empty(self):
        audio = np.concatenate([_room(1.0), _word(0.5, -45), _room(1.0)])
        assert _kept(audio) == (0.0, 0.0)
        assert prepare_batch_audio(audio, SAMPLE_RATE).silent

    def test_threshold_still_decides_the_start(self):
        audio = np.concatenate([_room(1.0), _word(0.5, -45), _word(1.0, -20),
                                _room(2.0)])
        assert _kept(audio, threshold_db=-50.0)[0] == pytest.approx(0.85, abs=0.03)
        assert _kept(audio, threshold_db=-40.0)[0] == pytest.approx(1.35, abs=0.03)
