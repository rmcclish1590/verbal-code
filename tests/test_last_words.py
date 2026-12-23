"""scripts/last_words.py (MCC-246): scoring, boundaries and the release
model, with synthetic audio and no models."""

import importlib.util
import os
import sys

import numpy as np
import pytest

_SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "last_words.py")
_spec = importlib.util.spec_from_file_location("last_words", _SCRIPT)
lw = importlib.util.module_from_spec(_spec)
sys.modules["last_words"] = lw  # its dataclasses look their module up
_spec.loader.exec_module(lw)

SR = lw.SAMPLE_RATE


def _tone(seconds, dbfs=-20.0, freq=180):
    t = np.arange(int(SR * seconds)) / SR
    return (10 ** (dbfs / 20) * np.sqrt(2) * np.sin(2 * np.pi * freq * t)).astype(
        np.float32)


def _noise(seconds, dbfs=-60.0, seed=0):
    rng = np.random.default_rng(seed)
    return (10 ** (dbfs / 20) * rng.standard_normal(int(SR * seconds))).astype(
        np.float32)


def _rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)))


class TestContentWords:
    def test_drops_commands_and_punctuation(self):
        assert lw.content_words("Is it missing, period.") == ["is", "it", "missing"]
        assert lw.content_words("are you coming question mark") == [
            "are", "you", "coming"]

    def test_reads_addresses_as_spoken(self):
        assert lw.content_words("support@example.org, period.") == \
            lw.content_words("support at example dot org period")
        assert lw.content_words("www.example.com/pricing") == [
            "www", "dot", "example", "dot", "com", "slash", "pricing"]
        # A sentence's own period isn't a "dot".
        assert lw.content_words("Run it. Then stop.") == ["run", "it", "then", "stop"]

    def test_spells_numbers(self):
        assert lw.content_words("after 30 seconds.") == ["after", "thirty", "seconds"]

    def test_strip_trailing_command(self):
        assert lw.strip_trailing_command("the file is missing period") == \
            "the file is missing"
        assert lw.strip_trailing_command("are you coming question mark") == \
            "are you coming"
        assert lw.strip_trailing_command("sounds good to me") == "sounds good to me"
        # A command mid-sentence stays.
        assert lw.strip_trailing_command("first comma second") == "first comma second"


class TestLastWordRecall:
    def test_everything_typed(self):
        assert lw.last_word_recall("the config file is missing",
                                   "The config file is missing.") == (True, True)

    def test_last_word_cut_off(self):
        assert lw.last_word_recall("the config file is missing",
                                   "The config file is") == (False, False)

    def test_last_word_kept_but_an_earlier_one_lost(self):
        assert lw.last_word_recall("the config file is missing",
                                   "The config file missing.") == (True, False)

    def test_wrong_last_word_is_a_miss(self):
        assert lw.last_word_recall("thanks for the update",
                                   "Thanks for the updates") == (False, False)

    def test_trailing_extra_words_do_not_hide_the_last_word(self):
        assert lw.last_word_recall("run git status",
                                   "Run git status. Thank you.") == (True, True)

    def test_commands_and_numbers_are_ignored(self):
        assert lw.last_word_recall(
            "times out after thirty seconds",
            "times out after 30 seconds, period.") == (True, True)

    def test_short_reference(self):
        assert lw.last_word_recall("hello", "hello") == (True, True)
        assert lw.last_word_recall("hello", "") == (False, False)


def _utterance():
    """0.5 s noise, a 1 s phrase, 0.1 s gap, a 0.3 s word (1.6-1.9 s),
    0.06 s gap, a 0.4 s last word (1.96-2.36 s), then 0.8 s of noise."""
    parts = [_noise(0.5), _tone(1.0), _noise(0.1, seed=1), _tone(0.3, -22),
             _noise(0.06, seed=2), _tone(0.4, -24), _noise(0.8, seed=3)]
    return np.concatenate(parts)


class TestBoundaries:
    def test_word_end_found_in_the_trailing_noise(self):
        env = lw.envelope_db(_utterance())
        end = lw.find_word_end(env, lw.noise_floor_db(env), 2.1, 3.16)
        assert end == pytest.approx(2.36, abs=0.02)

    def test_word_end_without_a_pause_is_the_quietest_frame(self):
        audio = np.concatenate([_tone(1.0), _tone(0.05, -40), _tone(0.5)])
        env = lw.envelope_db(audio)
        end = lw.find_word_end(env, -60.0, 0.8, 1.3)
        assert 1.0 <= end <= 1.05

    def test_word_start_is_the_gap_before_its_first_token(self):
        env = lw.envelope_db(_utterance())
        # Parakeet stamps the word a little after its onset.
        start = lw.find_word_start(env, 1.3, 1.65)
        assert 1.5 <= start <= 1.6

    def test_noise_floor_and_window_skip_digital_silence(self):
        audio = np.concatenate([np.zeros(SR // 2, np.float32), _tone(0.05, -30),
                                _utterance()])
        env = lw.envelope_db(audio)
        assert lw.noise_floor_db(env) == pytest.approx(-60, abs=3)
        start = lw.quietest_window(env)
        assert start >= 0.55  # past the zeros and the click

    def test_timed_words_join_subwords_and_skip_marks(self):
        words = lw.timed_words([" mis", "sing", ",", " per", "iod", "."],
                               [1.0, 1.1, 1.3, 1.4, 1.5, 1.6])
        assert words == [("missing", 1.0, 1.1), ("period", 1.4, 1.5)]

    def test_find_boundary_strips_the_trailing_command(self):
        audio = _utterance()
        tokens = [" the", " config", " file", " is", " mis", "sing", " per", "iod"]
        times = [0.55, 0.8, 1.2, 1.65, 2.0, 2.2, 2.6, 2.7]
        b = lw.find_boundary("03", "the config file is missing period", audio,
                             tokens, times)
        assert b.reference == "the config file is missing"
        assert b.end_s == pytest.approx(2.36, abs=0.02)
        assert 1.5 <= b.two_start_s <= 1.6

    def test_find_boundary_refuses_words_that_do_not_line_up(self):
        audio = _utterance()
        tokens = [" the", " config", " file", " is", " kissing", " period"]
        times = [0.55, 0.8, 1.2, 1.65, 2.0, 2.6]
        assert lw.find_boundary("03", "the config file is missing period", audio,
                                tokens, times) is None


def _boundary():
    return lw.Boundary("x", "the config file is missing", end_s=2.36,
                       two_start_s=1.55, noise_start_s=2.5, floor_db=-60.0)


class TestVariants:
    def test_a_is_released_at_the_end(self):
        audio, b = _utterance(), _boundary()
        r = lw.make_release("a", audio, b)
        assert len(r.heard) == int(2.36 * SR)
        assert _rms_db(r.after) < -55  # room noise only

    def test_b_is_released_100_ms_early_and_the_word_goes_on(self):
        audio, b = _utterance(), _boundary()
        r = lw.make_release("b", audio, b)
        assert len(r.heard) == int(2.36 * SR) - int(0.1 * SR)
        assert np.array_equal(r.after[: int(0.1 * SR)],
                              audio[len(r.heard): int(2.36 * SR)])

    def test_c_brings_the_last_two_words_down_to_minus_45(self):
        audio, b = _utterance(), _boundary()
        r = lw.make_release("c", audio, b)
        assert len(r.heard) == int(2.36 * SR) + int(0.5 * SR)
        last_word = r.heard[int(1.97 * SR): int(2.35 * SR)]
        assert _rms_db(last_word) == pytest.approx(-45, abs=1.5)
        # The phrase before them is untouched.
        assert np.array_equal(r.heard[: int(1.5 * SR)], audio[: int(1.5 * SR)])

    def test_full_is_the_recording(self):
        audio = _utterance()
        assert lw.make_release("full", audio, _boundary()).heard is audio


class TestCaptured:
    def test_block_in_progress_is_lost_without_a_tail(self):
        r = lw.Release(np.ones(5000, np.float32), np.zeros(SR, np.float32))
        out = lw.captured(r, 0)
        assert len(out) == 4096  # four whole 1024-sample blocks

    def test_tail_adds_what_follows_the_release(self):
        r = lw.Release(np.ones(5000, np.float32), np.full(SR, 0.5, np.float32))
        out = lw.captured(r, 300)
        assert len(out) == (5000 + 4800) // 1024 * 1024
        assert out[5000] == 0.5

    def test_engine_audio_trims_like_the_app_and_pads(self):
        r = lw.Release(np.concatenate([_noise(1.0), _tone(1.0), _noise(1.0)]),
                       _noise(1.0, seed=4))
        config = {"audio": {}, "vad": {"trim_silence": True}}
        out = lw.engine_audio(r, config)
        # From 150 ms before the tone to the 1 s hangover after it.
        assert 2.0 < len(out) / SR < 2.3
        padded = lw.engine_audio(r, config, pad_s=0.5)
        assert len(padded) == len(out) + SR // 2
        assert not padded[len(out):].any()

    def test_engine_audio_follows_the_trim_setting(self):
        r = lw.Release(np.concatenate([_noise(1.0), _tone(1.0)]), _noise(1.0))
        out = lw.engine_audio(r, {"audio": {"release_tail_ms": 0},
                                  "vad": {"trim_silence": False}})
        assert len(out) == len(r.heard) // 1024 * 1024

    def test_engine_audio_records_the_apps_release_tail(self):
        """MCC-247: 300 ms unless the config says otherwise."""
        r = lw.Release(_tone(1.0), _noise(1.0))
        untrimmed = {"vad": {"trim_silence": False}}
        out = lw.engine_audio(r, untrimmed)
        assert len(out) == (SR + int(0.3 * SR)) // 1024 * 1024
        out = lw.engine_audio(r, {**untrimmed, "audio": {"release_tail_ms": 500}})
        assert len(out) == (SR + SR // 2) // 1024 * 1024


class TestReport:
    def test_markdown_rows(self):
        r = lw.EngineRecall("transcribe_cpp", "m", "cpu",
                            rows=[lw.Recall("b", 0.0, clips=4, last=3, last3=2)])
        text = lw.format_markdown([r, lw.EngineRecall("transcribe_cpp", "m", "vulkan",
                                                      error="boom")])
        assert ("| transcribe_cpp (cpu) | (b) released 100 ms early | 0 s "
                "| 3/4 (75%) | 2/4 (50%) |") in text
        assert "| transcribe_cpp (vulkan) | error: boom |" in text

    def test_engine_spec(self):
        assert lw._engine_spec("transcribe_cpp") == lw.DEFAULT_ENGINES[0]
        assert lw._engine_spec("transcribe_cpp:m:cpu") == (
            "transcribe_cpp", "m", "cpu")
