#!/usr/bin/env python3
"""Last-word recall (MCC-246): does the end of a dictation reach the text?

The benchmark and Gate 1 hand an engine a whole WAV clip, which always
includes its natural ending, so a clipped end of a dictation is never
tested. This script derives a "last words" set from the personal dictation
set (MCC-226) and scores how often each engine still types the final word,
and the final three words, of each utterance.

Every utterance ends in a word that matters. Most prompts end in a spoken
command ("... is missing period"); the command is cut off and the content
word before it ("missing") is the last word, so the set measures words,
not punctuation that Whisper and transcribe_cpp add on their own.

Variants, each built from the original recording:

* ``full``: the original recording, unchanged (the control).
* ``a``: released exactly at the end of the last word.
* ``b``: released 100 ms before the end of the last word, which is still
  being spoken.
* ``c``: the last two words attenuated to about -45 dBFS, then 500 ms of the
  recording's own room noise before the release.

Each variant is what the microphone delivered by the release, plus what it
would pick up afterwards: the rest of the word for ``b``, then room noise.
``captured`` turns that into what the app records: whole capture blocks
only (``AudioCapture`` never delivers the block in progress at the stop),
plus ``audio.release_tail_ms`` of what follows when the app keeps recording
after the release. The recording then goes through the app's own
``prepare_batch_audio`` with the ``vad`` config, and the engine's
``transcribe_batch``.

    python scripts/last_words.py build          # find the word boundaries
    python scripts/last_words.py score --markdown --json out.json
    python scripts/last_words.py score --engines parakeet --pad 0,0.25,0.5

``build`` runs Parakeet (CPU) with timestamps over the set to find where
the last two words start and end, and writes ``manifest.json`` and the
variants as WAVs (to listen to) into ``<set dir>/last-words/``: outside the
repository, like the recordings. ``score`` prints recall only; transcripts
stay in memory and never reach the output or the JSON.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import re
import sys
import traceback
from dataclasses import asdict, dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_cpu import (  # noqa: E402
    DEFAULT_SET_DIR,
    SAMPLE_RATE,
    _spelled,
    apply_overrides,
    benchmark_config,
    load_prompts,
    load_wav,
    write_wav,
)

VARIANTS = ("full", "a", "b", "c")
CHUNK_SAMPLES = 1024  # AudioCapture's default blocksize
EARLY_RELEASE_S = 0.100  # variant b
QUIET_DBFS = -45.0  # variant c
QUIET_GAP_S = 0.500  # variant c: room noise before the release
AFTER_S = 2.0  # room noise the microphone keeps hearing after the release
FRAME_S = 0.010  # envelope frame for the boundary search
SPEECH_ABOVE_FLOOR_DB = 12.0  # a frame this far above the noise floor is speech
END_GAP_S = 0.050  # this long below that ends a word
NOISE_WINDOW_S = 0.300  # the quietest stretch, tiled as room noise
SKIPPED_CATEGORIES = ("address",)  # their last "words" are dots and slashes

DEFAULT_ENGINES = (
    ("transcribe_cpp", "parakeet-tdt-0.6b-v2", "vulkan"),
    ("parakeet", "nemo-parakeet-tdt-0.6b-v2", "cpu"),
    ("whisper", "large-v3-turbo", "cuda"),
)

# Spoken commands (verbal_code.injector), dropped from both sides before
# scoring: engines write them as marks, as words, or both.
_COMMANDS = re.compile(
    r"\b(?:new paragraph|new ?line|full stop|period|comma|question mark|"
    r"exclamation (?:mark|point)|semicolon|colon|ellipsis|"
    r"(?:begin|finish) address)\b",
    re.IGNORECASE,
)
_TRAILING_COMMAND = re.compile(
    r"\s+(?:full stop|period|question mark|exclamation (?:mark|point)|"
    r"finish address)\s*$",
    re.IGNORECASE,
)


# --- Scoring --------------------------------------------------------------


def content_words(text: str) -> list[str]:
    """Lowercase words without spoken commands or punctuation, numbers
    spelled out, so "30 seconds." and "thirty seconds period" agree."""
    text = _COMMANDS.sub(" ", text)
    return _spelled(re.sub(r"[^\w\s']", " ", text.lower()).split())


def matched_reference_words(ref: list[str], hyp: list[str]) -> set[int]:
    """Indices of ``ref`` words that a minimum-edit alignment matches to an
    identical ``hyp`` word."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    matched: set[int] = set()
    i, j = n, m
    while i > 0 and j > 0:
        if ref[i - 1] == hyp[j - 1] and d[i, j] == d[i - 1, j - 1]:
            matched.add(i - 1)
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j - 1] + 1:
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return matched


def last_word_recall(reference: str, hypothesis: str,
                     n: int = 3) -> tuple[bool, bool]:
    """(the final reference word is in the output, all of the final ``n``
    are), each matched in place by an alignment of the content words."""
    ref, hyp = content_words(reference), content_words(hypothesis)
    if not ref:
        return True, True
    matched = matched_reference_words(ref, hyp)
    last = len(ref) - 1
    return last in matched, all(i in matched
                                for i in range(max(0, len(ref) - n), len(ref)))


# --- Boundaries -----------------------------------------------------------


@dataclass
class Boundary:
    """Where the last two content words of one recording are."""

    id: str
    reference: str  # what was read, without the trailing command
    end_s: float  # the end of the last word
    two_start_s: float  # the start of the second-to-last word
    noise_start_s: float  # the quietest NOISE_WINDOW_S of the recording
    floor_db: float


def strip_trailing_command(say: str) -> str:
    return _TRAILING_COMMAND.sub("", say).strip()


def envelope_db(audio: np.ndarray, frame_s: float = FRAME_S) -> np.ndarray:
    frame = max(1, int(SAMPLE_RATE * frame_s))
    n = len(audio) // frame
    frames = audio[: n * frame].astype(np.float64).reshape(n, frame)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-10))


def _frame(t: float) -> int:
    return int(round(t / FRAME_S))


def find_word_end(env: np.ndarray, floor_db: float, after_s: float,
                  before_s: float) -> float:
    """The first point after ``after_s`` where the level stays below speech
    for ``END_GAP_S``; failing that (the next word follows without a pause),
    the quietest frame before ``before_s``."""
    lo, hi = _frame(after_s), min(len(env), _frame(before_s))
    quiet = env < floor_db + SPEECH_ABOVE_FLOOR_DB
    run = _frame(END_GAP_S)
    for f in range(lo, max(lo, hi - run + 1)):
        if quiet[f:f + run].all():
            return f * FRAME_S
    if hi <= lo:
        return lo * FRAME_S
    return (lo + int(np.argmin(env[lo:hi]))) * FRAME_S


def find_word_start(env: np.ndarray, not_before_s: float,
                    token_s: float) -> float:
    """The quietest frame in the 250 ms before a word's first token."""
    lo = max(_frame(not_before_s), _frame(token_s - 0.25), 0)
    hi = min(len(env), _frame(token_s + 0.04))
    if hi <= lo:
        return token_s
    return (lo + int(np.argmin(env[lo:hi]))) * FRAME_S


DIGITAL_SILENCE_DB = -100.0  # the zeros a stream can start with, not room noise


def noise_floor_db(env: np.ndarray) -> float:
    live = env[env > DIGITAL_SILENCE_DB]
    return float(np.percentile(live if live.size else env, 10))


def quietest_window(env: np.ndarray, window_s: float = NOISE_WINDOW_S) -> float:
    """Start of the quietest ``window_s`` stretch of real room noise: one
    that holds no digital silence and, ideally, nothing above speech."""
    w = _frame(window_s)
    if len(env) <= w:
        return 0.0
    level = np.where(env > DIGITAL_SILENCE_DB, env, 0.0)  # zeros rank last
    sums = np.convolve(level, np.ones(w), mode="valid")
    return float(np.argmin(sums)) * FRAME_S


def timed_words(tokens: list[str],
                times: list[float]) -> list[tuple[str, float, float]]:
    """(word, first token time, last token time) from subword tokens, where
    a token starting with a space starts a word; punctuation is dropped."""
    words: list[list] = []
    for tok, t in zip(tokens, times, strict=True):
        if tok.startswith(" ") or not words:
            words.append([tok.strip(), t, t])
        elif re.search(r"\w", tok):  # a mark says nothing about the word's end
            words[-1][0] += tok
            words[-1][2] = t
    out = []
    for text, start, last in words:
        clean = re.sub(r"[^\w']", "", text.lower())
        if clean:
            out.append((clean, start, last))
    return out


def find_boundary(id_: str, say: str, audio: np.ndarray, tokens: list[str],
                  times: list[float]) -> Boundary | None:
    """The boundary for one recording, or None when Parakeet's words don't
    line up with what was read closely enough to trust the timestamps."""
    reference = strip_trailing_command(say)
    ref = content_words(reference)
    spoken = say.lower().split()
    words = timed_words(tokens, times)
    heard = [w for w, _, _ in words]
    # Index of the last content word in Parakeet's words: the trailing
    # command (if any) must follow it as words, not as a mark.
    trailing = spoken[len(reference.split()):]
    if len(ref) < 3 or len(heard) < len(trailing) + 2:
        return None
    if trailing and heard[-len(trailing):] != trailing:
        return None
    last = len(heard) - len(trailing) - 1
    if _spelled([heard[last]]) != ref[-1:] or \
            _spelled([heard[last - 1]]) != ref[-2:-1]:
        return None
    env = envelope_db(audio)
    floor = noise_floor_db(env)
    clip_end = len(audio) / SAMPLE_RATE
    next_start = words[last + 1][1] + 0.04 if trailing else clip_end
    end = find_word_end(env, floor, words[last][2], next_start)
    prev_last = words[last - 2][2] if last >= 2 else 0.0
    two_start = find_word_start(env, prev_last, words[last - 1][1])
    if not 0.2 < end - two_start < 3.0:
        return None
    return Boundary(id_, reference, round(end, 3), round(two_start, 3),
                    quietest_window(env), round(floor, 1))


# --- Variants -------------------------------------------------------------


@dataclass
class Release:
    """What the microphone delivered by the release, and what it would
    still pick up after it."""

    heard: np.ndarray
    after: np.ndarray


def room_noise(audio: np.ndarray, b: Boundary, seconds: float) -> np.ndarray:
    start = int(b.noise_start_s * SAMPLE_RATE)
    tile = audio[start:start + int(NOISE_WINDOW_S * SAMPLE_RATE)]
    if len(tile) == 0:
        return np.zeros(int(seconds * SAMPLE_RATE), np.float32)
    n = int(seconds * SAMPLE_RATE)
    return np.resize(tile, n).astype(np.float32)


def _speech_level_db(segment: np.ndarray, floor_db: float) -> float:
    env = envelope_db(segment)
    speech = env[env > floor_db + SPEECH_ABOVE_FLOOR_DB]
    frames = speech if speech.size else env
    return float(10 * np.log10(np.mean(10 ** (frames / 10))))


def attenuate_tail(audio: np.ndarray, b: Boundary,
                   level_dbfs: float = QUIET_DBFS) -> np.ndarray:
    """``audio`` up to the last word's end, its last two words brought down
    to ``level_dbfs`` (speech frames' RMS) with the room noise kept at its
    own level underneath."""
    start, end = int(b.two_start_s * SAMPLE_RATE), int(b.end_s * SAMPLE_RATE)
    out = audio[:end].astype(np.float32).copy()
    region = out[start:end]
    gain = 10 ** ((level_dbfs - _speech_level_db(region, b.floor_db)) / 20)
    ramp = np.zeros(len(region), np.float32)
    fade = min(len(region) // 2, int(0.010 * SAMPLE_RATE))
    if fade:
        ramp[:fade] = np.linspace(1.0, 0.0, fade)
    scale = gain + (1 - gain) * ramp  # 1 at the start, ``gain`` after 10 ms
    noise = room_noise(audio, b, len(region) / SAMPLE_RATE)[:len(region)]
    out[start:end] = region * scale + noise * (1 - scale)
    return out


def make_release(variant: str, audio: np.ndarray, b: Boundary) -> Release:
    end = int(b.end_s * SAMPLE_RATE)
    noise = room_noise(audio, b, AFTER_S)
    if variant == "full":
        return Release(audio, noise)
    if variant == "a":
        return Release(audio[:end], noise)
    if variant == "b":
        cut = end - int(EARLY_RELEASE_S * SAMPLE_RATE)
        return Release(audio[:cut], np.concatenate([audio[cut:end], noise]))
    if variant == "c":
        gap = room_noise(audio, b, QUIET_GAP_S)
        return Release(np.concatenate([attenuate_tail(audio, b), gap]), noise)
    raise ValueError(f"unknown variant {variant!r}")


def captured(release: Release, tail_ms: float, block: int = CHUNK_SAMPLES,
             sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """What ``AudioCapture`` returns: everything heard by the release plus
    ``tail_ms`` of what follows it, in whole capture blocks only."""
    tail = release.after[: int(sample_rate * tail_ms / 1000)]
    audio = np.concatenate([release.heard, tail]).astype(np.float32)
    return audio[: len(audio) // block * block]


def engine_audio(release: Release, config: dict, pad_s: float = 0.0,
                 sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """The audio the app hands the engine for this release, plus ``pad_s``
    of digital silence (the padding measurement, MCC-249)."""
    from verbal_code.audio import prepare_batch_audio

    audio_cfg = config.get("audio") or {}
    vad = config.get("vad") or {}
    batch = prepare_batch_audio(
        captured(release, audio_cfg.get("release_tail_ms", 0) or 0,
                 sample_rate=sample_rate),
        sample_rate,
        trim=vad.get("trim_silence", True),
        threshold_db=vad.get("trim_threshold_db", -40.0),
    )
    if batch.silent:
        return batch.audio
    if pad_s:
        pad = np.zeros(int(pad_s * sample_rate), np.float32)
        return np.concatenate([batch.audio, pad])
    return batch.audio


# --- Build ----------------------------------------------------------------


def build(set_dir: str, out_dir: str) -> list[Boundary]:
    from verbal_code.transcriber import create_transcriber

    transcriber = create_transcriber(
        benchmark_config("parakeet", "nemo-parakeet-tdt-0.6b-v2", "cpu", None))
    transcriber.load_model()
    model = transcriber._model.with_timestamps()
    boundaries, skipped = [], []
    os.makedirs(os.path.join(out_dir, "variants"), exist_ok=True)
    for prompt in load_prompts():
        wav = os.path.join(set_dir, f"{prompt.id}.wav")
        if prompt.category in SKIPPED_CATEGORIES or not os.path.exists(wav):
            continue
        audio = load_wav(wav)
        result = model.recognize(audio, sample_rate=SAMPLE_RATE)
        b = find_boundary(prompt.id, prompt.say, audio, list(result.tokens),
                          list(result.timestamps))
        if b is None:
            skipped.append(prompt.id)
            continue
        boundaries.append(b)
        for variant in VARIANTS[1:]:
            r = make_release(variant, audio, b)
            write_wav(os.path.join(out_dir, "variants",
                                   f"{prompt.id}-{variant}.wav"), r.heard)
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"boundaries": [asdict(b) for b in boundaries],
                   "skipped": skipped}, f, indent=1)
    print(f"{len(boundaries)} recordings in the last-words set, "
          f"{len(skipped)} skipped (words didn't line up): {', '.join(skipped)}")
    print(f"Manifest and variants: {out_dir}")
    return boundaries


def load_manifest(out_dir: str) -> list[Boundary]:
    with open(os.path.join(out_dir, "manifest.json"), encoding="utf-8") as f:
        return [Boundary(**b) for b in json.load(f)["boundaries"]]


# --- Score ----------------------------------------------------------------


@dataclass
class Recall:
    variant: str
    pad_s: float
    clips: int = 0
    last: int = 0
    last3: int = 0
    missed: list[str] = field(default_factory=list)  # ids, never text


@dataclass
class EngineRecall:
    engine: str
    model: str
    device: str
    rows: list[Recall] = field(default_factory=list)
    error: str | None = None


def score_engine(engine: str, model: str, device: str, set_dir: str,
                 boundaries: list[Boundary], variants: list[str],
                 pads: list[float], overrides: list[str]) -> EngineRecall:
    from verbal_code.transcriber import create_transcriber

    out = EngineRecall(engine, model, device)
    try:
        config = benchmark_config(engine, model, device, None, overrides)
        transcriber = create_transcriber(config)
        transcriber.load_model()
        ran_on = getattr(transcriber, "device", "cpu")
        if device in ("cuda", "vulkan") and ran_on != device:
            raise RuntimeError("fell back to the CPU")
        audio = {b.id: load_wav(os.path.join(set_dir, f"{b.id}.wav"))
                 for b in boundaries}
        transcriber.transcribe_batch(audio[boundaries[0].id])  # warm-up
        for variant in variants:
            for pad in pads:
                row = Recall(variant, pad)
                for b in boundaries:
                    samples = engine_audio(make_release(variant, audio[b.id], b),
                                           config, pad)
                    text = transcriber.transcribe_batch(samples) if len(samples) else ""
                    last, last3 = last_word_recall(b.reference, text)
                    row.clips += 1
                    row.last += last
                    row.last3 += last3
                    if not last:
                        row.missed.append(b.id)
                out.rows.append(row)
        transcriber.unload_model()
    except Exception as exc:  # noqa: BLE001 — report and move on
        out.error = f"{type(exc).__name__}: {exc}".splitlines()[0][:120]
        logging.debug("%s", traceback.format_exc())
    return out


def _child(queue, *args) -> None:
    logging.getLogger("verbal_code").setLevel(logging.WARNING)
    from verbal_code.app import apply_ct2_environment
    from verbal_code.memstats import pin_mmap_threshold

    pin_mmap_threshold()
    engine, model, device, *_rest, overrides = args
    apply_ct2_environment(benchmark_config(engine, model, device, None, overrides))
    queue.put(score_engine(*args))


def score_isolated(*args) -> EngineRecall:
    """One engine in a fresh process, as the benchmark runs them."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_child, args=(queue, *args))
    proc.start()
    try:
        result = queue.get()
    except Exception as exc:  # noqa: BLE001
        result = EngineRecall(*args[:3], error=f"no result: {exc}")
    proc.join()
    return result


VARIANT_NAMES = {
    "full": "full recording",
    "a": "(a) released at the end of the last word",
    "b": "(b) released 100 ms early",
    "c": "(c) last two words at -45 dBFS",
}


def format_markdown(results: list[EngineRecall]) -> str:
    lines = ["| Engine | Variant | Pad | Last word | Last 3 words |",
             "|---|---|---|---|---|"]
    for r in results:
        name = f"{r.engine} ({r.device})"
        if r.error:
            lines.append(f"| {name} | error: {r.error} | | | |")
            continue
        for row in r.rows:
            lines.append(
                f"| {name} | {VARIANT_NAMES[row.variant]} | {row.pad_s:g} s | "
                f"{row.last}/{row.clips} ({row.last / row.clips:.0%}) | "
                f"{row.last3}/{row.clips} ({row.last3 / row.clips:.0%}) |")
    return "\n".join(lines)


def _engine_spec(value: str) -> tuple[str, str, str]:
    """``parakeet`` or ``whisper:large-v3-turbo:cuda``."""
    parts = value.split(":")
    default = next((e for e in DEFAULT_ENGINES if e[0] == parts[0]), None)
    if default is None and len(parts) < 3:
        raise argparse.ArgumentTypeError(f"give {parts[0]}:MODEL:DEVICE")
    engine = parts[0]
    model = parts[1] if len(parts) > 1 and parts[1] else default[1]
    device = parts[2] if len(parts) > 2 and parts[2] else default[2]
    return engine, model, device


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("build", "score"))
    parser.add_argument("--set-dir", default=DEFAULT_SET_DIR)
    parser.add_argument("--out", help="default: <set dir>/last-words")
    parser.add_argument("--engines", help="comma-separated ENGINE[:MODEL:DEVICE] "
                        "(default: transcribe_cpp, parakeet, whisper)")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--pad", default="0",
                        help="comma-separated seconds of silence to append")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="config override, e.g. audio.release_tail_ms=0")
    parser.add_argument("--json", metavar="PATH")
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args(argv)
    out_dir = args.out or os.path.join(args.set_dir, "last-words")

    if args.command == "build":
        build(args.set_dir, out_dir)
        return 0

    apply_overrides({}, args.set)  # reject a malformed --set before any work
    boundaries = load_manifest(out_dir)
    engines = ([_engine_spec(e) for e in args.engines.split(",")] if args.engines
               else list(DEFAULT_ENGINES))
    variants = args.variants.split(",")
    pads = [float(p) for p in args.pad.split(",")]
    results = []
    for engine, model, device in engines:
        print(f"Scoring {engine} {model} ({device}) on {len(boundaries)} "
              "recordings...", flush=True)
        results.append(score_isolated(engine, model, device, args.set_dir,
                                      boundaries, variants, pads, args.set))
    print(format_markdown(results))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"overrides": args.set,
                       "results": [asdict(r) for r in results]}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
