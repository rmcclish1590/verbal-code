# Last words cut off: test set and measurements (MCC-246)

Sometimes the last one to three words of a dictation never reach the typed
text. This page describes the test set that reproduces it, the score, and the
measurements. Each fix records its numbers here, against the baseline.

## The test set

`scripts/last_words.py` derives the set from the personal dictation set
(MCC-226, `~/.local/share/verbal-code-dictation-set/`). The address prompts
are left out, because their last "words" are dots and slashes. Most prompts
end in a spoken command ("… is missing period"). The command is cut off, and
the content word before it ("missing") becomes the last word. That way the set
measures words. Punctuation doesn't count, because Whisper and transcribe_cpp
add it on their own.

`build` runs Parakeet (CPU) with token timestamps over each recording. It
finds where the last two words start (the quietest frame before the
second-to-last word's first token) and where the last word ends (the first
50 ms that stay within 12 dB of the noise floor after its last token). A
recording whose words don't line up with what was read is skipped. That left
**41 of the 42** non-address recordings (04 skipped). The boundaries, and the
variants as WAVs to listen to, go to `<set dir>/last-words/`, outside the
repository.

| Variant | What the microphone delivered by the release | What it picks up after |
|---|---|---|
| full | the original recording (the control) | room noise |
| (a) | everything up to the end of the last word | room noise |
| (b) | everything up to 100 ms before that end | the rest of the word, then room noise |
| (c) | the same as (a), with the last two words brought down to -45 dBFS (RMS of their speech frames; room noise kept at its own level underneath), then 500 ms of room noise | room noise |

Room noise is the quietest 300 ms of the same recording, tiled. A digital
silence at the start of a recording isn't used.

`score` then models the app. `captured` keeps only whole 1024-sample capture
blocks: `AudioCapture.stop` never delivers the block in progress. It also
adds `audio.release_tail_ms` of what follows the release, once the app has
that setting. The result goes through the app's own `prepare_batch_audio`
with the `vad` config, then the engine's `transcribe_batch`.

**Last-word recall** aligns the output's words with the reference (fewest
edits; case, punctuation and spoken commands ignored, numbers spelled out).
A recording counts when the final reference word is matched in place.
"Last 3" counts when all of the final three are. Transcripts stay in memory.
Only counts and recording ids reach the output and the JSON.

```bash
VENV=~/.local/share/verbal-code/venv/bin
$VENV/python scripts/last_words.py build
$VENV/python scripts/last_words.py score --json out.json
$VENV/python scripts/last_words.py score --variants a --pad 0,0.5
$VENV/python scripts/last_words.py score --set vad.trim_silence=false
```

MCC-260 left `transcribe_cpp` as the only engine; the other rows are the record
of what was measured before. `build` now takes the word boundaries from it too.
On the reference set its last-word ends match the old ones on 36 of 39
recordings (at most 0.08 s apart); two recordings no longer qualify, so compare
a new `score` with a baseline of the same `build` only.

Engines: `transcribe_cpp` (Parakeet TDT 0.6B v2 Q8_0, Vulkan), `parakeet`
(`nemo-parakeet-tdt-0.6b-v2`, CPU INT8) and `whisper` (`large-v3-turbo`,
ROCm float16).

## Baseline (main at 1a89fd1, before any fix)

Ryzen 5 5600G, RX 9060 XT, Mint 27, 2026-12-21. Default config: no tail after
the release, trim at -40 dBFS with 150 ms padding. Raw data is in
`/var/tmp/vc-bench/last-words-baseline.json`.

| Engine | Variant | Last word | Last 3 words |
|---|---|---|---|
| transcribe_cpp | full recording | 41/41 (100%) | 40/41 (98%) |
| transcribe_cpp | (a) released at the end of the last word | 35/41 (85%) | 34/41 (83%) |
| transcribe_cpp | (b) released 100 ms early | 27/41 (66%) | 25/41 (61%) |
| transcribe_cpp | (c) last two words at -45 dBFS | 6/41 (15%) | 5/41 (12%) |
| parakeet | full recording | 40/41 (98%) | 39/41 (95%) |
| parakeet | (a) | 34/41 (83%) | 32/41 (78%) |
| parakeet | (b) | 28/41 (68%) | 26/41 (63%) |
| parakeet | (c) | 5/41 (12%) | 4/41 (10%) |
| whisper | full recording | 41/41 (100%) | 40/41 (98%) |
| whisper | (a) | 36/41 (88%) | 34/41 (83%) |
| whisper | (b) | 25/41 (61%) | 23/41 (56%) |
| whisper | (c) | 4/41 (10%) | 3/41 (7%) |

The same run with `vad.trim_silence: false` separates the causes
(`last-words-baseline-notrim.json`):

| Engine | (a) last word | (b) last word | (c) last word |
|---|---|---|---|
| transcribe_cpp | 34/41 (83%) | 27/41 (66%) | 33/41 (80%) |
| parakeet | 33/41 (80%) | 28/41 (68%) | 32/41 (78%) |
| whisper | 36/41 (88%) | 24/41 (59%) | 34/41 (83%) |

What the baseline shows:

- **The silence trim deletes quiet endings (MCC-248).** At -45 dBFS, the
  last word is lost in 85–90% of the recordings. With the trim off, (c) scores
  about the same as (a). Real recordings make this likely: in this set,
  ordinary speech sits around -30 to -40 dBFS, just above the -40 dBFS
  threshold.
- **Releasing during the last word loses it (MCC-247).** Releasing 100 ms
  early costs every engine 12 to 27 points against (a), with or without the
  trim. The capture block in progress (up to 64 ms) is lost on top of that.
- **Even a release exactly at the end loses 12–17%** against the full
  recording, with or without the trim. The engines get audio that stops
  right at the word, short of the last capture block. MCC-247's tail acts
  on this. MCC-249 found that padding does not (see its section).

## MCC-247: recording continues after the release

The app keeps the microphone open for `audio.release_tail_ms` (300 ms) after
the release. On this machine (Mint 27, PipeWire through ALSA), each 1024-sample
block reaches the app 105 ms after its first sample was captured. That is the
same with `latency="low"` and `"high"`, so the stream's latency setting is left
alone. The tail covers that 105 ms and leaves about 200 ms for a release made
while the last word is still being spoken. In this set, the tail is what the
microphone heard after the release: the rest of the word for (b), then room
noise. `last-words-mcc247.json` holds the raw data.

| Engine | Variant | Baseline last word | With the tail | Last 3: baseline → tail |
|---|---|---|---|---|
| transcribe_cpp | (a) | 35/41 (85%) | 36/41 (88%) | 83% → 85% |
| transcribe_cpp | **(b)** | 27/41 (66%) | **36/41 (88%)** | 61% → 85% |
| transcribe_cpp | (c) | 6/41 (15%) | 6/41 (15%) | 12% → 12% |
| parakeet | (a) | 34/41 (83%) | 34/41 (83%) | 78% → 80% |
| parakeet | **(b)** | 28/41 (68%) | **34/41 (83%)** | 63% → 80% |
| parakeet | (c) | 5/41 (12%) | 5/41 (12%) | 10% → 10% |
| whisper | (a) | 36/41 (88%) | 35/41 (85%) | 83% → 80% |
| whisper | **(b)** | 25/41 (61%) | **35/41 (85%)** | 56% → 80% |
| whisper | (c) | 4/41 (10%) | 4/41 (10%) | 7% → 7% |

The full recordings score as before. A release 100 ms early now does as well
as a release at the end of the word. The tail doesn't help (c): the trim still
deletes quiet endings (MCC-248). The 12–17% that (a) loses against the full
recording also remains. The tail adds room noise after the word, but the trim
cuts the audio back to 150 ms past the last frame above -40 dBFS.

## MCC-248: the end of a recording is judged against the room

The trim cut the end 150 ms after the last 30 ms frame above
`vad.trim_threshold_db` (-40 dBFS). In this set, ordinary speech sits at -30
to -40 dBFS, so softly spoken last words fell below the threshold. The start
and the "no speech" check still use the threshold. The end now goes to
whichever is later:

- 500 ms after the last frame 10 dB above the recording's noise floor (the
  10th percentile of its frame levels, digital silence left out). This
  threshold is never stricter than `trim_threshold_db`. It is never below
  -75 dBFS either, unless `trim_threshold_db` itself is lower.
- 1 s after the last frame above `trim_threshold_db`.

**Why 10 dB.** Room noise in the set's recordings, measured before the
speech, peaks 9.6 dB above that floor. 99% of noise frames stay within 2.8–9.5
dB of it, depending on the recording. With a 6 or 8 dB margin, 5–20% of noise
frames count as speech, so a key held over a long silence would no longer be
cut short. With 10 dB alone, (c) reached only 66–68%. In recordings with a
-48 to -50 dBFS floor, floor + 10 dB hits the -40 cap, and words at -45 dBFS
are then indistinguishable from the room by level. The 1 s hangover keeps
them. It is the issue's other option, and adds 2.6 s of audio over the 50
recordings (50 ms each).

| Rule (Parakeet CPU) | (c) last word | (a) last word | Audio kept, whole set |
|---|---|---|---|
| floor + 10 dB, 500 ms | 27/41 | 34/41 | 327.8 s |
| floor + 8 dB, 500 ms | 31/41 | 34/41 | 328.4 s |
| floor + 6 dB, 500 ms | 32/41 | 34/41 | 328.7 s |
| **floor + 10 dB, 500 ms, 1 s hangover (shipped)** | **32/41** | **34/41** | **330.4 s** |

Last-word recall with MCC-247's tail and this trim
(`last-words-mcc248.json`):

| Engine | (a) | (b) | (c) before → after | (c) last 3 |
|---|---|---|---|---|
| transcribe_cpp | 36/41 (88%) | 36/41 (88%) | 15% → **78%** | 12% → 76% |
| parakeet | 34/41 (83%) | 35/41 (85%) | 12% → **78%** | 10% → 73% |
| whisper | 36/41 (88%) | 36/41 (88%) | 10% → **85%** | 7% → 83% |

(c) now scores what it scored with the trim off (78–83%, baseline). What it
still loses is the engine's own trouble with words at -45 dBFS.

**The whole personal set** (`last_words.py wer`). Every recording, whole,
through the capture, a 300 ms tail and the trim. "Word WER" is raw WER with
spoken commands and marks left out on both sides, and addresses read as
spoken, so "comma" written as "," and "example.com" against "example dot com"
aren't errors. Data: `last-words-wer-before248.json`, `last-words-wer-mcc248.json`.

| Engine | Raw WER | Word WER | Typed WER | Typed wrong | Extra words at the end |
|---|---|---|---|---|---|
| transcribe_cpp, old trim | 6.4% | 4.0% | 3.5% | 14 | 2 |
| transcribe_cpp, new trim | 6.8% | 4.0% | 3.5% | 14 | 2 |
| parakeet, old trim | 5.9% | 4.5% | 4.2% | 15 | 4 |
| parakeet, new trim | 6.6% | 4.5% | **4.0%** | **14** | **3** |
| whisper, old trim | 7.6% | 3.7% | 2.9% | 12 | 1 |
| whisper, new trim | 6.8% | 3.7% | 2.9% | 12 | 1 |

Word WER and typed WER are the same or better on every engine. Raw WER moves
both ways because a change in a recording's length changes how an engine
writes spoken commands: "comma" one time, "," the next. Parakeet's made-up
last word on 23 ("…on Sundays period day") is gone.

**Whisper's own VAD.** faster-whisper runs Silero VAD (`vad_filter=True`,
threshold 0.5, 400 ms speech padding) after the trim. It doesn't drop the
quiet ending, so it is unchanged:

| Whisper VAD | (c) | (a) | Typed WER | Word WER |
|---|---|---|---|---|
| default (kept) | 35/41 | 36/41 | 2.9% | 3.7% |
| threshold 0.35, 600 ms padding | 34/41 | 35/41 | 3.0% | 3.9% |
| off | 35/41 | 36/41 | 2.9% | 3.7% |

## MCC-249: trailing silence for the Parakeet engines: no change

The hypothesis: Parakeet's transducer drops its last tokens when the audio
stops right after the last word, as sherpa did before it got 1.5 s of
padding. Measured on variant (a) with 0, 0.25, 0.5, 1.0 and 1.5 s of digital
silence appended to what the engine gets (`score --pad`). The first run has
MCC-247's tail and MCC-248's trim (`last-words-mcc249-pad.json`). The second
turns the tail off, so the audio ends right at the cut
(`--set audio.release_tail_ms=0`, `last-words-mcc249-pad-notail.json`).

| Engine | Audio before the padding | 0 s | 0.25 s | 0.5 s | 1.0 s | 1.5 s |
|---|---|---|---|---|---|---|
| transcribe_cpp | (a), with tail and trim | **36/41** | 35/41 | 35/41 | 33/41 | 34/41 |
| transcribe_cpp | (a), audio ends at the cut | 35/41 | 35/41 | 36/41 | 36/41 | 35/41 |
| transcribe_cpp | (b), audio ends 100 ms early | 27/41 | 28/41 | 29/41 | 29/41 | 29/41 |
| parakeet | (a), with tail and trim | 34/41 | 34/41 | 34/41 | 34/41 | 34/41 |
| parakeet | (a), audio ends at the cut | 34/41 | 34/41 | 34/41 | 35/41 | 34/41 |
| parakeet | (b), audio ends 100 ms early | 28/41 | 28/41 | 27/41 | 28/41 | 28/41 |

The full recordings score 40–41/41 at every padding. Padding moves recall by
at most two recordings, in both directions, and with the tail and trim it
makes transcribe_cpp slightly worse. Neither Parakeet engine drops its last
tokens when the audio ends abruptly, so **no padding ships**. The latency,
VRAM and unit-test criteria don't apply.

The 5–7 recordings that (a) still loses are nearly the same on every engine,
at every padding, with or without the tail: 09, 18, 22, 24 and 27. Four of
them end in a weak final consonant ("first" twice, "work", "March"); 22 ends
in "too". The set's "end of the last word" (the first 50 ms within 12 dB of
the floor) most likely falls before the last weak sound, so (a) cuts it.
That is a limit of the test set's cut, not a loss in the app: the same words
are typed from the full recordings.
