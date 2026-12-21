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
$VENV/python scripts/last_words.py score --engines parakeet --variants a --pad 0,0.5
$VENV/python scripts/last_words.py score --set vad.trim_silence=false
```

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
  right at the word, short of the last capture block. MCC-247's tail and
  MCC-249's padding both act on this.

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
