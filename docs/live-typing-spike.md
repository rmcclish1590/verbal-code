# Spike: live typing on the GPU engine (MCC-254)

**Decision (proposed 2026-12-22, waiting for Ryan's confirmation): go. Build
live typing on Parakeet Unified EN 0.6B, for people who turn live typing on.
Keep Parakeet TDT 0.6B v2 as the default model for everyone else.** Parakeet
v2 can't stream in transcribe.cpp. Unified passes all four go rules at one
setting (0.56 s chunk, 0.56 s right context). With live typing on, one loaded
model does both streaming and batch.

Measured on the reference machine (Ryzen 5 5600G, RX 9060 XT, Mint 27, Mesa
26.2.4) with transcribe-cpp 0.6.0.

## Go rules, Parakeet Unified at 5600/560/560

| Rule | Measured | |
|---|---|---|
| 3% WER or better on the 15 s clip, streaming | 0.0% (0 of 41 words), 4 of 4 runs | pass |
| Committed text is never revised | 0 revisions over the 50 recordings and the 15 s clip | pass |
| Typed WER on the personal set no worse than sherpa Kroko's, streamed | 4.03% vs 7.55% (24 vs 45 of 596 words) | pass |
| GPU busy time reported; under 1 core-second of CPU for a 15 s live dictation | 650–850 ms GPU; 0.86–0.90 s CPU | pass, narrowly |

The CPU figure is the engine's own process, fed every 100 ms. Moving the audio
to the worker adds a little that wasn't measured. The build has about 0.1 s to
spare and should measure this again.

## Comparison

A setting is left context / chunk / right context in ms. "Personal set" is the
50 recordings (MCC-226). The 15 s clip is `dictation.wav`, an espeak-ng
reading, played in real time.

| | sherpa Kroko, CPU (today) | Parakeet TDT v2 | **Unified 5600/560/560** | Unified 5600/160/400 |
|---|---|---|---|---|
| Streams | yes | **no** | yes | yes |
| Personal set, streamed, typed WER | 7.55% | – | **4.03%** | 4.70% |
| Personal set, streamed, raw WER | 9.53% | – | **6.91%** | 7.32% |
| Personal set, batch, typed WER | 6.88% | 3.19% | 3.36% | same model |
| 15 s clip, streamed WER | 41.5% | – | **0.0%** | 0.0% |
| Word spoken to committed, median / worst | after a pause only | – | 0.92 / 1.38 s | 0.56 / 0.84 s |
| Final text after the release | 69 ms | – | 43–57 ms | 43 ms |
| CPU while speaking 15 s | 6.67 s | – | **0.86–0.90 s** | 2.46 s (fails the rule) |
| GPU busy while speaking 15 s | 0 | – | 650–850 ms | 2,417 ms |
| RAM (PSS) / VRAM | 184 MiB / 0 | 125 / 707 MiB | 104 / 737 MiB | 106 / 735 MiB |

Two other settings on the personal set, streamed and typed: 5600/80/80 made
5.87% errors, and the library's default made 4.70%.

MCC-254 quotes 7% for Kroko on "the 15 s clip". This clip gives 41.5%, which
matches the README's benchmark table (41%). It is a synthetic voice, so the
personal set is the fairer comparison.

## The seven questions

1. **Can Parakeet TDT v2 stream?** No. `capabilities.supports_streaming` is
   False and `session.stream()` raises `NotImplementedByModel`. Unified
   reports True.
2. **WER streamed against batch.** Unified, personal set, typed: 4.03%
   streamed, 3.36% batch. Raw: 6.91% and 5.52%. On the 15 s clip it made no
   errors streamed.
3. **Is committed text revised?** Never seen. After each 100 ms feed, the new
   committed text had to start with the previous one. That held for all 50
   recordings at every setting. The library also documents committed text as
   append-only.
4. **Delay to committed text.** 0.92 s median and 1.38 s worst at 560/560.
   Word times come from Parakeet v2's batch timestamps (80 ms steps). Kroko
   commits only after 1.2 s of silence or at 20 s, so it committed nothing
   during the 15 s clip, and in 46 of the 50 recordings.
5. **Cost while speaking.** In the table. Batch dictation spends nothing
   while the key is held.
6. **Latency after the release.** 43–57 ms, against 139 ms for a batch pass
   over the same clip.
7. **Parakeet Unified.** The Q8_0 file is 731 MB, against 730 MB for v2. Load
   time is 0.28 s from a warm file cache, the same as v2. Batch latency is
   also the same: 57 / 139 ms against 56 / 139 ms on the 3.8 / 15 s clips.
   Batch typed WER is 3.36% against 3.19%, one word in 596.

### Licence

Unified is under the NVIDIA Open Model License (version of 2025-10-24), not
CC-BY-4.0. Its text says models are commercially usable, grants a royalty-free
licence to use and distribute them, and claims no rights in the output. Anyone
who *distributes* the model must pass on the agreement and an attribution
notice. The installer would fetch the file from Hugging Face to the user's
machine, as it does for v2, so Verbal Code itself would not distribute it. The
licence binds the person who uses the model, so the installer should name it
and link to it before the download. This is a plain reading, not legal advice.

## What making Unified the default for everyone would cost

- **Batch accuracy:** one more wrong word in 596, too small to call.
- **Download:** the same size, but every current user would fetch 731 MB again.
- **Licence:** stricter terms than CC-BY-4.0 for people who never use live
  typing.

It would gain nothing for batch users, so the proposal loads Unified only when
`stt.streaming_enabled` is true.

## Notes for the build (MCC-256)

- **Commits can split a word.** 2 of 25 commits on the 15 s clip started
  mid-word. Type only up to the last complete word, and hold the rest.
- **Commits ignore phrases.** The dictionary, address rules and spoken
  commands ("new line", "ryan at example dot com") need whole phrases, and the
  app processes each piece on its own. The WERs above process the whole
  dictation at once, so splitting it badly would make them worse. Measure the
  typed text as the app would type it.
- One stream at a time per model: other runs raise `Busy` meanwhile.
- Unified accepts vocabulary hints in batch mode. Hints weren't tested on a
  stream.

## Method

The spike ran from `/var/tmp/vc-spike` (a `--target` install and the models)
and changed nothing in the app, its venv or its config. Accuracy runs feed
100 ms pieces as fast as they go. Timing runs feed them in real time, one
process at a time, after one warm-up stream: four runs at 560/560, one each
for Kroko and 160/400.

Model: `handy-computer/parakeet-unified-en-0.6b-gguf` at
`843b1b175ace04f5a89d379c79e2518c0d065b25`,
`parakeet-unified-en-0.6b-Q8_0.gguf`, 731,357,568 bytes, SHA-256
`4b50b6dd862bf6e346929aaf4f5eaacec003bfa3f56462d6c874b41ef2f38795`. Size and
hash were checked by `gguf_models.ensure_downloaded` before the first load.

```bash
P=~/.local/share/verbal-code/venv/bin/python
$P scripts/spike_live_typing.py set --engines sherpa,default,5600/560/560
$P scripts/spike_live_typing.py set --engines 5600/160/400 --shard 0/3   # and 1/3, 2/3
$P scripts/spike_live_typing.py paced --engines sherpa,5600/560/560,5600/160/400
```
