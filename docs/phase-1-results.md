# Phase 1 results: Gate 1 (MCC-243)

**Decision (2026-12-20): go on Phase 2 is recommended; Ryan makes the call
after a working day of his own dictation on the engine (MCC-243).** Ten of
the twelve targets are met with room to spare. Two miss by a small margin,
and neither is a defect:

- Typed WER in the app is 3.4% against 3.2%. That is one word out of 596,
  and the app's silence trim causes it.
- Memory grows 5.5% from dictation 10 to dictation 100, against 5%. All of
  that growth happens in the first pass over the set. The second and third
  passes add 0.0%.

The plan's stop rule is a target missed by more than 20% after tuning. The
two misses are 6% and 10% over, so neither triggers it. A defect found in
the first hours of use, "comma" typing `,,,` (MCC-245), is fixed on main.

Parakeet TDT 0.6B v2 on Vulkan (`stt.engine: transcribe_cpp`) was measured
inside the real app. That includes the speech worker (MCC-235), idle release
at 60 s (MCC-236), loading while the user speaks (MCC-237), and shader
warm-up (MCC-238). Whisper on ROCm and Parakeet on the CPU were measured the
same way on the same day.

## Targets

Reference machine: Ryzen 5 5600G, RX 9060 XT 16 GB, Mint 27, Mesa
26.2.4, default settings. Latency is the app's own `dictation_latency_ms=`
line, from hotkey release to injection complete. Memory is the app's
"Memory …" lines (MCC-240), which give the daemon and the worker apart. PSS
is in MiB.

| Metric | Target | Measured | |
|---|---|---|---|
| Release to text, 3.8 s clip, warm | ≤ 150 ms | 54 ms | met |
| Release to text, 15 s clip, warm | ≤ 250 ms | 113 ms | met |
| Same from the released state, 3.8 s clip | ≤ 300 ms slower than warm | 59 ms (+5 ms) | met |
| Host RAM in use, daemon + worker | ≤ 300 MB | 183 MiB loaded and idle (39 + 144); 211 MiB after the set's longest clips | met |
| VRAM in use | ≤ 1,000 MiB | 707 MiB; 905 MiB peak on a 30 s piece | met |
| Host RAM after idle release | ≤ 80 MB | 41 MiB (the worker has exited) | met |
| VRAM after idle release | 0 MiB | 0 MiB | met |
| CPU time per 15 s dictation | < 0.5 core-s | 0.14 core-s (daemon + worker) | met |
| CPU when idle | < 0.5% of a core | 0.0% loaded, 0.0% released (30 s each) | met |
| Typed WER, personal set | ≤ 3.2% | 3.4% in the app; 3.2% in the benchmark | missed by 1 word: accept |
| 100 mixed-length dictations | 0 failures, growth < 5% | 0 of 150; +5.5% from dictation 10 to 100, then +0.0% per pass | missed, warm-up only: accept |
| First dictation after install, reboot, cleared shader cache | warm targets | 54 / 126 ms with an empty cache warmed as the installer does; 163 / 246 ms unwarmed | met |

### The two misses

**Typed WER, 3.4% against 3.2%.**
- **Cause:** the app trims silence before it transcribes (`vad.trim_silence`, -40 dB) and the benchmark doesn't. Transcribing every clip both ways through the same worker:
  - untrimmed: 19 of 596 words wrong (3.2%);
  - trimmed: 20 of 596 (3.4%);
  - only two clips differ: clip 05 gains two errors and clip 39 loses one.
- **On the other engines:** Parakeet on the CPU types 3.9% in the app and 4.7% in the benchmark; Whisper types 2.9% in both. The trim was only tested on transcribe_cpp, so these differences aren't attributed to it.
- **Recommendation: accept.** A one-word difference on 50 recordings is not enough evidence to tune the trim against.

**Memory growth, +5.5% against 5%.**
- **Measured:** total PSS was 200 MiB after dictation 10, and 211 MiB after the first pass (50 dictations). After the second and third passes it was still 211 MiB.
- **Cause:** dictation 10 comes before the set's longest clips (12, 21 and 47, at 20–27 s). The worker's working set reaches its size the first time it sees them. It then stays at that size.
- **Gate 0:** its benchmark soak measured the warm model the same way (+0.5%).
- **Recommendation: accept.** A leak would show up between passes, and they add nothing.

## Comparison

All three engines ran in the app (`scripts/gate1_app.py`) on 2026-12-20,
from the same tree and with the same clips. The set was run three times:
150 dictations, 0.5 s apart.

| | transcribe_cpp (Vulkan) | Parakeet (CPU) | Whisper large-v3-turbo (ROCm) |
|---|---|---|---|
| Release to text, 3.8 s / 15 s, warm | **54 / 113 ms** | 177 / 440 ms | 293 / 361 ms |
| 3.8 s from the released state | 59 ms | 176 ms | 292 ms |
| CPU per dictation, 3.8 s / 15 s | **0.07 / 0.14 core-s** | 1.49 / 3.03 | 1.21 / 1.28 |
| Host RAM, loaded and idle | **183 MiB** (daemon 39 + worker 144) | 958 MiB | 1,100 MiB |
| VRAM, loaded | 707 MiB | 0 | 2,752 MiB |
| Host RAM / VRAM after idle release | **41 MiB / 0** | 100 MiB / 0 | 1,107 MiB / 540 MiB |
| CPU when idle | 0.0% | 0.0% | 0.03% |
| Typed WER, personal set | 3.4% | 3.9% | **2.9%** |
| Failures in 150 | 0 | 0 | 0 |
| PSS growth, dictation 10 → 100 / per later pass | +5.5% / 0.0% | +44.9% / 0.0% | +0.2% / 0.0% |

Notes:
- **Whisper's first timed dictation took 3.4 s**, its first launch on ROCm. It doesn't move the median of five.
- **Whisper has no idle release by default** (`IDLE_RELEASE_DEFAULTS`). The row shows a forced release, which unloads the model but keeps the ROCm runtime.
- **Parakeet on the CPU grows** while onnxruntime's arena reaches the size of the longest clip. That takes the first pass, and the passes after it add nothing.

## Thread count

transcribe_cpp's thread count (`stt.transcribe_cpp.n_threads`), re-checked
with `scripts/benchmark_cpu.py --set stt.transcribe_cpp.n_threads=N` (7 runs
per clip, 5 s idle gap):

| Threads | Latency, 3.8 s / 15 s | CPU per dictation |
|---|---|---|
| 1 | 66 / 127 ms | 0.08 / 0.14 core-s |
| **2 (default)** | **51 / 103 ms** | **0.07 / 0.17** |
| 3 | 51 / 98 ms | 0.09 / 0.20 |
| 4 | 53 / 96 ms | 0.12 / 0.24 |
| 5 | 50 / 94 ms | 0.13 / 0.28 |
| 6 | 54 / 98 ms | 0.15 / 0.33 |

**Keep 2.**
- One thread is 15–25 ms slower.
- Beyond two threads, the 15 s clip gains at most 9 ms, but CPU time doubles by six threads.
- The transcripts are identical at every thread count.

## Fixes the measurements produced

- **Text is typed about 50 ms sooner, on every engine.**
  - **Before:** the app slept a fixed 50 ms before typing (`_PRE_INJECT_DELAY_SECONDS`), so the pause came on top of transcription.
  - **Now:** the pause counts from the hotkey release, and transcription already outlasts it.
- **transcribe_cpp cuts long dictations at 30 s instead of 25 s** (`TCPP_CHUNK_SECONDS`).
  - **The problem:** cutting the set's 26.6 s and 27.3 s utterances at 25 s lost words. Typed WER in the benchmark was 3.7%; with whole utterances it is 3.2%.
  - **The cost:** peak VRAM grows with the piece length. On the RX 9060 XT it is 846 MiB at 25 s, 905 at 30 s, 1,160 at 45 s and 1,961 at 300 s, so 30 s keeps the peak under the 1,000 MiB target.
  - **Knock-on changes:** the free-VRAM check now asks for 910 + 128 MiB, and the installer says ~1.1 GB.
- **Spoken "comma" typed `,,,`** (MCC-245, merged separately). This was found during use; Gate 0's benchmark could not see it, because WER counts words.

## Shader cache

The first dictation after Mesa's shader cache is emptied pays for compiling
the engine's shaders. The installer, `update.sh` and the app after a Mesa
update all warm the cache first (MCC-238). Measured with
`scripts/benchmark_cpu.py --empty-shader-cache`: each row runs in a new
process with a new, empty `MESA_SHADER_CACHE_DIR`.

| First dictation after load | 3.8 s clip | 15 s clip |
|---|---|---|
| Empty cache, no warm-up | 163 ms | 246 ms |
| Empty cache, warmed (`--warm-shaders`, as at install) | **54 ms** | **126 ms** |
| Later dictations (median) | 59 ms | 109 ms |

**Warmed, the first dictation meets the warm targets** (150 / 250 ms).
Without the warm-up, the 3.8 s clip would miss its target by 13 ms.

**The reboot was not performed.** A reboot leaves the on-disk shader cache
where it was, so the first dictation after one is a new process with a warm
cache. MCC-238 measured that case at 56 / 101 ms.

## Setup

```bash
P=~/.local/share/verbal-code/venv/bin/python
cd /var/tmp   # the clips live in /var/tmp/vc-bench
$P scripts/gate1_app.py --engine transcribe_cpp --json gate1-app-tcpp.json
$P scripts/gate1_app.py --engine parakeet --json gate1-app-parakeet.json
$P scripts/gate1_app.py --engine whisper --model large-v3-turbo --json gate1-app-whisper.json
W="--wav vc-bench/jfk38-16k.wav --wav vc-bench/dictation15-16k.wav"
for n in 1 2 3 4 5 6; do
  $P scripts/benchmark_cpu.py $W --engines transcribe_cpp --runs 7 --set stt.transcribe_cpp.n_threads=$n \
    --json gate1-threads-$n.json
done
$P scripts/benchmark_cpu.py $W --engines transcribe_cpp --empty-shader-cache
$P scripts/benchmark_cpu.py $W --engines transcribe_cpp --empty-shader-cache --warm-shaders
# The README's tables:
$P scripts/benchmark_cpu.py $W --engines transcribe_cpp,parakeet \
  --models parakeet-tdt-0.6b-v2,nemo-parakeet-tdt-0.6b-v2 --markdown
$P scripts/benchmark_cpu.py $W --engines whisper --models large-v3-turbo --device cuda --markdown
$P scripts/benchmark_cpu.py --set-dir ~/.local/share/verbal-code-dictation-set \
  --engines transcribe_cpp,parakeet --models parakeet-tdt-0.6b-v2,nemo-parakeet-tdt-0.6b-v2 --markdown
```

`gate1_app.py` runs the real `VerbalCode` object. Only two parts are
replaced:
- **Microphone:** a WAV clip, handed back on release.
- **Injector:** a list in memory. Typed text is never logged or written.

It copies the dictionary and the install stamp to a scratch directory, so it
never writes the user's files, and it doesn't start the hotkey listener.

The clips are the 3.8 s JFK sample and the first 15.0 s of the README's
15.3 s espeak dictation, both at 16 kHz. The README's benchmark tables use
the two original files, which have reference texts.
Timed dictations wait 5 s before each press. A "from released" dictation
holds the key for the clip's length, so the model reloads while the clip
"plays".

The README's tables come from `scripts/benchmark_cpu.py --markdown`, which
prints them in the README's format.
