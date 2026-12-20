# Spike: transcribe.cpp on the RX 9060 XT through Vulkan (MCC-227, MCC-228, MCC-229)

**Decision (2026-12-20): go. Default model: Parakeet TDT 0.6B v2 Q8_0 on
Vulkan, with a 60 s idle timeout.** Ryan confirmed it in MCC-229. All four go
rules pass. On Ryan's recorded set (MCC-226), Parakeet on Vulkan types 3.2% of
words wrong, against 4.7% for Parakeet on the CPU. Granite Speech 5.0
TurboCTC is faster, but it writes no punctuation or capitals and is the least
accurate on the set (6.4%), so it can't be the default.

Parakeet TDT 0.6B v2 (MCC-227) and Granite Speech 5.0 TurboCTC (MCC-228,
[below](#granite-speech-50-turboctc-mcc-228)) were measured with the same
harness. Gate 0 (MCC-229) turns the measurements into the decision.

## Gate 0 (MCC-229)

### Go rules

| Rule | Measured | |
|---|---|---|
| 1. Faster than Parakeet on the CPU, both clips | 54 / 116 ms vs 173 / 449 ms (3.2x / 3.9x) | pass |
| 2. 0 failures in 100 mixed-length dictations, memory growth under 5% | 0 of 100; PSS +0.5%; soak +0.0% | pass |
| 3. Host RAM in use 500 MB or less | 136 MB PSS | pass |
| 4. Personal-set WER no worse than Parakeet on the CPU | typed 3.2% vs 4.7% (14 vs 15 of 50 utterances typed wrong); raw 7.0% vs 6.6% | pass |

All four must hold. Rule 4 is judged on typed WER, the text that reaches the
window. Raw WER is 3 words worse on Vulkan (51 vs 48 of 724), but that's
because transcribe.cpp's Parakeet writes more spoken commands as the
punctuation itself: "comma" comes out as ",". That happened to 14 command
words on Vulkan and 4 on the CPU. Verbal Code's text processing would have
typed the same mark, so the typed text doesn't change. Leaving those out,
Vulkan made 37 word errors and the CPU 44. For example, Vulkan got "makes sure
the error reaches the caller", where the CPU heard "make sure that. air
reaches the collar", and "Claude", where the CPU wrote "Claud". The raw
transcripts are identical for 27 of the 50 recordings. The partial-result rule
doesn't apply: the GPU wins on both clips.

Commands (one speaker, 50 recordings, 5.8 minutes of audio):

```bash
P=~/.local/share/verbal-code/venv/bin/python
SET=~/.local/share/verbal-code-dictation-set
$P scripts/benchmark_cpu.py --set-dir $SET --engines parakeet --models nemo-parakeet-tdt-0.6b-v2
$P scripts/benchmark_cpu.py --set-dir $SET --engines whisper --models large-v3-turbo --device cuda
$P scripts/spike_transcribe_cpp.py set --set-dir $SET
$P scripts/spike_transcribe_cpp.py set --set-dir $SET --variants granite-speech-5.0-470m-turboctc,granite-speech-5.0-470m-turboctc-nc
```

**Default model:** Parakeet TDT 0.6B v2. Granite is 1.7–2.2x faster, but it
fails the punctuation-and-capitals condition and drops the spoken word "dot".
On the personal set it is also the least accurate: 6.4% typed WER, all 8
address prompts wrong.

### Comparison

Benchmark process alone, 5 s idle gap, medians for the 3.8 s / 15.3 s clips.
"Synthetic WER" is raw / typed on the espeak-ng reading of the 50 prompts.

| | Whisper `large-v3-turbo`, ROCm | Parakeet v2, CPU (onnx INT8) | **Parakeet v2, Vulkan (Q8_0)** | Granite TurboCTC, Vulkan (Q8_0) |
|---|---|---|---|---|
| Latency ms | 378 / 497 | 173 / 449 | **54 / 116** | 29 / 55 |
| Host RAM in use (PSS MB) | 1102 | 954 | **136** | 113 |
| VRAM in use / peak (MiB) | 2752 / 2838 | 0 | **707 / 770** | 495 / 520 |
| CPU s per dictation | 1.39 / 1.56 | 1.47 / 3.13 | **0.20 / 0.53** (0.06 / 0.16 with `n_threads=2`) | 0.03 / 0.05 |
| GPU busy ms per dictation | 288* / 378* | 0 | **18 / 32** | 16 / 28 |
| WER, benchmark clips | 0% / 0% | 0% / 0% | **0% / 0%** | 0% / 0% (no punctuation or capitals) |
| WER, personal set, raw / typed | 8.0% / 2.9% | 6.6% / 4.7% | **7.0% / 3.2%** | 7.2% / 6.4% |
| Personal set, utterances typed wrong (addresses) | 13 of 50 (2 of 8) | 15 (3 of 8) | **14 (2 of 8)** | 24 (8 of 8) |
| Synthetic WER, raw / typed | 6.5% / 2.9% | 6.1% / 5.0% | **6.9% / 5.4%** | 7.7% / 6.5% |

\* Whole-GPU busy time; ROCm has no per-process counter (MCC-224).

### PRD targets on the RX 9060 XT

| Metric | Target | Measured, Parakeet on Vulkan | |
|---|---|---|---|
| Latency, 3.8 s clip | 150 ms or less | 54 ms | met |
| Latency, 15 s clip | 250 ms or less | 116 ms | met |
| Host RAM in use after a dictation | 300 MB or less | 136 MB (benchmark process; the daemon's own share is measured in Phase 1, O3) | met |
| VRAM in use | 1,000 MiB or less | 707 MiB (770 peak) | met |
| Host RAM after idle release | 80 MB or less | An in-process unload keeps the library and the Vulkan device: 95 MB, harness included. Only a worker that exits (P1) can return it, and that worker doesn't exist yet | revised: kept at 80 MB, measured in Phase 1 as P2's acceptance criterion, because only the P1 worker can meet it |
| VRAM after idle release | 0 MiB | 0 after process exit (card back to 3,371 MiB). An in-process unload leaves 6 MiB | met with a worker |
| CPU time per 15 s dictation | under 0.5 core-seconds | 0.53 s with the library's default threads; **0.16 s with `n_threads=2`** (latency 122 vs 118 ms) | met with a setting |
| CPU when idle | under 0.5% of one core | 0.000% over 60 s with the model loaded | met |
| GPU busy time per 15 s dictation | half of Whisper's (189 ms) or less | 32 ms | met |
| Accuracy, benchmark clips | no worse than Parakeet on the CPU | 0% / 0% | met |
| Accuracy, personal set | no worse than Parakeet on the CPU | typed WER 3.2% vs 4.7% | met |
| Reliability, 100 mixed-length dictations | 0 failures, growth under 5% | 0 failures, +0.5% | met |
| GPU download at install | 800 MB or less | 753 MB: 22.9 MB native wheel, 0.05 MB Python wheel, 729.6 MB model | met |

### Idle timeout

**Recommended default: 60 seconds.** The rule was 300 s, or 60 s if a reload
costs under 500 ms. Measured reloads:
- In-process: 272–276 ms.
- A fresh worker process, which is what Phase 1's idle release ends with:
  350 ms with the model file in the page cache, including the library import
  and Vulkan init. 575 ms cold, after the page cache dropped the file.
- The first dictation after a load adds about 50 ms over a warm one, even
  with Mesa's shader cache warm.

The usual case is under 500 ms. P3 (load while the user speaks) hides it
behind the dictation itself; a 3.8 s utterance outlasts even the cold load.

### Settings for Phase 1

- No setting is needed for correct output on this card.
  `GGML_VK_DISABLE_COOPMAT` stays unset: output is identical without it and
  15% slower. E4 should still exist for other RDNA 4 cards, and `--doctor`
  should print the ggml variables in effect.
- `session(n_threads=2)`: the library's default spins up more threads than
  the GPU path uses. With two threads, CPU time drops from 0.19 / 0.47 s to
  0.06 / 0.16 s at 55 / 122 ms (default 55 / 118 ms). Measured outside the
  harness, 5 runs each. Re-check at 1–6 threads in Phase 1's benchmark.
- Select the device explicitly by UUID
  (`00000000-1200-0000-0000-000000000000` here) and refuse a CPU or llvmpipe
  device. Without a device, the library would silently fall back to the CPU.
- Run one warm-up transcription after each load, and warm Mesa's shader cache
  at install (about 240 ms of compiling, 4.1 MiB on disk).
- Route the library's stderr through `transcribe_cpp.set_log_callback`. It
  logs only metadata, never text.
- Pin transcribe-cpp 0.6.0, transcribe-cpp-native 0.6.0 and the GGUF by
  SHA-256 (values in the Setup section below).

### Phase 1 issues

Ryan approved all eleven on 2026-12-20, and they're created in Linear. Mint 27
and English only. Each line gives the PRD requirement and its Linear issue.

1. **E1, MCC-231:** A `transcribe_cpp` engine behind `TranscriberBase`: batch dictation
   on Vulkan, selectable in config and the tray, passes the engine contract
   tests, 0% WER on both clips. It pins the wheels by hash and uses
   `n_threads=2`.
2. **E2, MCC-232:** Explicit Vulkan device, stored by UUID in the install stamp. The
   discrete card wins when there are two; `--doctor` names the device.
3. **E3, MCC-233:** CPU fallback to Parakeet on onnx when no Vulkan device works, with a
   notification and "on CPU" in the tray. `gpu_required: true` still stops.
4. **E4, MCC-234:** Driver workarounds applied from a known-bad table (empty for gfx1200
   on Mesa 26.2.4). `--doctor` prints every ggml variable in effect.
5. **P1, MCC-235:** Inference in a worker process. The daemon never imports the engine;
   a killed worker shows the error state and the next dictation works.
6. **P2, MCC-236:** Idle release on by default at 60 s, ending the worker: 80 MB or less
   and 0 MiB VRAM afterwards, with no lost audio on the next dictation.
7. **P3, MCC-237:** Load the model while the user speaks: a 3.8 s dictation from the
   released state is at most 300 ms slower than a warm one.
8. **P4, MCC-238:** Shader warm-up at install and after Mesa updates, plus a warm-up run
   after each load, so the first dictation meets the latency target.
9. **P5, MCC-239:** Memory-mapped weights: host RAM 300 MB or less with the model on the
   GPU.
10. **M2, MCC-230:** Allow-listed GGUF downloads, size and SHA-256 checked before first
    load; a mismatch is reported and the file isn't used.
11. **O3, MCC-240:** "Memory …" log lines for the daemon and the worker separately.

## Parakeet TDT 0.6B v2 (MCC-227)

**Result: all four go criteria pass.** Parakeet TDT 0.6B v2 on Vulkan is 3.2x
(short clip) to 3.9x (15 s clip) faster than Parakeet on the CPU. It uses a
seventh of the host memory and about a sixth of the CPU time, and it needs no
workaround on this card. The go/no-go decision and the choice of default
model belong to Gate 0 (MCC-229).

Run on ryan-dev (Ryzen 5 5600G, RX 9060 XT 16 GB, gfx1200, Linux Mint 27,
kernel 7.0.0-48, Python 3.14.4) on 2026-12-19. Everything ran from a
scratch directory (`/var/tmp/vc-spike`). The library was installed there with
`pip install --target`, and the app's interpreter only had it added to
`sys.path`. Nothing was installed system-wide. The app's venv,
`~/.local/share/verbal-code/` and `~/.config/verbal-code/` were unchanged
afterwards (file list, sizes, mtimes and config hashes compared). Time spent:
about two hours of the two-day box.

### Go criteria

| Criterion | Result | |
|---|---|---|
| Latency better than Parakeet on the CPU, both clips | 54 / 116 ms vs 173 / 449 ms | ✓ |
| 0 failures in 100 mixed-length dictations; soak growth under 5% | 0 of 100; PSS +0.5% over the 100, +0.0% in a 50-dictation soak, VRAM flat | ✓ |
| Host PSS in use of 500 MB or less | 136 MB | ✓ |
| Both benchmark clips at 0% WER | 0% / 0% | ✓ |

All four had to hold.

### Results

Same harness for every row: `scripts/benchmark_cpu.py`'s child process
(`benchmark_model`), 10 timed runs per clip for the Vulkan rows and 3 for the
others, each after a 5 s idle gap (MCC-225). The clips are the 3.8 s JFK
sample and the 15.3 s espeak-ng dictation from the README baseline. Two
numbers are for the 3.8 s / 15.3 s clip: latency and CPU seconds are medians.
Memory is in MB / MiB and is for the benchmark process alone, without the
app's tray and GTK. *Used* is idle memory after the timed runs, which is what a
running app holds between dictations.

| Engine / model | Device | Load s | Latency ms | CPU s | GPU ms | Peak PSS | Used PSS | Used VRAM | Peak VRAM | WER |
|---|---|---|---|---|---|---|---|---|---|---|
| Whisper `large-v3-turbo` (current GPU default) | ROCm float16 | 2.7 | 378 / 497 | 1.39 / 1.56 | 288* / 378* | 1819 | 1102 | 2752 | 2838 | 0% / 0% |
| Parakeet TDT 0.6B v2, onnx-asr (shipping) | CPU INT8 | 2.3 | 173 / 449 | 1.47 / 3.13 | 0 / 0 | 956 | 954 | 0 | 0 | 0% / 0% |
| **Parakeet TDT 0.6B v2, transcribe.cpp** | **Vulkan Q8_0** | **0.36** | **54 / 116** | **0.20 / 0.53** | **18 / 32** | **143** | **136** | **707** | **770** | **0% / 0%** |
| same, `GGML_VK_DISABLE_COOPMAT=1` | Vulkan Q8_0 | 0.36 | 62 / 120 | 0.20 / 0.53 | 26 / 43 | 139 | 132 | 706 | 769 | 0% / 0% |
| same, transcribe.cpp's CPU backend | CPU Q8_0 | 0.36 | 237 / 866 | 1.88 / 6.99 | 0 / 0 | 1185 | 1118 | 0 | 0 | 0% / 0% |
| **Granite Speech 5.0 470M TurboCTC, transcribe.cpp** (MCC-228) | **Vulkan Q8_0** | **0.25** | **29 / 55** | **0.03 / 0.05** | **16 / 28** | **118** | **113** | **495** | **520** | **0% / 0%**† |
| Granite Speech 5.0 470M TurboCTC-nc | Vulkan Q8_0 | 0.29 | 32 / 52 | 0.03 / 0.05 | 16 / 28 | 119 | 114 | 495 | 520 | 0% / 0%† |

† Granite's WER ignores what it lacks: WER compares lowercase words without
punctuation, and Granite writes neither capitals nor punctuation.

\* Whisper's GPU time is the whole GPU's `gpu_busy_percent` integrated over
the run: ROCm work has no per-process counter (MCC-224). The Vulkan rows use
the process's own `drm-engine-*` counters. The two methods were run side by
side on the same Vulkan dictations and agreed within 2% (18.4 vs 18.5 ms,
31.5 vs 31.9 ms), so the columns compare.

Against the PRD targets:

| Target | Measured | |
|---|---|---|
| Latency 150 ms (short) / 250 ms (15 s) | 54 / 116 ms | met |
| Host RAM 300 MB | 136 MB used, 143 MB peak (benchmark process; the app's tray adds its own) | met |
| VRAM 1,000 MiB | 707 MiB used, 770 MiB peak | met |

### Setup

- `transcribe-cpp` **0.6.0**: `transcribe_cpp-0.6.0-py3-none-any.whl`,
  SHA-256 `332a5bd73a62b6d63d6b2f06e4b52d9b3c2322de3674ba34609e75947cfae6b1`.
- `transcribe-cpp-native` **0.6.0** (native commit `fcdf11c`):
  `transcribe_cpp_native-0.6.0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`,
  SHA-256 `3e3bad2ba39de3ba6ebd3e9bee2a7a8bc50cf90e016394ba5be4d9703af90fbb`,
  65 MB unpacked. It carries `libggml-vulkan.so` and a set of CPU variants. It
  needs only the system's `libvulkan1` (1.4.341) and Mesa's RADV driver.
- Mesa `mesa-vulkan-drivers` **26.2.4-1ubuntu1~26.04.1** (RADV GFX1200, Vulkan
  1.4.354); kernel **7.0.0-48-generic**.
- Model: `parakeet-tdt-0.6b-v2-Q8_0.gguf`, 729,574,912 bytes, SHA-256
  `f0d0e99cebb6d3b83f1f7069b82b5d3c2e39a54545b0da039cb4bafd9c4e5caa`, from
  `handy-computer/parakeet-tdt-0.6b-v2-gguf` at commit `58239cf6`.
- Installed with
  `pip install --no-deps --require-hashes --only-binary=:all: --target /var/tmp/vc-spike/site`
  from a requirements file pinning both wheels by hash. The GGUF was fetched at
  the pinned commit and checked against Hugging Face's LFS SHA-256.
- No Ollama model was loaded. The running Verbal Code app held Whisper on the
  GPU throughout: 3,371 MiB of the card in use before every run, 12.9 GB free.
- Scripts: `scripts/spike_transcribe_cpp.py`. It holds a throwaway adapter
  that plugs transcribe.cpp into `benchmark_model`, plus the `env`, `bench`,
  `set`, `reliability`, `load`, `unload` and `samples` commands used below.
  Nothing in the app imports it.

### Answers

1. **Does Vulkan load, and does it pick the RX 9060 XT?** Yes. The wheel's
   Vulkan module loads and finds one device, `AMD Radeon RX 9060 XT (RADV
   GFX1200)`, pci `0000:12:00.0`, uuid `00000000-1200-0000-0000-000000000000`,
   with KHR_coopmat matrix cores. The 5600G's integrated graphics isn't
   visible on this machine (one DRM card, one VGA device), so there was
   nothing to confuse it with. `backend="auto"` picks the same device. The
   harness selects it explicitly, refuses any other device, and every GPU
   number above has non-zero VRAM in the process's `fdinfo`. Mesa prints
   "radv is not a conformant Vulkan implementation, testing use only" for
   GFX12. It had no effect here, but it's worth knowing for Phase 1.
2. **Correct transcripts with default settings?** Yes, and also with
   `GGML_VK_DISABLE_COOPMAT=1`. Both clips come out at 0% WER either way, with
   identical text. The empty-text failure reported on an RX 9070 XT didn't
   happen. Cooperative matrices are worth keeping: without them the short clip
   is 15% slower (62 vs 54 ms) and GPU time is 34–44% higher.
3. **Latency, with and without the idle gap:** 54 / 116 ms with a 5 s gap,
   50 / 122 ms back to back (10 runs each). The gap costs at most 4 ms here.
4. **Memory:** host PSS 128 MB idle after load, 136 MB in use, 143 MB peak.
   VRAM 701 MiB after load (696 MiB of weights copied to the card), 707 MiB in
   use, 770 MiB peak during the 15 s clip. The library alone (import plus
   Vulkan init) is about 56 MB of PSS.
5. **CPU and GPU time per dictation:** 0.20 / 0.53 CPU seconds and 18 / 32 ms
   of GPU time. Whisper on ROCm uses 7x / 3x more CPU time and 16x / 12x more
   GPU time; Parakeet on the CPU uses 7x / 6x more CPU time. The TDT decoder
   loop runs on the CPU (the library logs `pred` at 16–43 ms per clip), but
   most of the CPU time is the library's default thread pool: with
   `session(n_threads=2)` it drops to 0.06 / 0.16 s at about the same latency
   (see Gate 0, Settings for Phase 1).
6. **Model load time:** 350 ms with the file in the page cache and 575 ms cold
   (pages evicted with `posix_fadvise(DONTNEED)`). Both include importing the
   library and initialising Vulkan in a fresh process. Inside a live process
   that has unloaded the model, a reload takes 272–276 ms, and the first
   dictation after it takes 106 ms for the 15 s clip.
7. **Shader compile and cache:** with an empty Mesa shader cache the first
   transcription (2 s of silence) takes 325 ms, against 78–91 ms with a warm
   cache and 28 ms once warm in-process. So compiling the pipelines costs about
   240 ms, once. A second process reuses Mesa's on-disk cache: 4.1 MiB, written
   to `MESA_SHADER_CACHE_DIR`, by default `~/.cache/mesa_shader_cache_db`.
   Even with a warm cache the first run in a process costs about 50 ms extra,
   so a warm-up run at load time is still worth it.
8. **Reliability:** 100 dictations of 2.2–24.7 s, each a run of whole
   utterances from the synthetic dictation set (so every one has a reference),
   with 0.3 s pauses: **0 failures** (no exception, no empty output, none over
   50% WER). Pooled WER was 7.5%; latency median 118 ms, max 171 ms. PSS went
   247 → 248 MB (+0.5%) and VRAM 707 → 712 MiB. The benchmark's soak check
   (`--soak 50`) gave +0.0% PSS (136 → 136 MB), VRAM flat at 707 MiB.
9. **What is released:**

   | Point in a live process | PSS MB | Process VRAM MiB |
   |---|---|---|
   | Start (harness imported) | 23 | 0 |
   | Library imported | 79 | 0 |
   | Model loaded | 128 | 701 |
   | After a dictation | 135 | 707 |
   | After `Model.close()` | 97 | 6 |
   | After `malloc_trim` | 95 | 6 |
   | Reloaded, after a dictation | 135 | 707 |

   An unload returns everything but the library and the Vulkan device: 6 MiB
   of VRAM and about 72 MB of PSS over the start. A reload comes back to the
   same numbers, so nothing accumulates. When the process exits, the card's
   VRAM use returns to exactly where it was before (3,371 MiB).

**Accuracy on the personal set (MCC-226):** recorded on 2026-12-20, after this
spike. Raw WER is 7.0% and typed WER 3.2%, with 14 of 50 typed wrong. The onnx
export on the CPU scores 6.6% and 4.7%, with 15 wrong (see Gate 0, go rule 4).
Before the recordings existed, the comparison ran on the synthetic espeak-ng
reading of the same 50 prompts.
On that set,
transcribe.cpp's Q8_0 Parakeet scores 6.9% raw and 5.4% typed WER (18 of 50
typed wrong). The shipping onnx INT8 export scores 6.1% and 5.0% (17 of 50).
The transcripts are identical for 37 of 50 utterances, and the differences
run both ways ("Fig Slogin" vs "Fix Login", but "launch" where onnx heard
"lunch").

**Settings needed on this card:** none. `GGML_VK_DISABLE_COOPMAT` is not
needed (answer 2). Notes for Phase 1:
- The library writes diagnostics to stderr: `ggml_vulkan`, the device line,
  and per-run decoder statistics (iteration and token counts, never text). An
  engine should route them through `transcribe_cpp.set_log_callback` into the
  app's logger.
- Shader compilation and Vulkan init cost about 240 ms and 56 MB once per
  process.

### What would change the answer

- A Mesa update that regresses RADV on GFX12. That could show up as empty
  text, which is what the RX 9070 XT report saw. Re-run
  `spike_transcribe_cpp.py samples` and `bench` after any Mesa upgrade, with
  and without `GGML_VK_DISABLE_COOPMAT=1`.
- A second speaker or microphone. The personal set is one voice. If Q8_0
  Parakeet turns out clearly less accurate than the onnx INT8 export for
  someone else, try transcribe.cpp's F16 GGUF (1.24 GB) before rejecting the
  engine.
- Re-test with the same commands:

  ```bash
  P=~/.local/share/verbal-code/venv/bin/python
  $P scripts/spike_transcribe_cpp.py env
  $P scripts/spike_transcribe_cpp.py samples --wav jfk.wav --wav dictation.wav
  $P scripts/spike_transcribe_cpp.py bench --wav jfk.wav --wav dictation.wav --runs 10
  $P scripts/spike_transcribe_cpp.py reliability --set-dir <set> -n 100
  $P scripts/spike_transcribe_cpp.py bench --wav jfk.wav --wav dictation.wav --soak 50
  $P scripts/spike_transcribe_cpp.py load
  $P scripts/spike_transcribe_cpp.py unload --wav dictation.wav
  $P scripts/spike_transcribe_cpp.py set --set-dir <set>
  ```

## Granite Speech 5.0 TurboCTC (MCC-228)

**Result: Granite doesn't replace Parakeet as the default.** It is about twice
as fast as Parakeet on this card and uses almost no CPU, but it writes no
punctuation or capitals, and it drops the spoken word "dot", which breaks
dictated addresses.

Same machine, harness, settings and isolation as above, on 2026-12-19. Each
model ran in its own process, so the memory figures are for Granite alone.
Time spent: about half an hour.

### Conditions for replacing Parakeet as the default

| Condition | Result | |
|---|---|---|
| Faster than Parakeet on this card, both clips | 29 / 55 ms vs 54 / 116 ms | ✓ |
| WER on the personal set no worse than Parakeet's | worse: typed 6.4% vs 3.2%, 24 vs 14 utterances typed wrong (raw 7.2% vs 7.0%) | ✗ |
| Punctuation and capitals without a second model or pass | none produced, in either variant, with any setting | ✗ |
| 0 failures in 100 mixed-length dictations | 0 of 100, both variants | ✓ |

All four had to hold, so this is a fail on two conditions. The personal set
was recorded on 2026-12-20, after this section was first written; it confirms
the answer.

### Models

| File | Variant | Quantisation | Size (bytes) | SHA-256 |
|---|---|---|---|---|
| `granite-speech-5.0-470m-turboctc-Q8_0.gguf` | `granite-speech-5.0-470m-turboctc` (Apache-2.0) | Q8_0 | 505,606,496 | `0408fe0b33be19af5be423d8ba6b43768608b6f065e1ac97b78c84b55c140738` |
| `granite-speech-5.0-470m-turboctc-nc-Q8_0.gguf` | `granite-speech-5.0-470m-turboctc-nc` (CC-BY-NC-SA-4.0) | Q8_0 | 505,885,856 | `383ab69dc940f441fb7064e8aa41f71ac2d24d5bc4c64b6d17167a044c68c03d` |

From `handy-computer/granite-speech-5.0-470m-turboctc-gguf` at commit
`0cf5be9f` and `handy-computer/granite-speech-5.0-470m-turboctc-nc-gguf` at
`73e511af`, each checked against Hugging Face's LFS SHA-256.

### Answers

1. **Latency:** 29 / 55 ms with the 5 s gap, 25 / 57 ms without (10 runs each).
   The nc variant measured 32 / 52 and 25 / 54 ms. That's 1.7–2.2x faster than
   Parakeet on Vulkan, far short of the 3.5x the leaderboard's batched NVIDIA
   numbers suggest: at one dictation per call, fixed costs dominate.
2. **Resources per dictation:** 0.03 / 0.05 CPU seconds (Parakeet on Vulkan:
   0.20 / 0.53; CTC has no decoder loop on the CPU), 16 / 28 ms of GPU time,
   113 MB host PSS in use, 495 MiB VRAM in use, 520 MiB peak.
3. **Size and load:** 506 MB for Q8_0. Load is 257 ms with the file in the
   page cache and 402 ms cold, including the library import and Vulkan init.
   An in-process reload takes 184 ms. With an empty shader cache the first run
   takes 456 ms, against 75–85 ms with a warm one.
4. **Reliability:** 0 failures in the same 100 mixed-length dictations, for
   both variants. Latency median 59–60 ms, max 90–94 ms. PSS grew 4.0% over
   the 100 (209 → 217 MB) against Parakeet's 0.5%, inside the 5% limit but
   worth watching. VRAM went 495 → 505 MiB.
5. **Output form:** all lowercase, no punctuation, in both variants.
   `model.supports("pnc")` is false, and `run(pnc="on")` returns the same
   text. Spoken commands come through as words ("question mark", "period"),
   so Verbal Code's own text processing turns them into punctuation and
   capitalises after them, but nothing else is capitalised or punctuated. The
   word "dot" is usually dropped, so addresses can't be dictated: all 8
   address prompts in the synthetic set were typed wrong (Parakeet: 4).

   | Audio | Parakeet TDT 0.6B v2 | Granite TurboCTC | Granite TurboCTC-nc |
   |---|---|---|---|
   | JFK, 3.8 s | Ask not what your country can do for you. Ask what you can do for your country. | ask not what your country can do for you ask what you can do for your country | ask not what your country can do for you ask what you can do for your country |
   | Dictation, 15.3 s | Please send the quarterly report to the team by Friday. The build failed again, because the test runner could not find the configuration file, so check the path in the settings, and run it one more time before the review meeting. | please send the quarterly report to the team by friday the build failed again because the test runner could not find the configuration file so check the path in the settings and run it one more time before the review meeting | (same as TurboCTC) |
   | Set prompt 15 ("can you send me the slides from yesterday question mark") | Can you send me the slides from yesterday question mark? | can you send me the slides from yesterday question mark | can you send me the slides from yesterday question mark |
   | Set prompt 39 ("send it to jane dot doe at example dot com period") | Send it to jane.go at example.com period. | send it to jane doe example com period | send it to jane example com period |

6. **Accuracy:** on the personal set (Ryan's voice, 50 recordings):

   | Model | Raw WER | Typed WER | Typed wrong | Of which addresses |
   |---|---|---|---|---|
   | Parakeet, transcribe.cpp Vulkan | 7.0% | 3.2% | 14 | 2 of 8 |
   | Granite TurboCTC | 7.2% | 6.4% | 24 | 8 of 8 |
   | Granite TurboCTC-nc | 7.2% | 6.7% | 24 | 8 of 8 |

   Before the recordings existed, on the synthetic espeak-ng reading of the
   same prompts:

   | Model | Raw WER | Typed WER | Typed wrong | Of which addresses |
   |---|---|---|---|---|
   | Parakeet, transcribe.cpp Vulkan | 6.9% | 5.4% | 18 | 4 of 8 |
   | Granite TurboCTC | 7.7% | 6.5% | 27 | 8 of 8 |
   | Granite TurboCTC-nc | 8.0% | 6.7% | 22 | 8 of 8 |

**Differences from Parakeet on the benchmark clips, word by word:** none in
the words. Both variants produce exactly Parakeet's words for both clips. The
differences are only in form:
- JFK: Parakeet capitalises "Ask" (twice) and ends both sentences with ".".
- Dictation: Parakeet capitalises "Please", "Friday" and "The". It adds "."
  after "Friday" and "meeting", and "," after "again", "file" and "settings".

**Vocabulary biasing:** `model.supports("vocabulary")` is **false** for Granite
and **true** for Parakeet TDT 0.6B v2. So the PRD's plan to pass dictionary
terms to the engine works only with Parakeet.

### What would change the answer

A Granite release with punctuation and capitals, or a TurboCTC export that
keeps "dot". The leaderboard's speed advantage doesn't carry over to single
dictations on this card (2x, not 3.5x). With Parakeet on Vulkan already at
54 / 116 ms, the extra speed is worth less than correct dictation. Re-test
with `spike_transcribe_cpp.py samples`, `bench` and `set` using
`--variants granite-speech-5.0-470m-turboctc`.
