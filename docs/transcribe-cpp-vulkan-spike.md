# Spike: Parakeet on the RX 9060 XT through transcribe.cpp and Vulkan (MCC-227)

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

## Go criteria

| Criterion | Result | |
|---|---|---|
| Latency better than Parakeet on the CPU, both clips | 54 / 116 ms vs 173 / 449 ms | ✓ |
| 0 failures in 100 mixed-length dictations; soak growth under 5% | 0 of 100; PSS +0.5% over the 100, +0.0% in a 50-dictation soak, VRAM flat | ✓ |
| Host PSS in use of 500 MB or less | 136 MB | ✓ |
| Both benchmark clips at 0% WER | 0% / 0% | ✓ |

All four had to hold.

## Results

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

## Setup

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

## Answers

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
   GPU time; Parakeet on the CPU uses 7x / 6x more CPU time. Most of the
   remaining CPU time is the TDT decoder loop, which runs on the CPU (the
   library logs `pred` at 16–43 ms per clip).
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

**Accuracy on the personal set (MCC-226):** not measured. The 50 recordings
don't exist yet. On the synthetic espeak-ng reading of the same 50 prompts,
transcribe.cpp's Q8_0 Parakeet scores 6.9% raw and 5.4% typed WER (18 of 50
typed wrong). The shipping onnx INT8 export scores 6.1% and 5.0% (17 of 50).
The transcripts are identical for 37 of 50 utterances, and the differences
run both ways ("Fig Slogin" vs "Fix Login", but "launch" where onnx heard
"lunch"). This voice is synthetic, so the comparison has to be repeated on
the personal set.

**Settings needed on this card:** none. `GGML_VK_DISABLE_COOPMAT` is not
needed (answer 2). Notes for Phase 1:
- The library writes diagnostics to stderr: `ggml_vulkan`, the device line,
  and per-run decoder statistics (iteration and token counts, never text). An
  engine should route them through `transcribe_cpp.set_log_callback` into the
  app's logger.
- Shader compilation and Vulkan init cost about 240 ms and 56 MB once per
  process.

## What would change the answer

- A Mesa update that regresses RADV on GFX12. That could show up as empty
  text, which is what the RX 9070 XT report saw. Re-run
  `spike_transcribe_cpp.py samples` and `bench` after any Mesa upgrade, with
  and without `GGML_VK_DISABLE_COOPMAT=1`.
- The personal set (MCC-226). If transcribe.cpp's Q8_0 Parakeet is clearly
  less accurate than the onnx INT8 export on real speech, try its F16 GGUF
  (1.24 GB) before rejecting the engine.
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
