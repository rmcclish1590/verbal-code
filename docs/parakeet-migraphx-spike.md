# Spike: Parakeet on the AMD GPU through ONNX Runtime MIGraphX (MCC-212)

**Decision: no-go.** Parakeet stays CPU-only on AMD GPUs. MCC-213 is cancelled.

Run on ryan-dev (Ryzen 5 5600G, RX 9060 XT 16 GB, gfx1200, ROCm 7.2.1,
Linux Mint 22, Python 3.12) on 2026-11-29. Everything was done in a scratch
venv and a scratch directory; nothing was installed system-wide and the
app's own venv was not modified. Time spent: about one hour of the two-day
box.

## Go criteria

| Criterion | Result | |
|---|---|---|
| Stable across 100 dictations of mixed length | 5–10 failures in every run of 12–22 dictations | ✗ |
| Latency no worse than CPU INT8 | 560–920 ms steady state vs 174 ms (3.8 s clip) | ✗ |
| Host PSS lower than CPU INT8 | 2.5–3.5 GB vs 0.95 GB (1.37 GB before MCC-211) | ✗ |
| First compile under 5 minutes, cached afterwards | 5–10 s per input shape, cached on disk (38 MB) | ✓ |

All four had to hold.

## Setup

- Wheel: `onnxruntime-migraphx` **1.27.1** from PyPI,
  `onnxruntime_migraphx-1.27.1-cp312-cp312-manylinux_2_34_x86_64.whl`,
  SHA-256 `089c992442b6bff9f7786173ce6a31db111b104ae66be34d5467593951d905a4`.
  `libonnxruntime_providers_migraphx.so` needs `libmigraphx_c.so.3` and
  `libamdhip64.so.7`.
- System packages it needs that a Verbal Code machine doesn't have: `migraphx`
  2.15.0.70201 (69 MB) and its dependencies `miopen-hip` 3.5.1.70201 (308 MB),
  `hip-dev` and `half`. For the spike the two `.deb` files were fetched with
  `apt-get download` and unpacked with `dpkg -x` into a scratch directory,
  then put on `LD_LIBRARY_PATH` ahead of `/opt/rocm/lib`.
- Model: `istupakov/parakeet-tdt-0.6b-v2-onnx`, float export
  (`encoder-model.onnx` + 2.4 GB `encoder-model.onnx.data`,
  `decoder_joint-model.onnx`), loaded with
  `onnx_asr.load_model("nemo-conformer-tdt", <dir>, quantization=None,
  providers=[("MIGraphXExecutionProvider", {"migraphx_fp16_enable": …,
  "migraphx_model_cache_dir": …}), "CPUExecutionProvider"])`.
- Audio: the 3.8 s JFK clip shipped with sherpa's Kroko model, a 15.4 s
  espeak-ng dictation, and random cuts of 1.5–24.5 s from their concatenation.

## Answers

1. **Does the wheel load, and is the provider available?** Yes.
   `onnxruntime.get_available_providers()` returns
   `['MIGraphXExecutionProvider', 'CPUExecutionProvider']` on gfx1200 with
   ROCm 7.2.1, without `HSA_OVERRIDE_GFX_VERSION`.
2. **Does a float export compile and transcribe?** fp32 compiles and
   transcribes the clips correctly. `migraphx_fp16_enable` also compiles,
   with the same failures and slightly worse latency (613 vs 563 ms). The INT8
   export wasn't tried: MIGraphX INT8 needs calibration, and the export uses
   CPU-style dynamic quantisation.
   *Side finding:* onnxruntime 1.27 refuses to load the encoder straight from
   the Hugging Face cache ("External data path escapes model directory"),
   because the snapshot's symlinks resolve into `blobs/`. A plain local copy
   loads. Any future onnxruntime upgrade in the app would hit the same check
   with Parakeet's float model.
3. **First compile and cache:** each new input shape takes 5–10 s on first
   use (9.9 s for the first 3.8 s clip). The cache directory then holds one
   `.mxr` per shape (38 MB after ~20 shapes), and a new process reuses them.
   This is the only criterion that passes.
4. **Does padding to fixed lengths help?** No. Without padding, every
   dictation of about 18.8 s or longer failed: 5 of 22 in one run, 5 of 12
   with fp16. With padding to 5/10/15/25 s buckets, 8–10 of 22 failed,
   including the 3.8 s clip padded to 5 s, which raised an `AssertionError`
   inside onnx-asr's decoder. The plain CPU provider decodes the same padded
   input correctly, so MIGraphX's encoder output is wrong for those shapes.
   That matches ROCm/AMDMIGraphX#4618.
5. **Against the CPU INT8 baseline** (steady-state latency for the 3.8 s /
   15.4 s clip; host PSS after use):

   | Run | Latency | Host PSS | Process VRAM |
   |---|---|---|---|
   | CPU INT8 (shipping, MCC-211) | 173 / 466 ms | 946 MB | 0 |
   | CPU fp32, same float export | 290 ms (3.8 s) / 720 ms (10 s) | 2506 MB | 0 |
   | MIGraphX fp32, fresh session | 200–270 ms (3.8 s) | 3.6 GB peak RSS | — |
   | MIGraphX fp32 after mixed lengths | 563 / 555 ms | 3191–3531 MB | 205 MiB |
   | MIGraphX fp16 after mixed lengths | 613 / 584 ms | 3545 MB | 186 MiB |

   Only about 200 MiB of VRAM is in use, so the fp32 weights (2.4 GB) stay in
   host memory. MIGraphX takes only part of the graph and the rest runs on
   the CPU provider. Host memory is 2.5–3.7x the INT8 baseline, which is the
   opposite of the goal. Even a fresh session is no faster than INT8 on the
   CPU.
6. **Does swapping the wheel break other engines?** No. sherpa-onnx ships
   its own `libonnxruntime.so` in `sherpa_onnx/lib`, and Whisper's Silero
   VAD (`faster_whisper/assets/silero_vad_v6.onnx`) runs on the MIGraphX
   wheel's `CPUExecutionProvider`.

## What would change the answer

A MIGraphX release that fixes the variable-shape failures
(ROCm/AMDMIGraphX#4618) and places the whole Parakeet encoder on the GPU.
Re-test with the same scripts: provider check, then 100 mixed-length
dictations, then latency and PSS against `scripts/benchmark_cpu.py` for
Parakeet INT8. Until then, Whisper on the GPU (MCC-210) is the GPU path on
AMD.
