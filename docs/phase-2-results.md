# Phase 2 results: Gate 2 (MCC-261)

**Decision: open. Recommended: stop here, and don't plan a Rust core.** Ryan
decides after a working day of his own dictation on this build (MCC-261).

Every target is met, with one reading to agree on: the latency target is met
by the time the app needs after the recording ends (58 / 115 ms). Counted from
the hotkey release, the 300 ms release tail comes on top (358 / 415 ms). See
[The release tail](#the-release-tail).

## Targets

Reference machine: Ryzen 5 5600G, RX 9060 XT 16 GB, Mint 27, 2026-12-22.
Default settings, measured in the running app with `scripts/gate1_app.py`, the
way [Gate 1](phase-1-results.md) was. Memory is PSS. "CPU only" is the same app
without a GPU.

| Metric | Target | Gate 1 | Phase 2, GPU | | Phase 2, CPU only |
|---|---|---|---|---|---|
| Recording ended to text, 3.8 s / 15 s clip | ≤ 150 / 250 ms | 54 / 113 ms | 58 / 115 ms | met | 178 / 614 ms |
| Hotkey release to text, tail included | – | 54 / 113 ms (no tail yet) | 358 / 415 ms | see below | 478 / 914 ms |
| Same from the released state, 3.8 s clip | ≤ 300 ms slower | +5 ms | +1 ms | met | +9 ms |
| Host RAM in use, daemon + worker | ≤ 300 MB | 183 MiB | 175 MiB (40 + 135); 204 MiB after the longest clips | met | 1,140 MiB; 1,184 MiB |
| VRAM in use | ≤ 1,000 MiB | 707 MiB | 707 MiB | met | 0 |
| Host RAM after idle release | ≤ 80 MB | 41 MiB | 41 MiB | met | 41 MiB |
| VRAM after idle release | 0 MiB | 0 MiB | 0 MiB | met | 0 |
| CPU time per 15 s dictation | < 0.5 core-s | 0.14 | 0.14 | met | 3.58 |
| Typed WER, personal set | ≤ 3.4% | 3.4% | 3.2% | met | 3.2% |
| 100 mixed-length dictations | 0 failures | 0 of 150 | 0 of 100 | met | 0 of 100 |
| Fresh-install download | ≤ 800 MB | not measured | 771 MB; 782 MB with the system packages a stock Mint 27 lacks | met | the same |

Nothing regressed by more than 10%, apart from the release tail. Two notes:

- **Memory growth** from dictation 10 to 100 was +7.4% (190 → 204 MiB), against
  +5.5% at Gate 1. As then, all of it comes from the first time the worker sees
  the longest clips; the second pass over the set added 0.0%. The end value is
  lower than Gate 1's 211 MiB.
- **Without a GPU** the app needs 1.1 GB of RAM and 25 times the CPU time. It
  was never held to these targets; the numbers are the cost of the fallback.

### The release tail

MCC-247 made the app keep recording for 300 ms after the hotkey is released.
Releasing 100 ms early used to lose the last word in about a third of the
test recordings; with the tail it is about one in seven
([last-words.md](last-words.md)). The app's latency line counts from the
release, so it includes the tail:

| `audio.release_tail_ms` | 3.8 s clip | 15 s clip |
|---|---|---|
| 300 (default) | 358 ms | 415 ms |
| 0 | 57 ms | 108 ms |

**Recommendation:** apply the target to the time after the tail. The tail is
recording time the user asked for, not slowness, and shortening it brings the
clipped words back.

## The whole effort

From the Mint 27 baseline (MCC-224, 2026-12-19) to now. The baseline's default
on this machine was Whisper `large-v3-turbo` on ROCm. Its latency, RAM and CPU
come from the benchmark, so the "now" column does too.

| | Baseline | Now |
|---|---|---|
| Latency, 3.8 s / 15.3 s clip | 395 / 528 ms | 56 / 112 ms |
| Host RAM in use | 1,100 MB | 166 MB |
| VRAM in use | 2,752 MiB | 707 MiB |
| CPU time per dictation | 1.42 / 1.61 core-s | 0.07 / 0.19 core-s |
| Typed WER, personal set | 2.9% | 3.2% |
| Download for GPU dictation | about 3.5 GB (AMD's libraries 1.48 GB, the ROCm wheel 0.28 GB, the model 1.6 GB, Python packages) | 771 MB |
| Disk for AMD's libraries | 4.6 GB | 0 |
| venv, every engine (measured at `3a04346`) | 1,001 MB | 182 MB |
| Lines in `verbal_code/` | 9,917 | 9,735 |
| Lines in the install scripts | 1,830 | 1,673 |
| Engines / inference libraries | 5 / 5 | 1 / 1 |

**What it cost:** Whisper's slightly better accuracy (0.3 points, two words in
600), every language but English, and live typing without a GPU. The line count
fell only a little because live typing, the speech worker, the text fixes and
the last-words work came in while the engines went out; it peaked at 12,958.

## Install and update

- **Fresh install, default answers:** 15 s with a warm pip cache and the model
  in place, `GPU OK`. With the GPU hidden: 11 s, and a transcription on the CPU.
- **Clean Mint 27:** run in a VM for MCC-258, before the engines were removed
  (69 s, one `sudo`, no repository added). It was not repeated on this build.
- **Update from the last Phase 1 version** (`1a89fd1`) in a scratch home folder:
  the venv went from 556 to 182 MB, and the config and dictionary were
  byte-identical afterwards. The app changes the engine in the config at its
  first start. **Not done:** the same on Ryan's own install.

## Is a Rust core worth it?

| | Python daemon today | What a native one could save |
|---|---|---|
| RAM, idle | 40 MiB | at most 40 MiB. The worker's 135 MiB is mostly transcribe.cpp and the Vulkan driver, plus its own Python |
| Start to ready | 0.7 s, of which 0.5 s loads the model | about 0.2 s, once per login |
| Latency | 58 / 115 ms, almost all of it in the engine | nothing measurable |

Packaging failures since Phase 1: none on the reference machine. One was found
on a clean VM and fixed (MCC-258: package lists that had never been refreshed),
and a native build would have needed the same system packages.

The plan's stop condition was "the Python daemon meets every target and
installs cleanly". It does, so four to six weeks of rewriting would buy about
40 MiB. **Stop here.**

## State of the Phase 2 issues

| Issue | State on 2026-12-22 |
|---|---|
| MCC-252, MCC-255 | Merged |
| MCC-253 vocabulary hints | PR #119 open; **not part of the build measured here** |
| MCC-254 live-typing spike | PR #120 open |
| MCC-257 remove ROCm | PR #122, waits for Ryan's confirmation |
| MCC-258, MCC-259, MCC-256 | PRs #123, #124, #125 |
| MCC-260 retire engines | PRs #126 to #131 |

## Setup

```bash
P=~/.local/share/verbal-code/venv/bin/python
$P scripts/gate1_app.py --idle-seconds 15 --set-passes 2
$P scripts/gate1_app.py --idle-seconds 5 --set-passes 1 --tail-ms 0
$P scripts/gate1_app.py --idle-seconds 15 --set-passes 2 --device cpu
W="--wav /var/tmp/vc-bench/jfk.wav --wav /var/tmp/vc-bench/dictation.wav"
$P scripts/benchmark_cpu.py $W --device vulkan,cpu --markdown      # README tables
$P scripts/benchmark_cpu.py --set-dir ~/.local/share/verbal-code-dictation-set \
  --device vulkan,cpu --idle-gap 0 --markdown
```

The timed clips had 5 runs each; the values are medians. "Recording ended to
text" is the app's `dictation_latency_ms=` less the 300 ms tail.
