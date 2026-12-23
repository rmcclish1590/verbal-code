# Verbal Code

Real-time speech-to-text dictation for Linux. Hold a hotkey, speak, and your words appear in whatever window is focused — terminal, browser, Slack, email, anywhere.

## How It Works

```
Hold Super+Alt+Space → Speak → Release → Text appears in focused window
```

Verbal Code runs as a lightweight daemon with a system tray icon. When you hold the hotkey:

1. **Red mic icon** — recording your voice
2. **Yellow icon** — processing final transcription
3. **Gray icon** — idle, ready for next dictation

The final text is injected directly into the focused input field using `xdotool`, so it works in any application that accepts keyboard input.

## Quick Start

```bash
sudo apt install git      # Linux Mint doesn't ship it
git clone <this-repo> verbal-code
cd verbal-code
chmod +x install.sh
./install.sh
```

### Supported platforms

Linux Mint 27 (Cinnamon, Python 3.14), on X11. Wayland is set up as in
[Wayland](#wayland), but not yet checked end to end. On any other release the
installer says it isn't supported and asks before it continues
(`VERBAL_CODE_ANY_RELEASE=1` answers yes); it needs Python 3.14 either way.
CI runs the test suite on Ubuntu 26.04, which Mint 27 is built on.

The last version for Mint 22 is commit `5938b90`.

The installer handles everything: system packages, Python venv, the parakeet, sherpa and whisper engines plus any optional extras (moonshine, vosk), config file creation, and downloading the speech model so the first dictation doesn't wait on it. To upgrade later, use `./update.sh` (see [Updating](#updating)).

The installer's model menu defaults to **Parakeet TDT 0.6B v2 on the GPU**
when it finds a usable Vulkan GPU (English; ~730 MB download, ~180 MB of RAM
and ~0.7 GB of VRAM; see [GPU acceleration](#gpu-acceleration)), and to the
same model on the CPU (~660 MB) otherwise. An install without a terminal
takes the same defaults. The
alternatives are Parakeet v3 (English + 24 European
languages, ~670 MB), Parakeet TDT-CTC 110M (English, ~140 MB, for slower
CPUs), any other installed engine's model, keeping the current selection, or
skipping the download until the app's first start. The choice is saved to
your config; a model already in the cache isn't downloaded again. On a re-run
the default keeps your current model. The same steps are available as
commands:

```bash
verbal-code --list-models                     # selectable models, "ENGINE MODEL" per line
verbal-code --set-model parakeet nemo-parakeet-tdt_ctc-110m
verbal-code --download-model                  # fetch the configured model if missing
```

Then run:

```bash
verbal-code
```

### Updating

```bash
./update.sh               # build this checkout and deploy it over the install
./update.sh --pull        # fast-forward to the latest upstream code first
./update.sh --dry-run     # show what would change, change nothing
./update.sh --no-restart  # don't start Verbal Code again afterwards
```

Use `update.sh` to upgrade an existing install, `install.sh` for a first
install or to change the optional engines, and `uninstall.sh` to remove
the app. The update builds the code and stops a running Verbal Code, then
replaces only the application files: the venv's packages, the launcher,
the desktop entry and the icon. Then it restarts the app. Your config,
saved hotkeys and model, dictionary, logs and downloaded models are never
touched, except for the engine move below if you accept it; the script checksums them before and after and confirms they're
unchanged. Optional engines you already installed (moonshine, vosk) are
kept. If the build fails, nothing changes. If the deploy fails or is
interrupted, the script restores the previous version from a temporary
backup. The summary shows the old and new version and commit. It also
lists any options in the repo's `config.yaml` that your config doesn't set
yet (their defaults apply; your config is never rewritten for them).

#### Moving to Parakeet on the GPU

If your config selects Whisper, Parakeet on the CPU or sherpa and the machine
has a usable Vulkan GPU, an update run in a terminal offers once to move you
to Parakeet on the GPU (`stt.engine: transcribe_cpp`), with the measured
difference. On a yes it downloads and checks the model (730 MB) first, then
changes the engine in your config. Every other setting and comment stays, and
a comment above the changed line records the old engine, model and date. If
the download fails, the config isn't changed.

Your answer is remembered. To be asked again, run `verbal-code
--migrate-engine`. To go back, choose the old model in the tray's Model menu.
Without a terminal, the update only prints that the move is available. With
live typing on (`stt.streaming_enabled: true`) it stays on, and the model that
types live is downloaded instead (see [Live typing](#live-typing)).

### After upgrading Linux Mint

A major upgrade (such as Mint 22 → 27) replaces the system Python, and the app
stops with "Verbal Code can't start: it was installed for Python …". Run
`./update.sh` in the checkout you installed from. It rebuilds the app for the
new Python and keeps your config, dictionary, optional engines and downloaded
models.

To uninstall:

```bash
./uninstall.sh                             # asks: keep or delete your dictionary
./uninstall.sh --force                     # no questions; keeps the dictionary
./uninstall.sh --force --purge-dictionary  # no questions; deletes it too
```

The uninstaller removes the app, venv, config and downloaded models. Your
dictionary (`~/.config/verbal-code/dictionary.json`, or your
`dictionary.path`) is the one thing it keeps by default, because it can't
be regenerated. Run in a terminal, it shows the dictionary's entry count
and asks whether to keep it. Enter keeps it. Deleting it has to be
confirmed by typing `delete`, because it can't be undone. `--keep-dictionary`
and `--purge-dictionary` (or `--purge`) answer that question up front.
Without a terminal, for example in a script, uninstall needs `--force`;
the dictionary is then kept unless you pass `--purge-dictionary`. Either
way, the summary says whether the dictionary was kept or deleted, and its
path.

Reinstalling picks a kept dictionary up automatically. The installer
reports its path, entry count and last-modified date before it changes
anything, and never overwrites or resets it. If the file can't be read,
the installer says so, leaves it as it is and finishes the install. Verbal
Code then runs without the dictionary until you fix or delete the file.

## Configuration

Config lives at `~/.config/verbal-code/config.yaml`. Key settings:

### Hotkey

```yaml
hotkey:
  modifiers: ["super", "alt"]
  key: "space"
```

Any combination of `ctrl`, `alt`, `shift`, `super` plus a trigger key. Special keys like `space`, `tab`, `enter` are supported. Modifier-only combos work too — set `key` to a modifier name (e.g. `modifiers: ["alt", "ctrl"]`, `key: "super"` for Alt+Ctrl+Super); in the hotkey dialog, hold the modifiers and release to capture such a combo.

`mode` selects how the hotkey behaves: `"hold"` (default) is push-to-talk — recording lasts while the chord is held; `"toggle"` starts recording on one press and stops on the next, so long dictations don't require holding the chord.

### STT Engine

```yaml
stt:
  engine: "parakeet"   # or "sherpa", "whisper", "moonshine", "vosk", "transcribe_cpp"
  streaming_enabled: false  # type while you speak (see Live typing below)
  cpu_threads: 6       # optional; default = one per physical CPU core
  whisper:
    model: "distil-small.en" # see table below
    device: "auto"           # auto|cpu|cuda — "cuda" is an NVIDIA GPU
    compute_type: "auto"     # auto = float16 on GPU, int8 on CPU
    device_index: 0          # which GPU, when there are several
    language: "en"
    beam_size: 2          # 2 = fast; 5 = slightly more accurate, ~2x slower on CPU
    batch_size: 8            # parallel-decode batch for the batched pipeline
    initial_prompt: ""       # vocabulary hint, e.g. names/jargon to spell
  parakeet:
    model: "nemo-parakeet-tdt-0.6b-v2"  # or "nemo-parakeet-tdt-0.6b-v3" (multilingual),
                                        # "nemo-parakeet-tdt_ctc-110m" (small, fast)
    quantization: "int8"     # "" = full-precision model
  sherpa:
    model: "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06"
    # or "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25"
  moonshine:
    model: "moonshine/base"  # or "moonshine/tiny"
  vosk:
    model_name: "vosk-model-small-en-us-0.15"
  transcribe_cpp:
    model: "parakeet-tdt-0.6b-v2"  # Parakeet on a Vulkan GPU
    n_threads: 2             # CPU threads per transcription (1-64)
    device: "auto"           # auto|cpu: cpu = the same model on the CPU
    gpu_required: false      # true = an error instead of the CPU fallback
```

#### Live typing

`streaming_enabled: true` types while you speak. It is off by default, because
it transcribes the whole time you are recording.

- **transcribe_cpp** (recommended) types on the GPU, word by word, without
  waiting for a pause. It loads another model for this, Parakeet Unified EN
  0.6B, whatever `transcribe_cpp.model` says: the default Parakeet can't
  stream. The 731 MB file is downloaded once. It is under the
  [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/),
  not CC-BY-4.0.
- **sherpa** and **vosk** type each utterance after a pause, on the CPU.
- **parakeet**, **whisper** and **moonshine** can't, so the setting has no
  effect there.

With transcribe_cpp the finished text is the same as if the dictation had been
processed in one piece: commands, dictionary terms and addresses work, also
when the engine hears them in parts. Text that is typed is never changed, so
the last word or two wait until the next words show that they won't change.
A few things wait longer: "new" (it could become "new line"), a row of digits,
the start of a dictionary term, and everything between "begin address" and
"finish address".

Measured on an RX 9060 XT and a Ryzen 5 5600G, for a 15 s dictation:

| | Live typing | Batch |
|---|---|---|
| Words wrong, as typed, personal set | 4.0% | 3.2% |
| Spoken word to text on screen, median / worst | 1.2 / 1.9 s | on release |
| of which the engine | 0.9 / 1.4 s | – |
| Last text ready after the stream ends | 45–55 ms | 110 ms |
| CPU time | 1.1 s (0.9 s worker, 0.2 s app) | 0.14 s |
| GPU busy | 680 ms | 33 ms |
| VRAM | 738 MiB | 707 MiB |

If the GPU fails during a live dictation, what was typed stays, and the rest is
transcribed on the CPU after you release the hotkey.

**Hold mode and Wayland.** Typing while you hold the hotkey needs X11, where the
app can tell its own keystrokes from yours. On Wayland, set `hotkey.mode:
"toggle"` to see text while you speak; in hold mode it is typed on release.

**Whisper models** (accuracy vs speed):

- **whisper** — batched single-pass on release; widest model choice.
- **parakeet** (default without a Vulkan GPU) — NVIDIA Parakeet TDT (INT8, onnxruntime): faster and more
  accurate than Whisper's distil models on CPU, with punctuation and
  capitalisation. Batch on release; recordings over 25s are split at pauses.
  The installer downloads it from Hugging Face (~660 MB; the 110M model is
  ~140 MB).
- **sherpa** — sherpa-onnx streaming transducers for live dictation with
  `streaming_enabled: true`: punctuated, capitalised text appears after each
  pause. Models are downloaded from the sherpa-onnx GitHub releases and
  verified against a pinned SHA-256 before use. sherpa runs on the CPU only. When memory matters,
  use the Kroko model: at ~180 MB of RAM in use it is the lightest engine.
- **moonshine** — fast English-only ASR on onnxruntime (no torch). Lowest
  latency on weak CPUs; great for short dictation. `base` ≈ Whisper-base
  accuracy, `tiny` is faster. Optional: pick it in the installer.
- **vosk** — lightweight streaming recognizer; lowest resource use, lower
  accuracy. Optional: pick it in the installer.
- **transcribe_cpp** — Parakeet TDT 0.6B v2 (Q8_0 GGUF) on the GPU through
  Vulkan, with [transcribe.cpp](https://pypi.org/project/transcribe-cpp/).
  The same model as the parakeet engine, about four times faster and with a
  seventh of the RAM (see [GPU acceleration](#gpu-acceleration)). Batch on
  release, or [live typing](#live-typing). Needs a Vulkan GPU driver (Mesa's RADV on AMD). When the GPU
  can't be used (no device, a failed load, a failure in the middle of a
  dictation), it runs the same model file on the CPU (165 / 617 ms for a
  3.8 / 15 s dictation, 1.1 GB of RAM, the same accuracy), retries the dictation there so no text is lost, shows
  one notification with the reason, and tries the GPU again after later
  dictations. The tray then says "on CPU". `gpu_required: true` turns the
  fallback into an error instead, as for Whisper. With a Vulkan GPU it is the default
  and installs its two wheels by pinned SHA-256; the 730 MB model file is
  downloaded into `~/.cache/verbal-code/gguf/` and checked (size and
  SHA-256) before its first load.

With whisper, transcription runs as a single batched pass on release via faster-whisper's
`BatchedInferencePipeline`, which segments the audio with Silero VAD and decodes
segments in parallel — several times faster than a sequential pass on multi-segment
audio. `condition_on_previous_text` is disabled to avoid repetition/hallucination
loops on short dictations.

**Recommended presets.** The installer picks the first one when it finds a
usable Vulkan GPU, and the second one otherwise.

```yaml
# GPU: ~180 MB of RAM and ~0.7 GB of VRAM, released when idle.
stt:
  engine: "transcribe_cpp"
  transcribe_cpp:
    model: "parakeet-tdt-0.6b-v2"
```

```yaml
# Push-to-talk on the CPU: text arrives in one batch on hotkey release.
stt:
  engine: "parakeet"
  streaming_enabled: false
  parakeet:
    model: "nemo-parakeet-tdt-0.6b-v2"
```

```yaml
# Live typing on the GPU: words appear while you speak.
stt:
  engine: "transcribe_cpp"
  streaming_enabled: true
```

```yaml
# Live typing on the CPU: each utterance is typed as soon as you pause.
stt:
  engine: "sherpa"
  streaming_enabled: true
  sherpa:
    model: "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25"
```

transcribe_cpp uses the GPU through Vulkan, and Whisper can use an NVIDIA GPU.
The parakeet, sherpa, Moonshine and Vosk engines always run on the CPU and in
system RAM. The tray's Model menu marks every model
"(GPU)" or "(CPU)" to match. If you have a Vulkan GPU but an engine running on
the CPU, `verbal-code --doctor` ends with the command to switch, and the tray
says so once (it never changes your config by itself). An existing install
keeps its engine across `./update.sh`.

`stt.cpu_threads` (1–256) sets the inference threads for parakeet, sherpa, and
whisper; leave it unset to use one thread per physical CPU core.

**Memory tuning** (MCC-211). Measured on a Ryzen 5 5600G with an RX 9060 XT,
host PSS in use after a dictation, latency for 3.8 s / 15.4 s clips:

| Setting | Parakeet (CPU) | sherpa Kroko (CPU) | Default |
|---|---|---|---|
| Before MCC-211 | 1371 MB, 186/489 ms | 181 MB, 67/74 ms | — |
| glibc mmap threshold pinned at 128 KiB | **946 MB**, 173/466 ms | 179 MB | **on** (exported `MALLOC_MMAP_THRESHOLD_` wins) |
| `stt.onnx.cpu_mem_arena: false` | 959 MB, 207/520 ms | — | off: +15% latency |
| `stt.onnx.mem_pattern: false` | 1234 MB, 178/463 ms | — | off: only −9% |
| `MALLOC_ARENA_MAX=2` | 1378 MB, 176/456 ms | 181 MB | not set: no benefit |

The pinned mmap threshold stops glibc from moving large buffers into the
heap, where freed model memory gets stuck. Whisper on an NVIDIA GPU uses 2 CPU
threads unless `stt.cpu_threads` is set.
`verbal-code --doctor` prints the effective `MALLOC_ARENA_MAX` and
`MALLOC_MMAP_THRESHOLD_`. Each engine's library is
imported only when that engine is selected.

**Idle release.** `stt.release_after_idle_seconds` unloads the model after
that many seconds without a dictation, for every engine. The default,
`"auto"`, means 60 s for transcribe_cpp and never for the other engines
(MCC-236), whose reload takes 1.5–2.1 s. A number, `null` or `0` in your
config always wins, so an existing config that says `null` keeps the model
loaded. The memory goes back to the system and, on the GPU, to other apps
such as Ollama. The tray's status line then says "released (reloads when you
dictate)". The next hotkey press starts the reload at once, while you speak,
and no audio is lost: a live-streaming engine buffers it until the
recognizer is ready. Measured on a Ryzen 5 5600G with an RX 9060 XT:

| Engine / model | In use | Released | Reload to first text |
|---|---|---|---|
| Parakeet `nemo-parakeet-tdt-0.6b-v2` (CPU) | 1182 MB RAM | 82 MB RAM | 1.5 s |
| sherpa Kroko (CPU) | 181 MB RAM | 52 MB RAM | 2.1 s |
| transcribe_cpp `parakeet-tdt-0.6b-v2` (Vulkan, MCC-236) | 51 + 126 MB RAM, 705 MiB VRAM (app + worker) | **50 MB RAM, 0 MiB VRAM** | 0.35 s (0.58 s cold) |

The transcribe_cpp row was measured on the running app, tray included,
across the app and its worker process. The release ends the worker, so the
GPU gets every byte back. The reload times are Gate 0's: a fresh worker
with the model file in the page cache, and with it cold.

**Shader warm-up** (MCC-238). The GPU compiles a pipeline the first time
it runs each kind of work, and Mesa keeps the result in its shared on-disk
cache (`~/.cache/mesa_shader_cache_db` and `mesa_shader_cache`). A Mesa
update empties it.
`install.sh` and `update.sh` therefore run one warm-up as a step: noise of
1 to 25 s through the transcribe_cpp model, about 1 s in total. The step is
skipped with a note when there is no Vulkan GPU or the model isn't
downloaded, and it never fails the install. It records the Mesa version in
the installed-version stamp. On start, the app compares that with the
running Mesa and, after an update, warms again in the background. Measured
with `scripts/benchmark_cpu.py --empty-shader-cache` (a new, empty cache,
as after a Mesa update), first dictation after load, RX 9060 XT:

| | 3.8 s clip | 15 s clip |
|---|---|---|
| Mesa updated, no warm-up | 157 ms | 248 ms |
| Mesa updated, warmed (`--warm-shaders`) | 62 ms | 110 ms |
| New process, warm cache (as after a reboot) | 56 ms | 101 ms |
| Later dictations | 50 ms | 98 ms |

The targets are 150 and 250 ms. `uninstall.sh` leaves Mesa's caches in
place, because other programs use them.

The reload hides behind your speech (MCC-237).
`scripts/benchmark_cpu.py --from-released` unloads the model, starts the
reload, plays the clip in real time, then transcribes. It reports the time
from the end of speech to text against a warm run. For transcribe_cpp, 5
runs each: 56 against 52 ms on the 3.8 s clip (+4 ms), and 129 against
123 ms on a 21 s dictation (+6 ms). The budget is 300 ms. A dictation
shorter than the reload waits for it and keeps all of its audio. A reload
that fails falls back to Parakeet on the CPU, which transcribes that
dictation.

`600` (10 minutes) suits dictating in bursts. Every unload (idle release or
model switch) also hands freed heap back to the system with glibc's
`malloc_trim`.

**Whisper models** (accuracy vs speed). For English the `.en` / `distil` variants
are more accurate than the multilingual models at the same size:

| Model             | Size   | Speed   | Accuracy | Best for                     |
|-------------------|--------|---------|----------|------------------------------|
| tiny.en           | ~75MB  | Fastest | Fair     | Quick notes, weak CPUs       |
| base.en           | ~140MB | Fast    | Good     | General use                  |
| distil-small.en   | ~330MB | Medium  | Better   | Default — balanced on CPU    |
| small.en          | ~460MB | Medium  | Better+  | Emails, messages             |
| distil-medium.en  | ~790MB | Slower  | Better+  | More accuracy on CPU         |
| distil-large-v3.5 | ~1.5GB | Slow    | Great    | Best Whisper accuracy on CPU |
| large-v3-turbo    | ~1.6GB | Slow    | Great    | An NVIDIA GPU, or patience   |

Whisper runs one CTranslate2 thread per physical CPU core (6 on a Ryzen 5
5600G) instead of CTranslate2's default of 4. With an NVIDIA GPU it runs
there instead; see [GPU acceleration](#gpu-acceleration).

## GPU acceleration

The transcribe_cpp engine runs Parakeet on any GPU with a Vulkan driver: AMD,
NVIDIA or Intel. It is what `./install.sh` sets up and selects when it finds
such a GPU. Whisper can use an NVIDIA GPU, and nothing else: on an AMD GPU it
runs on the CPU (see [below](#whisper-on-the-gpu)). The parakeet (onnx),
sherpa-onnx, Moonshine and Vosk engines run on the CPU. Without a usable GPU
everything works on the CPU.

**Parakeet on Vulkan** (`stt.engine: transcribe_cpp`, MCC-231). Measured
with `scripts/benchmark_cpu.py --markdown` on the reference machine (Ryzen 5
5600G, RX 9060 XT, Mint 27) on 2026-12-20 (MCC-243), 3.8 s / 15.3 s clips
([Benchmarking](#benchmarking) explains the columns):

| Engine / model | Device | Load s | Latency ms | CPU s | GPU ms | Peak PSS | Idle PSS | Used PSS | Used VRAM | Peak VRAM | WER |
|---|---|---|---|---|---|---|---|---|---|---|---|
| transcribe_cpp `parakeet-tdt-0.6b-v2` | vulkan | 0.5 | 52 / 110 | 0.07 / 0.18 | 20 / 33 | 176 | 158 | 176 | 707 | 770 | 0% / 0% |
| parakeet `nemo-parakeet-tdt-0.6b-v2` | cpu | 2.1 | 185 / 458 | 1.55 / 3.43 | 0 / 0 | 954 | 744 | 952 | 0 | 0 | 0% / 0% |

On the personal dictation set (`--set-dir`, 50 recordings of one speaker):

| Engine / model | Device | Raw WER | Typed WER | Typed wrong |
|---|---|---|---|---|
| transcribe_cpp `parakeet-tdt-0.6b-v2` | vulkan | 7.0% | 3.2% | 14 of 50 |
| parakeet `nemo-parakeet-tdt-0.6b-v2` | cpu | 6.6% | 4.7% | 15 of 50 |

Measured inside the running app, with the speech worker, idle release and
reload while speaking, it types in 54 / 113 ms and holds 183 MiB of RAM
(daemon and worker) and 707 MiB of VRAM; after idle release, 41 MiB and no
VRAM. See [docs/phase-1-results.md](docs/phase-1-results.md) for Gate 1
(MCC-243) and [docs/transcribe-cpp-vulkan-spike.md](docs/transcribe-cpp-vulkan-spike.md)
for Gate 0 (MCC-227…229).

The installer chooses the Vulkan device and records its UUID in
`~/.local/share/verbal-code/installed-version` as `vulkan_device=`. It
picks a discrete GPU before integrated graphics, and never the CPU or
Mesa's llvmpipe software renderer. The engine then opens exactly that
device, so a second card or a driver update can't move dictation
elsewhere. If the device is gone, the load fails with "Vulkan device <uuid>
not found". `./update.sh` re-detects the device. `verbal-code --doctor`
lists the Vulkan devices, the one in use (description, UUID, PCI address)
and the Mesa version. The installer also checks for the Vulkan loader and
Mesa's drivers (`libvulkan1`, `mesa-vulkan-drivers`): when one is missing it
prints the `sudo apt install` command and offers the engine on the CPU
fallback only, until the package is installed.

Known driver bugs are worked around automatically (MCC-234). A table in
`verbal_code/vulkan_workarounds.py` lists ggml settings by GPU (PCI IDs) and
Mesa version range, for example `GGML_VK_DISABLE_COOPMAT=1` for a card
that returns empty text. Matching entries are set before the library
loads, and a variable you export yourself always wins. The table is empty
today: the RX 9060 XT on Mesa 26.2.4 needs nothing. `verbal-code --doctor`
lists every `GGML_*` setting in effect and where it came from. Mesa prints
"radv is not a conformant Vulkan implementation" for GFX12 cards; that is
informational and harmless.

**Requirements:** x86_64, a Vulkan driver, and the two packages above. The
installer never installs a GPU driver.

**Checking it.** `verbal-code --doctor` lists the Vulkan devices, the driver,
the model files, your running app's memory (RSS, PSS and VRAM, the app and its
speech worker apart) and the device Whisper would use. It ends with a verdict:
`GPU OK`, `CPU (…)` with the reason, or `CPU (GPU problem: …, fix: …)`. It exits
1 when the selected engine should use the GPU and can't. It prints "not
running" when the app isn't started and "unknown" for any figure it can't
read. Watch `amdgpu_top` or `nvidia-smi` during a dictation to see the GPU
work.

### Whisper on the GPU

Whisper runs on CTranslate2, from PyPI. That build uses the CPU or an NVIDIA
GPU. For an NVIDIA GPU it needs the driver (`nvidia-smi` works) and the CUDA 12
cuBLAS and cuDNN 9 libraries, either system-wide or as the
`nvidia-cublas-cu12` / `nvidia-cudnn-cu12` pip packages (see
[faster-whisper's GPU notes](https://github.com/SYSTRAN/faster-whisper#gpu)).

**On an AMD GPU, Whisper runs on the CPU** (MCC-257). With `device: "auto"` the
app says so once per start and names Parakeet on Vulkan as the engine that uses
the GPU; `device: "cpu"` silences that. `./update.sh` removes what earlier
versions installed to run Whisper on AMD GPUs, and prints the space it freed.
Whisper's models stay selectable in the tray and the installer.

**Config.** `auto` (the default) uses an NVIDIA GPU when there is a usable one
and the CPU otherwise. `cuda` insists on the GPU: if it can't be used, Whisper
still falls back to CPU so dictation works, but it logs an error. **To never
run on the CPU,** set `gpu_required: true` (with `device` `auto` or `cuda`): a
GPU problem then loads no CPU model at all, the tray goes to the error state
with the reason, and the next dictation tries the GPU again.
`compute_type: auto` picks float16 on GPU (fastest) and int8 on CPU; an
explicit value is always used as given. `device_index` picks a GPU when there
are several. **To force the CPU,** set `device: "cpu"`.

**When something goes wrong** Whisper falls back to CPU, logs one line
saying why, and shows one tray notification naming the cause, under
`device: auto` too (MCC-206). A machine with no GPU at all stays silent.
The causes: the GPU failed to load or warm up, it ran out of memory during
a dictation (that dictation is retried on CPU, then the session stays on
CPU), or not enough VRAM is free. The tray menu's status line always shows
where the model runs ("on GPU" or "on CPU"). When the cause was too little
free VRAM, Whisper re-checks after each dictation and moves back to the GPU
once there is room ("Whisper is back on the GPU"). There's no need to restart.
If the GPU then fails to load with the VRAM free, Whisper stays on CPU until
the model next reloads (a model switch or a restart). Any other cause keeps the
session on CPU.

- *Not enough free GPU memory:* another GPU app is holding VRAM, often
  Ollama, which keeps models loaded for a while. Free it with
  `ollama stop <model>`, or set a shorter `OLLAMA_KEEP_ALIVE`.
- *Garbage output or memory faults:* export another CTranslate2 allocator,
  `CT2_CUDA_ALLOCATOR=cuda_malloc_async` or `cub_caching`.
- *Several GPUs:* `stt.whisper.device_index` or `CUDA_VISIBLE_DEVICES` chooses
  which one.

### Audio

```yaml
audio:
  sample_rate: 16000   # must stay 16000 for the whisper engine
  channels: 1
  chunk_size: 1024
  device: null         # null = default mic, or device index
  release_tail_ms: 300 # keep recording this long after the release (0-2000)
```

The whisper engine requires 16 kHz input (faster-whisper does not resample raw
audio); the app refuses to start with another rate. Vosk accepts other rates.

`release_tail_ms` keeps the microphone recording for a moment after you
release the hotkey (or press it again in toggle mode). Most people let go
while they are still saying the last word. The audio also reaches the app
about 100 ms after it is spoken, so stopping at the release cut the last word
short (MCC-247). The tray shows "processing" at the release. The tail adds
its length to every dictation's latency, 300 ms by default. Pressing the
hotkey again during the tail ends it early, and the first dictation keeps
what was recorded up to that press. A dictation stopped by `max_seconds`
gets no tail. `0` stops recording at the release, as before. With the 300 ms
tail, a release 100 ms before the end of the last word keeps that word in
83–88% of the recordings in the last-words set, up from 61–68%
([docs/last-words.md](docs/last-words.md)).

### Text Injection

```yaml
injection:
  method: "auto"           # auto|xdotool|clipboard|ydotool
  delay_ms: 0              # delay between keystrokes, in ms PER CHARACTER
  clipboard_threshold: 100 # auto only: paste texts this long instead of typing
  multiline: "paste"       # auto only: paste texts with line breaks inside ("type" to type them)
  punctuation_commands: true # "period", "new line", "bullet point", ...
  bullet_marker: "-"       # what "bullet point" types: "-", "•" or "*"
```

`delay_ms` is the pause between each simulated keystroke, not a one-time delay —
at 50 a 200-character dictation takes 10 seconds to appear. Leave it at 0 unless
an application drops characters.

With `method: auto`, short dictations are typed (feels natural, no clipboard
touch) while dictations of `clipboard_threshold` characters or more are pasted
via the clipboard, landing instantly regardless of length. Set it to `0` to
always type; an explicit `method` disables the automatic switch entirely.

A dictation with line breaks inside it ("new line", "bullet point") is pasted
too, however short (MCC-251). A typed line break is the Enter key: Slack,
Claude and other chat apps would send the message at the first one, and
editors that continue lists would add a second bullet to every line. Pasted,
it arrives as one block, and the clipboard is restored as for long dictations.

- A line break only at the very end ("hello new line") is typed as the Return
  key, so a dictated terminal command still runs. In a chat app it sends the
  message.
- The paste is Ctrl+V, which many terminals don't take as paste. If you
  dictate several lines into one, set `multiline: "type"`.
- `clipboard_threshold: 0` types line breaks as well, and so do Wayland
  sessions, where ydotool types everything.

`punctuation_commands` (default on) turns spoken commands into punctuation and
formatting: "period" / "full stop", "comma", "question mark", "exclamation
mark", "colon", "semicolon", "ellipsis", "new line", "new paragraph", and
"bullet point".
Sentence starts are capitalised automatically — "hello period how are you"
becomes `Hello. How are you`. Engines that punctuate on their own often write
marks around the command word as well (`code base, comma, run a test`); the
command types its own single mark in their place, and a line break takes none
(MCC-245). Set it to `false` to type such words literally.

"bullet point" starts a new line with `bullet_marker` and a space (MCC-250).
"here is the plan bullet point buy milk bullet point call Sam" types:

```
Here is the plan
- Buy milk
- Call Sam
```

Each item starts with a capital, and the period an engine writes at the end of
an item is dropped; a question or exclamation mark stays, and so does a period
you say. "new line" or "new paragraph" ends the list. At the very start of a
dictation the marker is typed where the cursor is, without a line break.
"bullet points" and "bullet" alone are ordinary words. Quote the marker in the
config file, because a bare `*` or `-` means something else in YAML.

### Voice Activity Detection

```yaml
vad:
  trim_silence: true       # trim leading/trailing silence before transcription
  trim_threshold_db: -40.0 # frames quieter than this (dBFS) count as silence
```

Before batch transcription, leading and trailing silence is trimmed with a
lightweight energy-based detector (no extra dependencies). Whisper additionally
segments speech internally with faster-whisper's built-in Silero VAD; the trim
mainly helps Vosk and Moonshine, which otherwise receive the raw capture. A
recording with no frame louder than `trim_threshold_db` skips transcription
entirely, and the start is cut 150 ms before the first such frame. Raise the
threshold towards `-30` in noisy environments, or lower it towards `-50` if
quiet speech at the start gets clipped.

The end is trimmed more gently, because voices fade at the end of a sentence
(MCC-248). The app measures the recording's own noise floor. It keeps 500 ms
after the last frame that is 10 dB above that floor (never a stricter rule
than `trim_threshold_db`), and always at least 1 s after the last frame above
the threshold. In a quiet room, last words spoken at -45 dBFS are kept; the
fixed -40 dBFS cut used to delete them. A key held over 10 s of silence is
still cut to about a second past the speech. On the last-words set, quiet
last words now reach the text in 78–85% of the recordings instead of 10–15%
([docs/last-words.md](docs/last-words.md)).

### Dictionary

```yaml
dictionary:
  enabled: true
  fuzzy_threshold: 0.82  # 0-1; lower catches more mishearings, higher is stricter
  path: null             # defaults to ~/.config/verbal-code/dictionary.json
```

A persisted list of custom terms — names, jargon, acronyms — that corrects
transcription output before injection. Known misheard variants are replaced
exactly; anything close enough (via fuzzy matching) is corrected too, so you
don't have to anticipate every way a term gets mangled. Corrections happen
before punctuation commands and capitalization. Empty until you add terms
(no behavior change out of the box).

Manage entries from the tray menu (**Dictionary...**): search, add, edit,
enable/disable, and delete terms. Auto-learned entries (none exist yet —
that's future work) would show a ✨ marker.

Mark a term as a **domain or address term** (`liatrio`, `mcclish`) to help
with addresses. The dictionary runs before address conversion, so it can
repair a domain the model split into several words before an `@` is
written. Give the entry the split as a variant ("lee at treo"), and "ryan
at lee at treo dot com" becomes `ryan@liatrio.com` rather than a sentence
with two `@`s. Next to an address, address terms are tried first, also
match with the spaces taken out ("lia trio"), and are typed lowercase and
unspaced. Elsewhere they behave like any other term.

When you spell a name inside an address, it is added as a disabled
candidate marked 🔤 *spelled*. Tick **Enabled** to keep it, and you won't
have to spell it again. Set `address.suggest_spelled_terms: false` to stop
this.

### Email Addresses and URLs

```yaml
address:
  enabled: true
  explicit: true
  begin_phrases: ["begin address"]
  end_phrases: ["finish address", "end address"]
  inferred: true
  extra_tlds: []          # more TLDs for inferred mode, e.g. ["rs"]
  suggest_spelled_terms: true  # offer spelled names as dictionary candidates
```

Spoken addresses are typed in written form:

| You say | Typed |
|---|---|
| ryan at example dot com | `ryan@example.com` |
| jane dot doe at example dot co dot uk | `jane.doe@example.co.uk` |
| www dot example dot com | `www.example.com` |
| github dot com slash anthropics | `github.com/anthropics` |
| https colon slash slash localhost colon eight zero eight zero | `https://localhost:8080` |

There are two ways to mark an address:

- **Explicit:** say **"begin address"**, the address, then **"finish address"**.
  Only the words in between are converted. Address mode always ends with the
  dictation, so the end phrase is optional. Inside an explicit span, "period"
  and "point" also mean `.`, and any TLD of up to six letters is accepted.
- **Inferred:** addresses in ordinary dictation are recognised too. To keep
  prose intact, a match must end in a known TLD or start with a protocol.
  Only "dot" joins the parts, punctuation ends a match, and common words are
  never treated as part of an address. So "look at google dot com" becomes
  `look at google.com`, not `look@google.com`. Set `inferred: false` to keep
  only explicit mode.

Names a model can't spell can be spelled out inside an address, letter by
letter ("r y a n at example dot com") or with the phonetic alphabet ("romeo
yankee alpha november"). "b as in bravo" pins down a letter that is easy to
mishear, and "capital r" types an uppercase `R` for case-sensitive URL paths
(hosts are always lowercase). Spoken digits join the run: "k two f s a" is
`k2fsa`. A single phonetic word on its own, such as "victor at example dot
com", is read as a name, not a letter. Spelling only applies inside an
address, so prose such as "plan b at noon" is untouched.

A span that doesn't form a valid address is typed as spoken, and the log
records that this happened (by length only). Addresses are lowercased and
never capitalised at the start of a sentence. Address conversion runs after
the dictionary and before punctuation commands, so "colon" inside a URL
becomes part of the URL rather than punctuation.

### System Tray

```yaml
tray:
  enabled: true
  notifications: true
```

The tray menu shows the current status and active engine/model. The **Model**
submenu switches between the models of every installed engine on the fly — the
new model loads in the background and the choice is saved to the config file.

A switch never holds two models when they wouldn't both fit (MCC-209). The
app checks free VRAM (for a GPU model) and `MemAvailable` (for its RAM)
first. If both fit, the new model loads beside the current one, which keeps
working until the swap. If not, the current model is unloaded first, and
it is reloaded if the new one fails to load or a dictation starts during
the switch. That dictation waits and then finishes on the model it started
with. Measured on an RX 9060 XT with only 2.2 GB of VRAM free, switching
`large-v3-turbo` → `distil-large-v3.5` peaked at 2750 MiB of VRAM, one
model's worth; with room for both it peaks at 4725 MiB.

Each Model entry shows what that model costs to run, for example
`parakeet: nemo-parakeet-tdt-0.6b-v2 · ~1.3 GB RAM (CPU)`. GPU models show
RAM and VRAM.

**transcribe_cpp** (MCC-241) needs ~160 MB of RAM and ~1.1 GB of free VRAM:
the 910 MiB it peaks at on a 30 s dictation (707 MiB in use, MCC-243) plus
a 128 MiB margin, measured on an RX 9060 XT. Longer dictations are cut at
quiet points into pieces of at most 30 s. It checks free VRAM on its card before it loads. With too
little free, for example while Ollama holds a model, it uses Parakeet on
the CPU, and the notification names how much was free and how much it
needs. It tries the GPU again after each dictation until there is room,
and when free VRAM can't be read the load goes ahead. A switch to or from
it always unloads the current model first. Twenty switches between it and
Parakeet on the CPU (`scripts/benchmark_cpu.py --wav clip.wav
--switch-soak 20`) moved host PSS from 138 to 140 MB (+1.6%), and VRAM went
back to where it started.

### Logging

```yaml
logging:
  level: "INFO"        # DEBUG|INFO|WARNING|ERROR
  file: null           # or path to log file
  log_transcripts: false
```

See the **Logging** section below for setup, the latency log, and the
**Logging...** window.

## Logging

### What gets logged

Verbal Code logs startup, model loads and switches, and each dictation cycle:
start, stop, audio length, silence trimming (the `Batch audio:` line below),
the number of characters
transcribed, and whether injection succeeded. Every completed dictation also
logs its **end-to-end latency**: the time from releasing the hotkey (the
second press in toggle mode) to the text being on screen, as one line:

```
2026-10-28 17:48:09,354 [INFO] verbal_code: dictation_latency_ms=412
```

| Field | Meaning |
|---|---|
| `2026-10-28 17:48:09,354` | Local time the dictation finished (milliseconds after the comma) |
| `[INFO]` | Log level; latency lines are always INFO |
| `verbal_code` | The logger that wrote the line |
| `dictation_latency_ms=412` | Milliseconds from hotkey release to injection complete |

The latency covers everything after release: the release tail
(`audio.release_tail_ms`, 300 ms by default), silence trimming, transcription,
dictionary, address and punctuation processing, and typing or pasting the text. With a
live-streaming engine (transcribe_cpp, sherpa or vosk and `streaming_enabled: true`) most text
is already typed while you speak, so it measures only the final flush. A
cycle that is skipped (audio too short, no speech) or fails to transcribe or
inject logs no latency line. A dictation that had to reload a released model
(see idle release under [STT Engine](#stt-engine)) ends with ` model_reload=1`,
for example `dictation_latency_ms=1840 model_reload=1`.

Every batch dictation (any engine without live streaming) also logs one line
before transcription. It says how much silence the trim removed from each
end of the recording, and how loud the last 300 ms were before trimming
(MCC-246):

```
2026-12-21 16:02:11,870 [INFO] verbal_code: Batch audio: trimmed 0.42s from the start, 1.10s from the end; last 300 ms at -52.3 dBFS
```

A dictation whose last words go missing shows up here. If a lot was trimmed
from the end and the last 300 ms are close to `vad.trim_threshold_db`, the
end of what you said was probably quiet enough to count as silence. The
line holds durations and a level, never text. A digital silence reads
`-inf dBFS`, and with `trim_silence: false` both trims read `0.00s`.

Startup, every model load and unload, and every idle release also log one
memory line. It gives the engine, model and device, then host PSS, RSS and
VRAM for the app itself (`daemon`) and for its speech worker, separately
(MCC-240). Only transcribe_cpp runs a worker; the line says `worker none`
when there is none. transcribe_cpp also logs the line when its worker
starts and when it crashes. Use the line to see where memory goes, for
example when switching models from the tray:

```
2026-11-29 09:48:36,695 [INFO] verbal_code: Memory at startup: engine=whisper model=large-v3-turbo device=cuda daemon pss=301 MiB rss=316 MiB vram=2287 MiB | worker none
2026-12-20 10:12:03,114 [INFO] verbal_code: Memory after worker start: engine=transcribe_cpp model=parakeet-tdt-0.6b-v2 device=vulkan daemon pss=28 MiB rss=40 MiB vram=0 MiB | worker pid 899248 pss=127 MiB rss=160 MiB vram=705 MiB
2026-12-20 10:13:03,201 [INFO] verbal_code: Memory after idle release: engine=transcribe_cpp model=parakeet-tdt-0.6b-v2 device=vulkan daemon pss=30 MiB rss=39 MiB vram=0 MiB | worker none
```

(The two transcribe_cpp lines come from a bare test process, not the full
app, so the daemon figures are small.) `verbal-code --doctor` lists the
running app's process and its speech worker the same way.

A figure that can't be read shows as `unknown`.

What you say is never written to the log by default, only character counts.
`log_transcripts: true` logs the text itself; leave it off unless you are
debugging, because dictation can contain passwords and personal details.

### Enabling the log file

By default the log only goes to the terminal (stderr) that started
`verbal-code`. If you launch from the applications menu there is no terminal,
so to keep a log, and to use the **Logging...** window, set `logging.file`
in `~/.config/verbal-code/config.yaml`:

```yaml
logging:
  level: "INFO"
  file: "~/.config/verbal-code/verbal-code.log"
  log_transcripts: false
```

Then restart Verbal Code (the log file is opened at startup). A few rules:

- `~` is expanded. The directory must already exist; Verbal Code creates
  the file but not its directory. `~/.config/verbal-code/` always exists after
  installing, and `uninstall.sh` removes a log kept there.
- The file is appended to across runs and never rotated. Empty it any time
  with `: > ~/.config/verbal-code/verbal-code.log`.
- The file is set to owner-only permissions (`600`) on every start.
- `level` must be `INFO` or `DEBUG` to record latency lines; `WARNING` and
  `ERROR` hide them. An unrecognized level falls back to `INFO`.

### Viewing the latency log

Open the tray menu and choose **Logging...**. The window lists the last 1000
`dictation_latency_ms` lines from the log file, newest at the bottom. It's a
snapshot, so click **Refresh** after dictating to see new entries. For the
full log, open the file itself or follow it with
`tail -f ~/.config/verbal-code/verbal-code.log`.

### Using latency for tuning

Use the latency lines to compare engines and settings on your real
dictations. Switch engines from the tray's **Model** menu, dictate as you
normally would for a while, then summarize the log:

```bash
grep -o 'dictation_latency_ms=[0-9]*' ~/.config/verbal-code/verbal-code.log \
  | cut -d= -f2 | sort -n \
  | awk '{v[NR]=$1} END {print NR " dictations, median " v[int((NR+1)/2)] " ms, max " v[NR] " ms"}'
```

[`scripts/benchmark_cpu.py`](#benchmarking-engines) measures the
transcription step alone on a fixed clip, so engines can be compared under
identical input. Its latency for an engine should sit a little below your
logged latencies, because the log also includes trimming, text processing
and injection. If the log is much higher than the benchmark, look at
injection: long dictations typed with `xdotool` are slower than pasting
(see `injection.clipboard_threshold`).

### Troubleshooting logging

- **The Logging window says "File logging isn't configured":** `logging.file`
  is unset or empty. Set it as above and restart.
- **The window says "No latency entries logged yet":** no dictation has
  completed since the file was set, `level` is `WARNING` or `ERROR`, or the
  app wasn't restarted after setting `logging.file`.
- **No log file appears:** the path was rejected. Start `verbal-code` from a
  terminal and read the warning: `logging.file directory ... does not exist`
  (create the directory), `... is a directory` (give a file name), `... is a
  symlink` (symlinks are refused so a log can't be redirected onto another
  file), or `Cannot open logging.file` (fix the permissions on the file or
  directory). In each case Verbal Code keeps running and logs only to the
  terminal.

## Architecture

```
verbal-code/
├── assets/
│   └── verbal-code.svg  # Application icon (installed to ~/.local/share/icons/)
├── config.yaml          # Default configuration (copied to ~/.config/verbal-code/ on install)
├── install.sh           # One-step installer
├── update.sh            # In-place upgrade with rollback (keeps config, dictionary, models)
├── uninstall.sh         # Uninstaller (removes venv, config, cache, launcher; keeps dictionary unless --purge)
├── scripts/
│   └── install-lib.sh   # Paths, app-file vs user-data split, build steps shared by the three scripts
├── pyproject.toml       # Python package definition
├── requirements.txt     # Dependencies
└── verbal_code/
    ├── __init__.py      # Package metadata (version)
    ├── __main__.py      # python -m verbal_code entry point
    ├── app.py           # Main orchestrator, config validation, CLI
    ├── audio.py         # Microphone capture (sounddevice)
    ├── hotkeys.py       # Global hotkey listener (pynput)
    ├── injector.py      # Text injection (xdotool/clipboard/ydotool)
    ├── address_itn.py   # Spoken email/URL to written form (inverse text normalization)
    ├── transcriber.py   # STT engines (faster-whisper, parakeet, sherpa-onnx, moonshine, vosk)
    ├── sherpa_models.py # sherpa-onnx model download + checksum verification
    └── tray.py          # System tray indicator (GTK3, Ayatana/AppIndicator)
```

## CLI Options

```
verbal-code                      # Run with default/detected config
verbal-code -c /path/to.yaml    # Use specific config file
verbal-code --list-devices       # Show audio input devices
verbal-code --test-audio         # Record 3s, save to WAV
verbal-code --test-transcribe    # Record 5s, transcribe, print result
verbal-code --test-inject        # Inject test text into focused window
verbal-code --doctor             # Is GPU transcription working? Why not?
verbal-code --version            # Print version
verbal-code --help               # Show all options
```

## Benchmarking engines

`scripts/benchmark_cpu.py` compares every installed engine/model on your own
hardware: cold-load time, latency, real-time factor (RTF), CPU seconds and
GPU busy time per dictation, memory (peak RSS, peak and idle host PSS, peak
process VRAM), and, given a reference transcript, word error rate.

```bash
VENV=~/.local/share/verbal-code/venv/bin
$VENV/python scripts/benchmark_cpu.py --record                 # record a 5s + 15s clip
$VENV/python scripts/benchmark_cpu.py --wav a.wav --wav b.wav  # or use WAV files
$VENV/python scripts/benchmark_cpu.py --wav a.wav --engines parakeet,whisper
$VENV/python scripts/benchmark_cpu.py --wav a.wav --engines whisper \
    --device cpu,cuda --json results.json                     # Whisper on CPU and GPU
```

`--device` takes `cpu`, `cuda` or `cpu,cuda` (default `cpu`). `cuda` runs
Whisper on an NVIDIA GPU; the other engines
are CPU-only and run when `cpu` is listed, except transcribe_cpp, which
always runs once on its Vulkan GPU. Without a usable GPU the GPU rows
are skipped with the reason, and a GPU row whose model fell back to the CPU
is reported as skipped, never as a GPU result. Idle PSS is read after the
model has loaded and warmed up; the peaks are sampled through load and every
run. `--json` writes every raw number. `--soak N` runs N more dictations per model
after the timed runs and prints idle PSS and VRAM before and after,
flagging growth over 5%. Measured with `--soak 50`: Parakeet +0.1% (1389 → 1390
MB), sherpa Kroko 0.0% (180 MB).

*CPU s* is the CPU time of every thread of the benchmark process during
one timed dictation, from `/proc/<pid>/stat`. *GPU ms* is GPU busy time over
the same window. It comes from the process's own DRM `fdinfo` engine counters
(`drm-engine-gfx` plus `drm-engine-compute`), so a CPU-only engine shows 0.
A value that
can't be read shows `unread`, and the run carries on.
Every timed run waits `--idle-gap` seconds first (default 5), the way the GPU
idles while you speak before a real dictation. The gap is outside every
measurement, applies to every engine, and is printed above the table and
written to `--json` as `idle_gap_s`. `--idle-gap 0` runs back to back.
`--soak` dictations keep their own back-to-back cadence unless `--idle-gap`
is given explicitly.
`--app-idle-cpu [SECONDS]` measures the running app instead: its CPU use over
60 s (by default) as a percentage of one core.

A `a.txt` next to `a.wav` (or `--reference "..."`) adds a WER column. For batch
engines latency is the transcription on release; for live engines (sherpa,
vosk) it is the final flush on release, and RTF covers all streaming compute.
Each model runs in its own process, so memory is per model and an engine that
isn't installed or fails to load is listed as skipped. Models download on
first use.

**Baseline** (Mint 27, MCC-224). Measured on 2026-12-19 on a Ryzen 5 5600G
with an RX 9060 XT 16 GB (Linux Mint 27, kernel 7.0), 3 timed runs per clip, each after the default 5 s idle gap
(`--idle-gap 5`, MCC-225). The clips are the
3.8 s JFK sample that ships with the sherpa Kroko model (`test_wavs/0.wav`)
and a 15.3 s espeak-ng dictation, made with:

```bash
espeak-ng -v en-us -s 142 -w dictation.wav "Please send the quarterly report \
to the team by Friday. The build failed again because the test runner could \
not find the configuration file, so check the path in the settings and run it \
one more time before the review meeting."
```

Each cell with two numbers is for the 3.8 s / 15.3 s clip: latency and CPU
seconds are medians, and memory is in MB. *Idle* is read after load and
warm-up, and *used* after the timed runs: that is what a running app sits at
between dictations.

| Engine / model | Device | Load s | Latency ms | CPU s | GPU ms | Peak PSS | Idle PSS | Used PSS | Used VRAM | Peak VRAM | WER |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Parakeet `nemo-parakeet-tdt-0.6b-v2` | cpu | 2.1 | 185 / 458 | 1.55 / 3.43 | 0 / 0 | 954 | 744 | 952 | 0 | 0 | 0% / 0% |
| sherpa Kroko Zipformer (live; latency = final flush) | cpu | 9.1 | 79 / 78 | 1.61 / 5.30 | 0 / 0 | 191 | 163 | 190 | 0 | 0 | 0% / 41% |
| transcribe_cpp `parakeet-tdt-0.6b-v2` (2026-12-20, MCC-239, in-process) | Vulkan Q8_0 | 0.7 | 52 / 121 | 0.07 / 0.20 | 19 / 32 | 138 | 123 | 131 | 707 | 770 | 0% / 0% |
| transcribe_cpp `parakeet-tdt-0.6b-v2`, model in a worker process (MCC-235; benchmark process + worker) | vulkan | 0.5 | 52 / 110 | 0.07 / 0.18 | 20 / 33 | 176 | 158 | 176 | 707 | 770 | 0% / 0% |

**transcribe_cpp memory-maps the model** (MCC-239). The 730 MB GGUF is
mapped, not copied: its pages pass through the shared page cache on the
way to VRAM, so the app holds 131 MB in use with the model on the GPU,
against a 300 MB target. About 56 MB of that is the library and Vulkan
start-up. The engine never passes `no_mmap=True`. The
`TRANSCRIBE_NO_MMAP` environment variable would copy the weights into RAM,
so the app logs a warning when it is set and `--doctor` flags it.

**transcribe_cpp's model runs in a worker process** (MCC-235): the app
starts `python -m verbal_code.tcpp_worker` when the model loads and stops
it when the model unloads, which hands back all of the worker's RAM and
VRAM. An in-process unload left ~72 MB and 6 MiB behind. The app itself never loads
the library, so a crash in it can't take the app down. A crashed worker
counts as a GPU failure: the dictation is retried with Parakeet on the
CPU, and the GPU is tried again with a new worker after it. Audio and text
pass over a pipe, never a file. The worker exits when the app does, even
if the app is killed. On the 3.8 s clip it costs 0.5 ms (46.7 against
46.2 ms, medians of 30 runs, twice each way). The benchmark now counts its
own process and the worker together: 176 MB in use on 2026-12-20
(MCC-243). That is two Python interpreters, which is why the in-process row
is lower.

Whisper on an AMD GPU was part of this baseline until MCC-257 removed it; its
numbers are in [docs/phase-1-results.md](docs/phase-1-results.md).

What it shows:

- **Parakeet on Vulkan is the fastest and nearly the lightest:** about four
  times faster than the same model on the CPU, for a fifth of its RAM and a
  twentieth of its CPU time.
- **sherpa is the lightest engine** at 185 MB, on CPU only. It is also the
  least accurate on the synthetic voice (41.5% WER on the espeak-ng clip).

### Personal dictation set

The two benchmark clips score 0% WER on almost every engine, so they can't
tell good engines apart. The personal set (MCC-226) is 50 utterances in your
own voice, through your own microphone: code and terminal talk, prose,
punctuation commands, dictionary terms, and email addresses and URLs, each
2–25 s long. The prompts are committed in `scripts/dictation_prompts.json`.
Each one has what to read aloud (`say`, spoken commands included) and the
text Verbal Code should type (`expect`).

```bash
$VENV/python scripts/benchmark_cpu.py --record-set     # record, or resume
$VENV/python scripts/benchmark_cpu.py --set-dir ~/.local/share/verbal-code-dictation-set \
    --engines parakeet --models nemo-parakeet-tdt-0.6b-v2    # score an engine on it
```

Score GPU Whisper in a separate run with `--device cuda` (`--device cpu,cuda`
would also run every Whisper model on the CPU, which takes about 15 minutes).

`--record-set [DIR]` shows each prompt and records it from the microphone in
`audio.device` of your config, at 16 kHz mono. You can play a take back and
redo it before keeping it. Too-short, silent and clipped takes get a warning.
`q`, or Ctrl-C, stops and keeps what is saved, and the next run starts at the
first missing prompt. The recordings go to
`~/.local/share/verbal-code-dictation-set/` by default, one `<id>.wav` and
`<id>.txt` per prompt. That's outside the repository (a `dictation-set/`
directory inside it is git-ignored) and outside the app's own data, so
`uninstall.sh` and `update.sh` leave it alone. Nothing is uploaded.

`--set-dir DIR` transcribes every recording once with each selected engine,
then reports pooled WER (errors over all reference words) twice:

- **raw WER**: the engine's output against what was read aloud;
- **typed WER**: the output after Verbal Code's own text processing
  (dictionary, address rules, punctuation commands, from your config, read
  only) against the expected text.

Both compare words the way the benchmark's WER column does (case and
punctuation ignored), and also spell digits out on both sides, so "30
seconds" matches "thirty seconds".

Then it lists, per engine, every utterance typed wrong: a word error, or an
expected address not typed exactly. WER can't see the second kind, because
`doe@example.com` and `jane.doe@example.com` normalise to the same words.
Prompts not yet recorded are left out, and the report says how many.

**Baseline (MCC-226).** Recorded once on the reference machine (Ryzen 5 5600G,
RX 9060 XT, Mint 27): one speaker, the 50 prompts, 5.8 minutes of audio.

| Engine / model | Device | Raw WER | Typed WER | Typed wrong |
|---|---|---|---|---|
| Parakeet TDT 0.6B v2 (`nemo-parakeet-tdt-0.6b-v2`) | CPU (INT8) | 6.6% | 4.7% | 15 of 50 |

Typed WER is what reaches the window. Whisper `large-v3-turbo` typed 2.9% wrong
when it still ran on this GPU (removed in MCC-257). The two Vulkan engines measured on the same recordings are in
[docs/transcribe-cpp-vulkan-spike.md](docs/transcribe-cpp-vulkan-spike.md).

### Last-word recall

`scripts/last_words.py` (MCC-246) measures whether the end of a dictation
reaches the text. It cuts the personal set's recordings the way a release
does: exactly at the end of the last word, 100 ms before it, or with the last
two words spoken quietly. It runs them through the app's own capture and
silence-trim model, then reports how often each engine still types the last
word, and the last three.

```bash
$VENV/python scripts/last_words.py build    # once: find the word boundaries
$VENV/python scripts/last_words.py score    # transcribe_cpp, parakeet, whisper
```

The method, the baseline and each fix's numbers are in
[docs/last-words.md](docs/last-words.md).

## Requirements

- Linux Mint 27 (see [Supported platforms](#supported-platforms)); Wayland needs
  the setup below
- Python 3.14
- A working microphone
- The [system packages](#system-packages) below (`install.sh` installs them)
- Optional GPU acceleration: a GPU with a Vulkan driver, or for Whisper an
  NVIDIA GPU with the CUDA 12 libraries (see [GPU acceleration](#gpu-acceleration))

### Wayland

On a Wayland session the app switches automatically:

- **Hotkeys** are read straight from the kernel input devices via `evdev`
  (Wayland compositors don't expose global keyboard events).
- **Injection** types through `ydotool`; `xdotool`/`xclip` only reach
  XWayland windows and are kept as a last resort.

Both need setup once. Log in to a Wayland session (on Mint 27, pick
"Cinnamon on Wayland" on the login screen) and, from the checkout:

```bash
./install.sh   # or ./update.sh; from a Wayland session they install ydotool
sudo usermod -aG input $USER          # read /dev/input; ydotoold needs it too
# log out and back in, then start the ydotool daemon (a systemd user service):
systemctl --user enable --now ydotool
```

The scripts print a line for each step still missing. They don't join the
group or enable the service themselves. While the daemon isn't running, a
dictation shows the error state and a notification with the `systemctl`
command; it types again as soon as the daemon runs, without restarting
Verbal Code. If the hotkey can't read the keyboard, the tray shows the
error state and a notification gives the `usermod` command.

### System packages

This is everything the app needs from the system. The installer lists what is
missing, with the reason, and asks for `sudo` once, for that list only. With
nothing missing it never asks, and neither does `./update.sh`. It adds no
repository and installs no GPU package.

| Package | Used for | On Linux Mint 27 |
|---|---|---|
| `xdotool` | typing the text into the focused window | added |
| `xclip` | pasting long dictations through the clipboard | added |
| `gir1.2-ayatanaappindicator3-0.1` | the tray icon in the panel | added |
| `python3-venv` | the app's own Python environment | added |
| `python3-dev` | compiling `evdev`, which reads the hotkey | added |
| `ydotool` | typing on Wayland | added, on a Wayland session only |
| `gcc` | compiling `evdev` | shipped |
| `libportaudio2` | recording from the microphone | shipped |
| `python3-gi` | the tray icon | shipped |
| `libnotify-bin` | notifications | shipped |
| `libvulkan1`, `mesa-vulkan-drivers` | the GPU | shipped; only checked |

"Shipped" is from the package manifest on the Linux Mint 27 Cinnamon ISO. If
one of the two GPU packages is missing, the installer says so and prints the
command; it doesn't install it.

## Troubleshooting

**`verbal-code` doesn't start after an OS upgrade (`No module named verbal_code`, or "Verbal Code can't start"):**
The venv was built for the Python the upgrade removed. Run `./update.sh` in the checkout; see [After upgrading Linux Mint](#after-upgrading-linux-mint).

**No text appears after dictation:**
On X11, check that `xdotool` is installed (`which xdotool`). On Wayland, check that the ydotool daemon is running (`systemctl --user status ydotool`); see [Wayland](#wayland).

**Hotkey does nothing on Wayland:**
The evdev listener needs read access to `/dev/input`. Add your user to the `input` group (`sudo usermod -aG input $USER`), log out and back in. The log says which listener is in use at startup.

**"Model not found" error:**
The installer downloads the selected model; if that was skipped or failed, the first run downloads it (Parakeet ~660 MB with the default config). Ensure you have internet access, or fetch it ahead of time with `verbal-code --download-model`. Models cache in `~/.cache/huggingface/` (Whisper, Parakeet), `~/.cache/verbal-code/sherpa-onnx/` (sherpa), or `~/.cache/verbal-code/models/` (Vosk).

**High latency:**
Switch to a smaller model (`tiny` or `base`). With a GPU, switch to Parakeet on Vulkan (`transcribe_cpp`; see [GPU acceleration](#gpu-acceleration)).

**Permission denied on hotkeys:**
pynput needs access to `/dev/input/` devices. Add your user to the `input` group: `sudo usermod -aG input $USER` then log out/in.

**Audio not captured:**
Run `verbal-code --list-devices` to see available inputs. Set `audio.device` in config to your mic's device index.

**STT engine not installed:**
If the app says an engine's package isn't installed, run the installer again (it upgrades the existing venv). Parakeet, sherpa and whisper are always installed; moonshine and vosk are optional extras — choose them in the installer, or install manually from the repo: `~/.local/share/verbal-code/venv/bin/pip install -e '.[moonshine,vosk]'`

**`Python.h: No such file or directory` / "Failed building wheel for evdev" during install:**
`pynput` pulls in `evdev`, which compiles from source on Python versions without a prebuilt wheel and needs the Python development headers. Install them and re-run the installer: `sudo apt install python3-dev gcc` (`install.sh` does this automatically).

## License

MIT
