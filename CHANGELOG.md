# Changelog

All notable changes to Verbal Code are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).
Development history before this file existed is recorded as numbered slice
documents in `specs/`; the work backlog lives in Linear (issues are referenced
below as MCC-NN).

## [Unreleased]

### Added

- Live typing on the GPU
  ([MCC-256](https://linear.app/mcclish-products/issue/MCC-256)). With
  `stt.streaming_enabled: true`, the transcribe_cpp engine types while you
  speak, about a second behind you, with 4.0% of words wrong on the personal
  set (sherpa Kroko: 7.6%). It uses Parakeet Unified EN 0.6B, a separate 731 MB
  download under the NVIDIA Open Model License. Commands, dictionary terms and
  addresses give the same text as in batch mode. If the GPU fails, the rest is
  transcribed on the CPU.
- Gate 2 measurements ([MCC-261](https://linear.app/mcclish-products/issue/MCC-261)):
  `docs/phase-2-results.md` has every Phase 2 target, the CPU-only numbers and
  the comparison with the Mint 27 baseline. `scripts/gate1_app.py` takes
  `--device cpu` and `--tail-ms`.
- Your dictionary's terms are given to the transcribe_cpp engine as
  vocabulary hints while it listens
  ([MCC-253](https://linear.app/mcclish-products/issue/MCC-253)), not only
  applied to the text afterwards. Over 900 test dictations, terms typed
  correctly went from 158 to 180 of 180, with no term inserted where none was
  spoken and no added latency up to 500 terms. An edit in the dictionary
  window counts from the next dictation. Live typing doesn't use the hints.
  `stt.transcribe_cpp.vocabulary_hints: false` turns it off.
- Dictionary names are matched by sound
  ([MCC-262](https://linear.app/mcclish-products/issue/MCC-262)): with
  "Kaeden" in the dictionary, "Caden", "Cayden" and "Caiden" are typed
  "Kaeden", and "Caden's" is "Kaeden's". It is on for terms written as names
  (one word with a capital, not an abbreviation). The Dictionary window shows
  it per term, with examples, and can switch it. `dictionary.match_by_sound:
  false` turns it off as a whole.
- Say "bullet point" to start a bulleted line
  ([MCC-250](https://linear.app/mcclish-products/issue/MCC-250)). "here is the
  plan bullet point buy milk bullet point call Sam" types the plan and two
  `- ` lines, each starting with a capital. Marks the engine writes around the
  command are dropped, and so is the period it adds at the end of an item.
  "new line" or "new paragraph" ends the list. The new setting
  `injection.bullet_marker` takes `"-"` (default), `"•"` or `"*"`, and
  `injection.punctuation_commands: false` turns the command off with the
  others.
- `injection.multiline`: a dictation with line breaks inside it is pasted as
  one block, however short
  ([MCC-251](https://linear.app/mcclish-products/issue/MCC-251)). Typed line
  breaks are the Enter key, so chat apps sent the message at the first one
  and list editors doubled the bullets. Applies to `method: "auto"` on X11;
  `"type"` restores the old behavior.
- A "last words" test set and score for cut-off dictation endings
  ([MCC-246](https://linear.app/mcclish-products/issue/MCC-246)).
  `scripts/last_words.py` cuts the personal set's recordings the way a
  hotkey release does, runs them through the app's capture and silence-trim
  model, and reports how often each engine still types the last word, and
  the last three. The baseline is in `docs/last-words.md`. Releasing 100 ms
  early loses the last word in 32–39% of recordings. When the last two
  words are quiet (-45 dBFS), the silence trim deletes them in 85–90%.
- Each batch dictation logs one `Batch audio:` line: how much silence was
  trimmed from the start and from the end, and how loud the last 300 ms
  were (MCC-246). It holds durations and a level, never text, and replaces
  the `Trimmed silence: A -> B` line.
- Measured whether the Parakeet engines lose their last words when the
  audio ends without trailing silence
  ([MCC-249](https://linear.app/mcclish-products/issue/MCC-249)). They
  don't: 0.25–1.5 s of appended silence changes last-word recall by at most
  two recordings, in both directions. No padding was added; the table is in
  `docs/last-words.md`.

- Gate 1 measurements for the transcribe_cpp engine
  ([MCC-243](https://linear.app/mcclish-products/issue/MCC-243)):
  `docs/phase-1-results.md`, made with the new `scripts/gate1_app.py`. That
  script runs the real app with a WAV clip as the microphone and takes
  latency and memory from the app's own log lines. `scripts/benchmark_cpu.py
  --markdown` prints the README's tables, so they are no longer typed by
  hand. Two fixes came out of the measurements:
  - Text is typed about 50 ms sooner on every engine. The settle pause
    before typing now counts from the hotkey release, and transcription
    already outlasts it.
  - transcribe_cpp now cuts long dictations into pieces of up to 30 s
    instead of 25 s. Cutting 26–27 s utterances lost words: typed WER on
    the personal set was 3.7%, and is 3.2% again. The measured VRAM peak
    is 905 MiB at 30 s, so the free-VRAM check now asks for ~1.1 GB.

- Integration tests run whole dictations through a real speech worker
  ([MCC-242](https://linear.app/mcclish-products/issue/MCC-242)):
  `tests/test_worker_dictation.py` covers 11 scenarios against a fake
  library, including dictating from the released state, the idle timer
  racing a press, worker crashes, load failures, `gpu_required`, model
  switches, 20 dictations in a row, and shutdown. They found two defects,
  fixed here. A worker that died between dictations (the OOM killer, for
  example) used to send the next dictation to the CPU with a fallback
  notice; that dictation now starts a new worker. Shutdown now ends the
  worker in `stop()` rather than when the daemon process exits.

- The install and update warm the GPU's shaders for transcribe_cpp, and the
  app warms them again after a Mesa update
  ([MCC-238](https://linear.app/mcclish-products/issue/MCC-238)). The new
  step runs `python -m verbal_code.shader_warmup --record`, about 1 s, and
  never fails. It records `mesa_version=` in the stamp; on start, a
  different running Mesa triggers a background warm-up. With an emptied
  shader cache, the first dictation took 157 / 248 ms on 3.8 / 15 s clips;
  warmed, it takes 62 / 110 ms. `scripts/benchmark_cpu.py
  --empty-shader-cache [--warm-shaders]` measures it and reports each clip's
  first dictation after load. The benchmark now imports the audio module up
  front, as the app does, so that first figure doesn't include its 0.3 s
  import.

- `scripts/benchmark_cpu.py --from-released` measures a dictation that
  starts with the model released: unload, reload while the clip plays,
  transcribe. It reports the result against a warm run
  ([MCC-237](https://linear.app/mcclish-products/issue/MCC-237)).
  transcribe_cpp adds 4 ms on the 3.8 s clip, because the press starts the
  worker and the model load while you speak.

- Idle release is on by default for transcribe_cpp, at 60 s
  ([MCC-236](https://linear.app/mcclish-products/issue/MCC-236)).
  `stt.release_after_idle_seconds` takes `"auto"`, the new template
  default: 60 s for transcribe_cpp, never for the other engines. A number,
  `null` or `0` in your config still wins, so existing configs keep their
  setting. The release ends the speech worker. Measured on the running app,
  it then holds 50 MB of RAM and no VRAM, down from 177 MB and 705 MiB. The
  next hotkey press reloads the model while you speak, in about 0.35 s. A
  tray switch applies the new engine's default.

- The "Memory …" log line and `--doctor` report the app and its speech
  worker separately
  ([MCC-240](https://linear.app/mcclish-products/issue/MCC-240)). Each line
  shows PSS, RSS and VRAM for the `daemon` and for each worker, or says
  `worker none`. Lines are also written when transcribe_cpp's worker starts
  or crashes, and an idle release now logs `Memory after idle release`.
  The app finds a worker by the `--parent <pid>` on its command line.

- transcribe_cpp runs its model in a worker process
  ([MCC-235](https://linear.app/mcclish-products/issue/MCC-235)). The app
  never imports the library. Unloading ends the worker and returns all of
  its memory and VRAM. A crash in the library ends only the worker and
  counts as a GPU failure: the dictation is retried with Parakeet on the
  CPU, and a new worker is tried after it. With `gpu_required`, the crash
  shows the error state and the next dictation starts a new worker. Audio
  and text pass over a pipe. The worker's log goes to the app's log, and it
  exits when the app exits, even on SIGKILL. It adds 0.5 ms on a 3.8 s clip.
  The benchmark counts a row's worker processes with it.

- transcribe_cpp checks free VRAM before it loads, and its model switches
  never hold two models
  ([MCC-241](https://linear.app/mcclish-products/issue/MCC-241)). With less
  than its measured peak plus a margin free (770 + 128 MiB), it falls back
  to Parakeet on the CPU with "not enough free VRAM" and both amounts, keeps
  trying the GPU after dictations until there is room, and with
  `gpu_required` stops with the same message. A tray switch to or from it
  always unloads first. The tray's model menu now shows every model's RAM
  (and VRAM) footprint; the installer's option 8 shows it too.
  `scripts/benchmark_cpu.py --switch-soak N` checks memory over N switches:
  +1.6% PSS and no VRAM left behind after 20.

- transcribe_cpp memory-maps its model and stays at 131 MB of host RAM in
  use with the model on the GPU (target 300 MB;
  [MCC-239](https://linear.app/mcclish-products/issue/MCC-239)). The engine
  passes `no_mmap=False` explicitly, a test guards it, and the app and
  `--doctor` warn when `TRANSCRIBE_NO_MMAP` is set. The README baseline table
  has the transcribe_cpp row: 52 / 121 ms, 131 MB used, 770 MiB peak VRAM.

- transcribe_cpp falls back to Parakeet on the CPU when Vulkan can't be
  used, and says so ([MCC-233](https://linear.app/mcclish-products/issue/MCC-233)).
  No usable Vulkan device (including a recorded device that has gone), a
  failed load, or a failure in the middle of a dictation moves the engine to
  the onnx Parakeet engine with the same model. A dictation in progress is
  retried there with the same audio. A notification gives the reason, once
  per move off the GPU, and the tray says "on CPU". After later dictations
  the app tries the GPU again and swaps back only if the CPU model is still
  loaded. A GPU that fails again after such a retry stays off until the
  model reloads. `stt.transcribe_cpp.gpu_required: true` raises an error
  instead, and `device: cpu` uses the CPU model from the start.

- Known Vulkan driver workarounds for transcribe_cpp are applied
  automatically ([MCC-234](https://linear.app/mcclish-products/issue/MCC-234)).
  A table keyed by GPU (PCI vendor and device ID) and Mesa version range
  lists ggml environment variables. Matching ones are set before the
  library loads, and never over a variable you exported. The table starts
  empty: the reference RX 9060 XT on Mesa 26.2.4 needs none (MCC-227 spike).
  `--doctor` lists every `GGML_*` variable in effect with its source.

- transcribe_cpp opens the Vulkan device the installer chose
  ([MCC-232](https://linear.app/mcclish-products/issue/MCC-232)). The
  installer prefers a discrete GPU and never picks the CPU or a software
  renderer (llvmpipe). It records the device's UUID in the installed-version
  stamp (`vulkan_device=`), and `./update.sh` re-detects it. A recorded
  device that has gone fails the load with "Vulkan device <uuid> not found".
  `--gpu-detect` adds `vulkan_device=`; device detection runs in a child
  process with a timeout. `--doctor` gains a Vulkan section: the devices,
  the one in use (description, UUID, PCI address) and the Mesa version.
  The installer checks for `libvulkan1` and `mesa-vulkan-drivers`, names
  any that are missing with the install command, and without them offers
  the engine on its CPU fallback only (MCC-233).

- A new engine, `transcribe_cpp`: Parakeet TDT 0.6B v2 on the GPU through
  Vulkan ([MCC-231](https://linear.app/mcclish-products/issue/MCC-231)).
  On an RX 9060 XT it transcribes 3.8 s / 15 s clips in 57 / 119 ms, with
  141 MB of RAM and 770 MiB of VRAM at peak. The same model on the CPU takes
  174 / 446 ms and 947 MB. Both clips transcribe at 0% WER. Pick it from the
  tray's Model menu, where it shows "(GPU)", or as option 8 in the
  installer. Sessions use 2 CPU threads (`stt.transcribe_cpp.n_threads`):
  as fast as more threads, for a third of the CPU time. A warm-up
  transcription runs after each load. The two transcribe.cpp wheels are
  installed by pinned SHA-256 (`pip --require-hashes`). A refused wheel
  leaves the rest of the install working. The library's log lines go to
  the log at DEBUG. A model file that fails its check, at startup or during
  a dictation, now shows a notification, and the next dictation downloads
  it again.
  `scripts/benchmark_cpu.py` benchmarks the engine as an ordinary row.

- Verified model downloads for the coming transcribe.cpp engine
  ([MCC-230](https://linear.app/mcclish-products/issue/MCC-230)). Only
  allow-listed GGUF files are downloaded, each pinned to a Hugging Face
  commit, a size and a SHA-256. The first entry is Parakeet TDT 0.6B v2
  Q8_0 (730 MB). Downloads land in `~/.cache/verbal-code/gguf/` only after
  passing both checks. A cached file is checked again before its first load,
  and a file that fails is removed and downloaded again. `verbal-code
  --doctor` has a "transcribe.cpp models" section with each file's state.

- `docs/transcribe-cpp-vulkan-spike.md`: Parakeet TDT 0.6B v2 and Granite
  Speech 5.0 TurboCTC measured on an RX 9060 XT through transcribe.cpp and
  Vulkan, with the Gate 0 decision: go, Parakeet on Vulkan
  ([MCC-227](https://linear.app/mcclish-products/issue/MCC-227),
  [MCC-228](https://linear.app/mcclish-products/issue/MCC-228),
  [MCC-229](https://linear.app/mcclish-products/issue/MCC-229)). Parakeet
  passes the spike's go criteria at 54 / 116 ms, 136 MB of RAM and 707 MiB
  of VRAM. On the recorded personal set it types 3.2% of words wrong,
  against 4.7% for Parakeet on the CPU. Granite is faster but writes no
  punctuation or capitals, and types 6.4% wrong. Nothing in
  the app changes yet; `scripts/spike_transcribe_cpp.py` reruns the
  measurements.

- A personal dictation test set
  ([MCC-226](https://linear.app/mcclish-products/issue/MCC-226)): 50
  prompts in `scripts/dictation_prompts.json` (code and terminal talk,
  prose, punctuation commands, dictionary terms, email addresses and
  URLs). `scripts/benchmark_cpu.py --record-set` records them in your own
  voice, with redo, playback and resume, into
  `~/.local/share/verbal-code-dictation-set/`, outside the repository.
  `--set-dir DIR` scores engines on the recordings: pooled WER on the raw
  output and on the typed text after Verbal Code's own processing, and
  every utterance typed wrong. The README has the baseline from one
  speaker on the reference machine: Whisper `large-v3-turbo` on the GPU
  types 2.9% of words wrong (13 of 50 utterances), Parakeet on the CPU
  4.7% (15 of 50).
- The benchmark waits 5 s before every timed run
  ([MCC-225](https://linear.app/mcclish-products/issue/MCC-225)), the way
  the GPU sits idle while you speak, so GPU numbers match a real dictation.
  `--idle-gap SECONDS` sets it (0 = back to back, the old behaviour). The
  gap is outside every measurement and is written to `--json`. On an RX 9060
  XT it makes no difference to Whisper on ROCm (within 2%).
- The benchmark reports CPU seconds and GPU busy time per dictation
  ([MCC-224](https://linear.app/mcclish-products/issue/MCC-224)).
  `scripts/benchmark_cpu.py` has two new columns, also in `--json`. GPU time
  comes from each process's DRM `fdinfo` engine counters, so CPU engines
  show 0. ROCm work isn't counted there, so for Whisper on ROCm the column
  is the whole GPU's busy time, marked `*`. `--app-idle-cpu` measures a
  running app's idle CPU use. The README's baseline is re-recorded on
  Mint 27: Whisper `large-v3-turbo` on the GPU uses 1.4–1.6 CPU seconds
  per dictation and 290–380 ms of GPU time. Parakeet on the CPU uses
  1.6–3.4 CPU seconds. An idle app uses 0.02% of one core.
- Whisper on the GPU is twice as fast on Linux Mint 27 with an RX 9060 /
  9070 ([MCC-223](https://linear.app/mcclish-products/issue/MCC-223)).
  Ubuntu's ROCm has no hipBLASLt and only generic kernels for these GPUs,
  so `./install.sh`, `./update.sh` and `verbal-code --doctor --fix` now
  download AMD's own ROCm 7.13 libraries for them. That's 1.4 GB, pinned and
  SHA-256-checked, unpacked to `~/.local/share/verbal-code/rocm-sdk/`, with
  no `sudo`. On an RX 9060 XT, `large-v3-turbo` takes 395/520 ms for
  3.8 s/14.9 s of speech, down from 852/1072 ms, using about 650 MB more
  RAM. `VERBAL_CODE_ROCM_SDK=0` keeps Ubuntu's ROCm.
- Linux Mint 27 support (MCC-221). Verbal Code installs, updates and runs
  on Mint 27 (Ubuntu 26.04, Python 3.14), and an install from Mint 22
  repairs itself with one `./update.sh` after the OS upgrade. The README
  has a supported-platforms table, an "After upgrading Linux Mint"
  section, ROCm steps for each release, and the Wayland setup. The work:
  Python 3.14 support
  ([MCC-216](https://linear.app/mcclish-products/issue/MCC-216)), Parakeet
  models pinned to a working export
  ([MCC-222](https://linear.app/mcclish-products/issue/MCC-222)), the venv
  rebuilt after an OS upgrade
  ([MCC-217](https://linear.app/mcclish-products/issue/MCC-217)), a
  launcher that says how to repair it
  ([MCC-220](https://linear.app/mcclish-products/issue/MCC-220)), Ubuntu's
  ROCm for the GPU
  ([MCC-218](https://linear.app/mcclish-products/issue/MCC-218)) and
  Wayland setup
  ([MCC-219](https://linear.app/mcclish-products/issue/MCC-219)). See the
  entries under Fixed.

- `docs/parakeet-migraphx-spike.md`: Parakeet on an AMD GPU through ONNX
  Runtime's MIGraphX provider was tested and rejected (MCC-212). The
  provider loads on an RX 9060 XT, but dictations of varying length fail,
  and it is slower and uses 2.5–3.7x the RAM of INT8 on the CPU. Parakeet
  stays CPU-only; Whisper is the GPU engine on AMD.

- Memory options (MCC-211):
  - `stt.onnx.cpu_mem_arena` and `stt.onnx.mem_pattern` set Parakeet's
    onnxruntime session options. Both default to on, as measured.
  - `stt.whisper.rocm_hipblaslt: false` (AMD only, opt-in) cuts Whisper's
    host RAM on the GPU from ~1018 to ~437 MB, at about twice the latency.
  - `--doctor` prints the effective `MALLOC_ARENA_MAX`,
    `MALLOC_MMAP_THRESHOLD_` and `ROCBLAS_USE_HIPBLASLT`.
  - The benchmark takes `--set KEY=VALUE` config overrides for A/B runs.

- `scripts/benchmark_cpu.py --soak N`: after the timed runs, N more
  dictations per model with idle PSS and VRAM reported before and after;
  growth over 5% is flagged (MCC-209). After 50 dictations: Whisper on GPU
  +0.1%, Parakeet +0.1%, sherpa 0.0%.

- Idle model release (MCC-208). New `stt.release_after_idle_seconds`
  (default `null`, never) unloads the model from RAM and VRAM after that
  long without a dictation. This works for every engine.
  - The next hotkey press reloads it in the background while you speak, so
    no audio is lost. A live engine buffers chunks until it is ready.
  - The tray says "released" while unloaded.
  - A reload that fails shows a notification with the reason, and that
    dictation ends in the error state, including on a live engine.
  - A tray model click while a release is in progress (or another switch
    is loading) now says "try again" instead of doing nothing.
  - The latency log marks dictations that included a reload with
    `model_reload=1`.
  - Measured reload-to-first-text: 1.6 s for Whisper large-v3-turbo on GPU
    (frees ~2.2 GB of VRAM), 1.5 s for Parakeet (frees ~1.1 GB of RAM) and
    2.1 s for sherpa Kroko.
- Every model unload (idle release or tray switch) now returns freed heap
  to the system with glibc's `malloc_trim` (MCC-208). That's ~810 MB after
  unloading Whisper large-v3-turbo on the CPU.

- No silent CPU fallback (MCC-206):
  - The tray's status line shows where the loaded model runs ("on GPU" or
    "on CPU") and updates after every load, model switch and fallback.
  - Any fallback from a usable GPU to the CPU, including under
    `device: auto`, shows one notification naming the cause. A machine
    with no GPU stays silent.
  - When the cause was too little free VRAM (for example Ollama holding
    it), Whisper re-checks after each dictation and moves back to the GPU
    without a restart. If that move fails even with the VRAM free, it
    stays on the CPU until the model next reloads.
  - New `stt.whisper.gpu_required` (default `false`). When `true`, a GPU
    problem never loads a CPU model. The tray shows the error with the
    reason, and the next dictation tries the GPU again.

- GPU-first defaults (MCC-210). On a machine where the installer sets up a
  working GPU backend (ROCm or CUDA), a fresh install now defaults to
  Whisper on the GPU (model menu option 7). It picks `large-v3-turbo` with
  4 GB or more of VRAM free and `distil-small.en` otherwise. Without a
  usable GPU the default is still Parakeet on the CPU. Existing installs
  keep their engine. When a CPU-only engine is selected on a machine with a
  working GPU, `verbal-code --doctor` prints the `--set-model` command to
  switch, and the tray says so once per install. The tray's Model menu now
  marks every model "(GPU)" or "(CPU)", not only Whisper.

- The engine benchmark measures GPU runs and memory (MCC-207).
  `scripts/benchmark_cpu.py --device cpu,cuda` also runs Whisper on the GPU.
  Every row now reports peak host PSS, idle host PSS after load, and peak
  process VRAM next to the existing columns. `--json` saves the raw numbers.
  Without a usable GPU, the GPU rows are skipped with the reason. The README
  has a baseline for the default Parakeet model, sherpa Kroko and three
  Whisper models on an RX 9060 XT.

- Memory reporting (MCC-205). `verbal-code --doctor` has a **Running app**
  section with the running app's host RSS, PSS and its own VRAM, or "not
  running". The log gets one INFO line at startup and after every model
  load and unload, with engine, model, device, host PSS/RSS and process
  VRAM. VRAM comes from DRM `fdinfo` on AMD and `nvidia-smi` on NVIDIA. An
  unreadable figure shows as "unknown" and never changes the doctor's exit
  code.

- Uninstalling asks whether to keep your dictionary (MCC-200). In a
  terminal, `./uninstall.sh` shows the dictionary's path and entry count
  and asks keep or delete. Enter keeps it. A delete has to be confirmed by
  typing `delete`, and the confirmation says it can't be undone.
  `--keep-dictionary` and `--purge-dictionary` (`--purge` still works)
  answer up front. A scripted run needs `--force` and keeps the dictionary
  unless told otherwise. The summary always says what happened to the
  dictionary and where it is.
- `./install.sh` reports an existing dictionary (path, entry count,
  last-modified date) before changing anything, and leaves it as it is.
  An unreadable dictionary is reported and left alone, and the install
  still finishes (MCC-200).

- `verbal-code --doctor` reports whether GPU transcription can work and,
  if not, the failing check and how to fix it: detected AMD/NVIDIA GPUs
  with their gfx target or compute capability, VRAM used/total, the
  ROCm/CUDA runtime status, the installed CTranslate2 build, the visible
  GPU count, the relevant environment variables and the effective Whisper
  device. It needs no audio hardware or valid config, and exits 1 when an
  installed GPU backend isn't working. `verbal-code --gpu-detect` prints
  the same detection as one machine-readable line for the installer
  (MCC-194).
- GPU-accelerated Whisper on AMD Radeon GPUs. On a machine with a
  supported AMD GPU and the ROCm 7.2+ runtime, `./install.sh` now
  replaces PyPI's CUDA-only CTranslate2 with the ROCm build from the
  CTranslate2 release, pinned to one version and checked against SHA-256
  hashes stored in the repo. It then verifies a GPU is visible. If any
  step fails, the installer puts the PyPI build back and Whisper runs on
  CPU. NVIDIA machines keep the PyPI build and are checked for the CUDA
  12 libraries. Machines without a GPU install exactly as before. There is
  no new prompt; set `VERBAL_CODE_GPU_BACKEND=rocm|cuda|cpu` to override
  the detection. `verbal-code --doctor --fix` reruns the same step later,
  for example after a pip upgrade replaced the ROCm build (MCC-195).
- `./update.sh` keeps the GPU backend: when the deploy's pip run replaced
  the ROCm build of CTranslate2 (or the pin moved), it reinstalls the
  pinned wheel from the local cache before the health check. If that
  fails, the whole update rolls back, so an update never silently drops
  you to CPU. `--dry-run` shows the backend plan (keep / reinstall ROCm
  wheel / none). A GPU added since the install is offered in the
  summary, never switched to. `install.sh` and `update.sh` end with the
  doctor's one-line GPU verdict. `uninstall.sh` removes the wheel cache
  and the backend marker (MCC-196).
- Whisper picks its device and precision automatically. `stt.whisper.device:
  auto` uses the GPU when CTranslate2 can see one (`cuda` means the GPU on
  AMD/ROCm too). The new `compute_type: auto` default means float16 on GPU
  and int8 on CPU; an explicit value, such as an existing `int8`, is still
  used as given. The new `stt.whisper.device_index` picks a GPU. Any GPU
  problem falls back to CPU with one log line saying why: a failed load or
  warmup, a device index that isn't there, or a ROCm build replaced by a
  pip upgrade. A GPU failure in the middle of a dictation retries that
  dictation on CPU, so nothing is lost, and Whisper stays on CPU for the
  rest of the session. An explicit `device: cuda` that can't be honoured
  logs an error and shows one tray notification. When the GPU is usable,
  the tray's Model menu marks Whisper models "(GPU)", and the installer's
  model menu adds a "Whisper distil-small.en on your GPU" choice as option
  7. Options 1-6 are unchanged (MCC-197).
- Before loading Whisper on the GPU, Verbal Code checks free VRAM (AMD
  through sysfs, NVIDIA through `nvidia-smi`). If another app, typically
  Ollama, holds too much of it, Whisper starts on CPU with a warning that
  names the cause and the fix (`ollama stop <model>`, a shorter
  `OLLAMA_KEEP_ALIVE`). Unreadable VRAM never blocks the GPU. The new
  `stt.whisper.ct2_allocator` (or an exported `CT2_CUDA_ALLOCATOR`) sets
  CTranslate2's GPU allocator before CTranslate2 is first imported. On a
  ROCm install whose libraries load only from `/opt/rocm/lib`, the
  launcher puts that directory on `LD_LIBRARY_PATH`; nobody else's
  launcher changes (MCC-198).
- GPU detection now checks every library the ROCm build of CTranslate2
  loads, not only the HIP runtime: hipBLAS and hipRAND, and what those
  need in turn, such as rocRAND (which the `hiprand` package doesn't pull
  in) and rocBLAS. It finds all of them in one pass. Each problem is named
  with its fix. A missing library gives the apt package to install. A
  library that is installed but missing from the loader cache gives
  `sudo ldconfig`. Nothing is installed or run with `sudo` for you.
  `./install.sh` runs this check before it downloads anything, so a
  machine with missing libraries stays on CPU with one hint, instead of
  swapping the wheel in and rolling it back. `./update.sh` and
  `verbal-code --doctor --fix` check first too. `--doctor` lists each
  library with its status and package, then the fix commands. When
  `import ctranslate2` still fails on a missing library, the warning
  names the library and its package (MCC-201).
- README "GPU acceleration" section: supported AMD and NVIDIA hardware,
  requirements (including the hipBLAS, hipRAND and rocRAND packages ROCm's
  runtime package doesn't ship, and the `sudo ldconfig` step), how to verify it with `--doctor`, the config
  options, how to force the CPU, and fixes for the common problems:
  Ollama holding VRAM, a pip upgrade replacing the ROCm build, allocator
  and multi-GPU settings. The repo now runs CI (pytest, ruff, `bash -n`,
  shellcheck) on Python 3.10 and 3.12 (MCC-199).

### Removed

- Support for Linux Mint 22 and every other release
  ([MCC-259](https://linear.app/mcclish-products/issue/MCC-259)): Verbal Code
  now supports Linux Mint 27 with Python 3.14 only. The last version for
  Mint 22 is commit `5938b90`. On another release the installer says so and
  asks before it continues, and `./update.sh` stops on an older Python without
  changing the install. Upgrading a machine to Mint 27 and then running
  `./update.sh` still works.
- Whisper on AMD GPUs through ROCm
  ([MCC-257](https://linear.app/mcclish-products/issue/MCC-257)): the ROCm
  build of CTranslate2, the 1.4 GB download of AMD's libraries, and the code
  that detected and repaired them. Parakeet on Vulkan replaced it: it is
  faster, uses a sixth of the RAM, and doesn't break with a ROCm or OS change.
  Whisper stays, on the CPU or an NVIDIA GPU. On an AMD GPU it says so once per
  start and names the engine that uses the GPU. `./update.sh` removes the
  leftovers from an existing install and prints the space freed (4.6 GB on the
  reference machine). Gone with it: `verbal-code --doctor --fix`,
  `--whisper-gpu` and `--gpu-detect`, the installer's "Whisper on your GPU"
  option (Parakeet on Vulkan is now option 7), the settings
  `stt.whisper.ct2_allocator` and `rocm_hipblaslt` (ignored if still set), and
  `VERBAL_CODE_GPU_BACKEND` / `VERBAL_CODE_ROCM_SDK`.

### Changed

- When the GPU can't be used, the transcribe_cpp engine now runs its own model
  file on the CPU instead of starting the onnx Parakeet engine
  ([MCC-260](https://linear.app/mcclish-products/issue/MCC-260)). The first GPU
  failure no longer downloads a second 661 MB model, and accuracy is the same as
  on the GPU (3.2% of words wrong on the personal set, against 4.7%). A 15 s
  dictation takes about 0.6 s there and 1.1 GB of RAM. The notices, the GPU
  retry and `gpu_required` work as before.
- `./install.sh` and `./update.sh` list the system packages that are missing,
  with the reason for each, and ask for `sudo` once, for that list only
  ([MCC-258](https://linear.app/mcclish-products/issue/MCC-258)). With nothing
  missing they never ask. No GPU package or repository is on the list.
  `portaudio19-dev` is no longer installed: nothing used it. README has the
  full list, and which packages Linux Mint 27 ships.
- The speech model runs on the GPU by default when the machine has a Vulkan GPU
  ([MCC-252](https://linear.app/mcclish-products/issue/MCC-252)): faster than
  Whisper on ROCm (54 / 113 ms against 293 / 361 ms for a 3.8 / 15 s clip)
  with a sixth of the RAM. Without one it runs on the CPU, without treating
  that as a failure, and `--doctor` agrees.
- `./install.sh` asks one yes/no question, whether to download the speech model
  now, instead of showing a model menu
  ([MCC-260](https://linear.app/mcclish-products/issue/MCC-260)). **If you pipe
  answers into it, pipe `y` or `n`, or nothing.**
- `./update.sh` rolls back when transcribe.cpp can't be installed (MCC-260). It
  used to go on, because there were other engines.
- A model switch in the tray always unloads the current model first (MCC-260).
- Lower RAM use on every engine (MCC-211): at startup the app pins glibc's
  mmap threshold at 128 KiB, so freed model memory goes back to the system
  instead of staying in the heap. In use after a dictation, Parakeet drops
  from 1371 to 946 MB (−31%) and Whisper on the GPU from 1018 to 947 MB,
  with no latency change. An exported `MALLOC_MMAP_THRESHOLD_` wins. This
  also applies on machines without a GPU.
- With the model on the GPU, Whisper uses 2 CPU threads for its VAD and
  feature extraction instead of one per core, unless `stt.cpu_threads` is
  set (MCC-211). Latency and memory measured the same as with 6 threads.

- A tray model switch no longer holds two models when they don't both fit
  (MCC-209). It checks free VRAM and available RAM first. If both fit, the
  switch loads beside the current model as before. If not, it unloads the
  current model first and reloads it if the new one fails or a dictation
  starts meanwhile. On a GPU with 2.2 GB free, switching between the two
  large Whisper models now peaks at one model's VRAM (2750 MiB) instead
  of two (4725 MiB).

- The free-VRAM check before a Whisper GPU load uses measured numbers
  (MCC-207). It now allows 1250 MiB on top of the weights for the GPU
  runtime and decoding, up from 400 MiB, so `distil-small.en` needs about
  1.6 GB free and `large-v3-turbo` about 2.8 GB. With the old figure
  every estimate was 29–45% below the measured peak, so a nearly full card
  could pass the check and then run out of memory mid-load.

### Security

- Transcribed text is no longer written to the logs by default — dictation
  can contain passwords or personal details, and logs persist in plaintext.
  Only character counts are logged now; set `logging.log_transcripts: true`
  to opt back in to full transcript logging. A configured log file is also
  restricted to owner-only permissions (0600) (MCC-38).

### Removed

- The Moonshine engine ([MCC-260](https://linear.app/mcclish-products/issue/MCC-260)).
  Parakeet replaces it. A config that selects it moves to the default engine,
  with one notice, and `./update.sh` uninstalls its packages and offers to
  delete its models. To keep using it, stay on the version before this change:
  `git checkout 3a04346 && ./install.sh`.
- The Vosk engine, and with it the installer's first menu
  ([MCC-260](https://linear.app/mcclish-products/issue/MCC-260)). It was the least
  accurate engine, by its own description. Live typing runs on the GPU engine or
  on sherpa. **If you pipe answers into `./install.sh`, drop the first one:** it
  now asks only for the model. To keep Vosk: `git checkout 3a04346 &&
  ./install.sh`.
- The sherpa-onnx engine ([MCC-260](https://linear.app/mcclish-products/issue/MCC-260)).
  Live typing with `transcribe_cpp` replaces it: it types word by word instead
  of after each pause, and got 4.0% of words wrong on the reference recordings
  against sherpa Kroko's 7.6%. **Live typing now needs a Vulkan GPU.** To keep
  sherpa: `git checkout 3a04346 && ./install.sh`.
- The Whisper engine, with CTranslate2 and the NVIDIA CUDA path
  ([MCC-260](https://linear.app/mcclish-products/issue/MCC-260)). Parakeet on
  Vulkan runs on NVIDIA GPUs too, three to five times faster than Whisper
  `large-v3-turbo` did on the reference GPU. Whisper typed slightly more
  accurately there: 2.9% of words wrong against 3.4%. It was also the engine
  with the most languages. To keep it:
  `git checkout 3a04346 && ./install.sh`.
- Parakeet on onnxruntime, the last engine besides transcribe.cpp
  ([MCC-260](https://linear.app/mcclish-products/issue/MCC-260)), with the
  settings `stt.parakeet` and `stt.onnx`. **Verbal Code now understands English
  only:** the multilingual v3 model went with it, and so did the small 110M
  model. On a machine without a GPU, dictation gets slower for long clips: 165 /
  617 ms for a 3.8 / 15 s clip against 185 / 458 ms, with 1.1 GB of RAM, but
  fewer words wrong (3.2% against 4.7%). To keep it:
  `git checkout 3a04346 && ./install.sh`.

### Fixed

- The dictionary keeps the ending of a name: "Kaeden's" and "Kaedens" were
  typed "Kaeden" ([MCC-262](https://linear.app/mcclish-products/issue/MCC-262)).
- The dictionary's fuzzy matching no longer changes ordinary English words
  that are spelled much like a term. Correcting a long dictation against 500
  terms takes about 3 ms instead of 530 (MCC-262).
- `./uninstall.sh` really frees the space of the Hugging Face models it deletes
  (MCC-260). Newer versions of the download library keep the data in a store
  that all models share, so deleting a model's folder left its data behind.
- Text typed while the hotkey is held no longer ends the recording
  ([MCC-256](https://linear.app/mcclish-products/issue/MCC-256)). xdotool's
  simulated keys looked like letting go of the hotkey. While live text is typed,
  the app now reads the real keyboards' state (X11, transcribe_cpp engine).
- The installer works on a new system whose package lists were never
  refreshed: it no longer picks the old indicator package there, and it runs
  `apt-get update` before installing. A package that was removed but not purged
  counts as missing (MCC-258).
- Switching to an engine your config had no section for no longer moves the
  comments of the next section below the new one (MCC-255).
- "hello new line" lost its line break in GTK editors and LibreOffice on Mint
  27, where `xdotool type` sends a line break as the Linefeed key, which they
  ignore. With `method: "auto"` a line break at the end is now the Return key
  ([MCC-251](https://linear.app/mcclish-products/issue/MCC-251)).

- Quiet last words are no longer deleted by the silence trim
  ([MCC-248](https://linear.app/mcclish-products/issue/MCC-248)). The end of
  a recording was cut 150 ms after the last frame above the fixed
  `vad.trim_threshold_db` (-40 dBFS), so words spoken more softly at the end
  of a sentence never reached the engine. The end is now judged against the
  recording's own noise floor: 500 ms after the last frame 10 dB above it,
  and at least 1 s after the last frame above the threshold. The start and
  the "no speech" check still use the threshold. On the last-words set,
  quiet last words now reach the text in 78–85% of recordings instead of
  10–15%. WER on the personal set is the same or better on every engine.

- The last word of a dictation is no longer clipped when the hotkey is
  released while it's still being spoken
  ([MCC-247](https://linear.app/mcclish-products/issue/MCC-247)). The
  microphone keeps recording for `audio.release_tail_ms` (default 300 ms,
  `0` turns it off) after the release. That also catches the capture block
  in progress and the ~100 ms of audio still on its way from the
  microphone. The tray shows "processing" at the release, and a new press
  during the tail ends it early without losing either dictation's audio.
  **Every dictation's latency grows by the tail, 300 ms by default.** On the
  last-words set, a release 100 ms early now keeps the last word in 83–88%
  of the recordings, up from 61–68%.

- Saying "comma" typed three commas (`code base,,, run a test`), and "period"
  at the end of a sentence typed `,..`, on engines that punctuate on their own,
  most of all Parakeet on the GPU (`transcribe_cpp`): the engine writes marks
  around the command word, and those stayed beside the command's mark. A spoken
  command now types exactly one mark, its own, in place of whatever the engine
  wrote directly before and after it. "new line" and "new paragraph" leave no
  stray mark around the break, and when the engine's dropped period had
  capitalised the next word, that capital goes too ("First, finish", not
  "First, Finish"; "I", acronyms, names with another capital, days and months
  keep theirs). A spoken ellipsis still types `...`, an ellipsis the engine
  wrote is kept, and text without spoken commands is unchanged. When live
  typing splits a command across two segments, the second segment's leading
  mark is dropped. On the personal dictation set this changes how 21 of 50
  transcribe_cpp dictations type, every change a fix; typed WER, which counts
  words, is unchanged
  ([MCC-245](https://linear.app/mcclish-products/issue/MCC-245)).

- The tray icon's tooltip says "Verbal Code" instead of "__main__.py"
  ([MCC-244](https://linear.app/mcclish-products/issue/MCC-244)). The tray
  names the program (`GLib.set_prgname("verbal-code")`,
  `set_application_name("Verbal Code")`) before GTK starts, and gives the
  indicator a title. Its windows, the window list and notifications take
  the name from the same constant, `verbal_code.APP_NAME`. The indicator id,
  the menu and how the app is launched are unchanged, so `update.sh`,
  `uninstall.sh` and `--doctor` still find it.

- Wayland sessions, now fully supported by Cinnamon on Linux Mint 27, are
  set up and explained (MCC-219). Run from a Wayland session, `install.sh`
  and `update.sh` install `ydotool`, which types into native Wayland
  windows (`xdotool` reaches only XWayland ones). They also print a line
  for anything still missing: the `input` group (`sudo usermod -aG input
  $USER`) and the ydotool daemon (`systemctl --user enable --now
  ydotool`). While the ydotool daemon isn't running, a dictation
  now fails with a notification that gives the command to start it,
  instead of a generic error. It types again as soon as the daemon runs,
  without restarting Verbal Code. When the Wayland hotkey can't read the
  keyboard, the tray turns to the error state and a desktop notification
  names the group and the command, instead of a log line nobody sees.

- Whisper on an AMD GPU works with Ubuntu's own ROCm packages, as on Linux
  Mint 27 (MCC-218). GPU detection finds the ROCm libraries wherever the
  loader does (`/usr/lib/x86_64-linux-gnu` as well as `/opt/rocm/lib`),
  and skips loader-cache entries for files an OS upgrade removed.
  `--doctor` and the installer name the packages for the running release:
  Ubuntu's archive names on Mint 27 (`sudo apt install rocminfo
  libamdhip64-7 libhipblas3 libhiprand1`), AMD's repository on Mint 21
  and 22. Messages ask for ROCm 7, not 7.2+: the pinned CTranslate2 wheel
  runs on Ubuntu's ROCm 7.1. `--doctor` notes that Ubuntu's rocBLAS is
  built without hipBLASLt. On an RX 9060 XT, Whisper large-v3-turbo then
  takes about 2.2 times as long as with AMD's ROCm 7.2 (833 ms against
  362 ms for 3.8 s of speech) and uses about 500 MB less RAM. The
  launcher adds `/opt/rocm/lib` to `LD_LIBRARY_PATH` only while that
  directory holds the HIP runtime.

- The `verbal-code` launcher says why it can't start (MCC-220). When its
  venv is missing, or was built for a Python the system no longer runs,
  it prints one line with the cause and the exact command that repairs
  it (`cd <checkout> && ./update.sh`, or `./install.sh`) and exits 1.
  Without a terminal, as when started from the menu or at login, the same
  message appears as a desktop notification. The check is plain bash and
  adds no noticeable delay. The install stamp now also records the
  checkout (`repo=`).

- `update.sh` and `install.sh` repair an install that an OS upgrade broke
  (MCC-217). After Linux Mint 22 → 27, the venv was still built for Python
  3.12 while the system had only 3.14, so nothing in it imported.
  `update.sh` reported "No Verbal Code installation found", and
  `install.sh` reused the broken venv. Both now say what they found ("The
  existing install was built for Python 3.12, which this system no longer
  has. Rebuilding it for Python 3.14.") and rebuild the venv. The rebuild
  keeps the installed optional engines and the recorded GPU backend, never
  touches user data, and puts the old venv back if it fails. If the ROCm
  build can't be put back during a rebuild, Whisper falls back to the CPU
  with a warning instead of rolling back to a venv that can't run. A cached
  CTranslate2 wheel for the old Python isn't reused, and directories in the
  wheel cache no longer break its cleanup.

- Parakeet transcribed nothing after a fresh model download (MCC-222).
  Between 12 and 17 December 2026 the upstream ONNX exports of Parakeet
  0.6B v2 and v3 were replaced, and onnx-asr decodes the new files to
  empty or garbled text. Each Parakeet model now downloads and loads a
  pinned Hugging Face commit, the last good revision, so an upstream
  change can't alter what the app runs. A model already cached at that
  commit loads without the network.

- Python 3.14, the Python of Linux Mint 27 (MCC-216). Every dependency,
  both optional engines included, installs on it, and the test suite passes.
  CI now runs on Python 3.10, 3.12 and 3.14. When an optional engine
  (moonshine, vosk) has no build for the running Python, `install.sh` and
  `update.sh` skip it with a one-line warning instead of failing. The
  `brotli` and `filelock` pins stay: Mint 27's `filelock` 3.20.3 is still
  too old for huggingface_hub. They are now in `requirements.txt` too.

- Model downloads no longer print `BaseFileLock.__del__` tracebacks
  (MCC-214). The venv now gets its own `filelock` 3.24 or later instead of
  Mint's 3.13.1, which is too old for the `fallback_to_soft` argument
  huggingface_hub passes. The system package isn't touched.

- `./install.sh` no longer prints pip's `ERROR: pip's dependency resolver
  does not currently take into account ...` for conflicts between other
  programs' Python packages. The venv sees the system's packages, so on
  Linux Mint 22 pip reported the distro's own yt-dlp / websockets mismatch
  as if the install had failed. The installer, `./update.sh`, the GPU
  backend step and `verbal-code --doctor --fix` now check only Verbal
  Code's own dependencies. Unrelated conflicts get one note saying
  Verbal Code isn't affected. They never roll back the GPU backend or
  fail an update. A conflict in Verbal Code's own dependencies still
  stops the install, and rolls an update back (MCC-202).
- A dictionary file that isn't valid JSON (or has the wrong shape) no
  longer stops Verbal Code from starting. It runs without the dictionary,
  logs a warning, and refuses to save over the file so nothing in it is
  lost (MCC-200).
- A non-interactive `./uninstall.sh` without `--force` used to exit at
  the first prompt with no explanation. It now says to use `--force`, and
  still changes nothing (MCC-200).
- Verbal Code failed to start on Python 3.10, the oldest supported
  version and Ubuntu 22.04's default: the dictionary module imported
  `datetime.UTC`, which only exists from Python 3.11. Found by the new CI
  (MCC-199).

- Fuzzy dictionary matching no longer swallows a neighbouring word. With a
  multi-word variant in the dictionary, "at liatrio" was close enough to
  the term "liatrio" to be replaced whole, dropping the "at". Fuzzy matches
  now compare only phrases with the same number of words (MCC-192).

- Model downloads from Hugging Face could crash with `TypeError: process() takes no keyword arguments` on systems with
  Linux Mint's `python3-brotli` 1.1, which the venv picks up from the system
  site-packages. Brotli 1.2 is now a pinned dependency (MCC-130).

- uninstall.sh now removes every Whisper model it can find in the Hugging
  Face cache. It used to match only `Systran/faster-whisper-*`, leaving the
  distil models (including the old default `distil-small.en`),
  `distil-large-v3.5` and `large-v3-turbo` behind — several GB (MCC-127).

- Switching models from the tray now unloads the previous model as soon as
  the new one is in place, instead of leaving its memory to the garbage
  collector; a failed or cancelled switch unloads whatever it had loaded.
  A switch that finishes loading while a dictation is still being
  transcribed is now cancelled too (previously only while recording),
  since the old model is unloaded once the switch commits (MCC-125).

- uninstall.sh now matches only the launcher's exact interpreter invocation
  (`verbal-code/venv/bin/python -m verbal_code`) when stopping running
  instances, instead of the broad `python.*verbal_code` pattern that could
  kill unrelated processes — an editor's language server, a pytest run, or
  any tool whose command line mentioned the repo (MCC-46).

- An unknown `stt.engine` value (e.g. a typo like "wisper") now fails
  startup with a clear error listing the valid engines, instead of silently
  falling back to the Whisper backend (MCC-45).

- A dictation started while a tray model switch was still loading no longer
  gets its transcriber swapped out mid-session: the swap now commits under
  the dictation lock and is cancelled (with a notification) if recording
  began during the load, and the in-memory config is only modified when the
  swap actually commits (MCC-44).

- The clipboard-paste injector no longer clobbers the clipboard: non-text
  content (images, file copies) and unreadable/empty clipboards skip the
  restore instead of being replaced with an empty string, and anything the
  user copies during the paste settle window wins over the restore
  (MCC-43).

- With `stt.streaming_enabled: true` and an engine whose partials are
  revisable (Whisper/Moonshine), the streaming thread no longer runs at
  all: it re-transcribed the entire session every 1.5s — O(n²) CPU over a
  dictation — only to produce debug-log lines, since the injected text
  always came from the batch pass on release anyway. Live streaming still
  works unchanged with the vosk engine (MCC-42).

- Recordings are now capped by `audio.max_seconds` (default 300, 0 to
  disable): a toggle-mode dictation left running no longer grows the
  in-memory audio buffer without bound (~3.8 MB/min). Hitting the cap stops
  the recording with a notification and transcribes what was captured
  (MCC-41).

- Switching models from the tray or saving a hotkey no longer destroys the
  comments in config.yaml: config rewrites now round-trip through
  ruamel.yaml (new dependency), are written atomically (temp file +
  rename, so a crash can't truncate the config), and are serialized behind
  a lock so concurrent saves can't lose each other's changes (MCC-40).

- A failed injection (xdotool/ydotool/xclip error or timeout) now raises and
  surfaces the error tray state and notification instead of silently
  reporting success while the dictated text was lost. The hybrid injector
  falls back to typing when a clipboard paste fails, and a paste-keystroke
  failure leaves the dictated text on the clipboard so it can be recovered
  with a manual paste (MCC-39).

### Added

- `./update.sh` upgrades an existing install in place, without an
  uninstall. It builds the current checkout (`--pull` fast-forwards it
  first), stops a running Verbal Code, and replaces only the application
  files: the venv's packages, the launcher, the desktop entry and the icon.
  It restarts the app afterwards, unless you pass `--no-restart`. Your
  config, saved hotkeys and model, dictionary, logs and downloaded models
  are never touched; the script checksums them and confirms they're
  unchanged. A failed build changes nothing. A failed or interrupted deploy
  rolls back to the previous version. The summary shows the old and new
  version and commit, and `--dry-run` shows what would change (MCC-193).
- `install.sh` now builds the package before it installs anything, so a
  broken build stops the install with a clear error. It also prints the
  version and commit it installed (MCC-193).

- Spoken email addresses and URLs are typed in written form: "ryan at
  example dot com" becomes `ryan@example.com`, and "github dot com slash
  anthropics" becomes `github.com/anthropics`. Say "begin address" …
  "finish address" to mark an address explicitly. Addresses in ordinary
  dictation are also recognised, but only when they end in a known TLD or
  start with a protocol, so prose such as "look at that" is left alone.
  Configure or disable this under the new `address` config section
  (MCC-189, MCC-190).

- Inside an address, names can be spelled letter by letter ("r y a n at
  example dot com") or with the phonetic alphabet ("romeo yankee alpha
  november"). Also supported: "b as in bravo", "capital r" for an
  uppercase letter in a URL path, and spoken digits ("k two f s a" →
  `k2fsa`). Parakeet's hyphenated spelling (`R-Y-N`) is recognised too
  (MCC-191).

- Dictionary entries can be marked as a domain or address term. Next to an
  address, these terms are tried first, also match with the spaces removed
  ("lia trio" → `liatrio`), and are typed lowercase. A variant such as "lee
  at treo" repairs a domain the model split up before address conversion
  sees the stray "at". A name you spell inside an address is added as a
  disabled 🔤 *spelled* candidate, so enabling it once saves spelling it
  again (`address.suggest_spelled_terms`) (MCC-192).

- install.sh now downloads the speech model during installation, so the
  first dictation doesn't wait on a ~660 MB download. Its model menu
  defaults to Parakeet TDT 0.6B v2 and offers Parakeet v3 (multilingual),
  the new Parakeet TDT-CTC 110M (English, ~140 MB, for slower CPUs), any
  other installed engine's model, or skipping the download; the choice is
  saved to the config. On a re-run the default keeps the current model, and
  a model already in the cache isn't downloaded again. A failed download
  only warns: the app fetches the model on first start. New
  `verbal-code --list-models`, `--set-model ENGINE MODEL` and
  `--download-model` do the same from the command line (MCC-130).

- README "Logging" section: enabling `logging.file`, the
  `dictation_latency_ms` log format, the tray's Logging... window, using the
  latency entries for tuning, and troubleshooting. The config template now
  explains `logging.file` (MCC-129).
- `scripts/benchmark_cpu.py`: compares every installed engine/model on the
  local CPU — cold load, latency on release, real-time factor, peak RSS per
  model, and WER against an optional reference — over recorded or supplied
  WAV clips. Engines that aren't installed or fail to load are reported and
  skipped (MCC-126).

- Two new speech engines, selectable via `stt.engine` and the tray's Model
  menu (MCC-119):
  - **parakeet** — NVIDIA Parakeet TDT 0.6B (v2 English, v3 multilingual)
    running INT8 on onnxruntime via onnx-asr. Batch on hotkey release with
    punctuation and capitalisation; recordings over 25s are split at the
    quietest point near each boundary rather than mid-word (MCC-120).
  - **sherpa** — sherpa-onnx streaming transducers (Kroko Zipformer,
    Nemotron 0.6B) for true live dictation with `stt.streaming_enabled:
    true`: each utterance is typed, punctuated and capitalised, as soon as
    a pause ends it. Models download on first use from the sherpa-onnx
    GitHub releases and are verified against a pinned SHA-256 before being
    unpacked into `~/.cache/verbal-code/sherpa-onnx/` (MCC-121).

- New tray "Logging..." window showing the hotkey-release-to-injection
  latency measurements (`dictation_latency_ms=`, MCC-30) recorded in the
  configured log file — a filtered, read-only view rather than the full
  application log, with a Refresh button. Shows a placeholder if
  `logging.file` isn't configured or no entries have been logged yet
  (MCC-58).

- New tray "Dictionary..." window for viewing and managing dictionary
  entries: search by term or variant, sortable columns, add/edit terms and
  their variants, toggle enabled/disabled, and delete (with confirmation).
  Auto-learned entries are marked with a ✨ indicator. There's no review
  queue for pending auto-learned candidates yet — that depends on MCC-56,
  which is deliberately deferred, so every entry shown here is already
  active. Renaming a term isn't supported; the term is the store's
  identity (MCC-57).

- Dictionary corrections are now applied to transcribed text before
  injection: known misheard variants are replaced with the canonical term
  exactly, and anything close enough (fuzzy-matched, configurable via
  `dictionary.fuzzy_threshold`) is corrected too, so every mishearing
  doesn't need to be anticipated as a variant up front. Runs for both batch
  and live-streaming injection paths, before punctuation commands and
  capitalization; disabled entries are skipped, and an empty dictionary is
  a no-op. New `dictionary:` config section (`enabled`, `fuzzy_threshold`,
  `path`) (MCC-55).

- New `verbal_code.dictionary` module: a persisted store of user-defined
  custom terms (names, jargon, acronyms) for correcting transcription
  output, backed by `~/.config/verbal-code/dictionary.json` with atomic
  writes. Supports add/update/delete/lookup; matching is case-insensitive
  and supports multi-word phrases, while the canonical term's casing is
  preserved on output. Data layer only — applying corrections during
  transcription and a management UI are tracked separately (MCC-54).

- Regression tests prove the selected transcription model survives a
  restart: the tray quick-switch's save round-trips through `load_config()`
  exactly like a fresh start would, unrelated config sections are preserved,
  and a missing config file is created on first switch. The persistence
  itself already worked (MCC-16); this closes the gap in coverage (MCC-33).

- Every completed dictation logs its hotkey-release→text-on-screen latency as
  `dictation_latency_ms=<value>` at INFO, for performance monitoring
  (MCC-30).

- Test coverage grew from 23 to 158 tests, now spanning transcriber stream
  gating and delta logic, Vosk streaming, silence trimming, audio-capture
  buffering, hotkey capture/dispatch, injector routing, config validation,
  and the app's dictation, model-switch, and live-streaming orchestration
  (MCC-25).

- Tray menu shows the active engine/model and offers a Model submenu for
  switching between installed engines' models on the fly; the choice loads in
  the background and persists to the config file (MCC-16).

- Spoken punctuation and formatting commands ("period", "comma", "question
  mark", "new line", "new paragraph", ...), with automatic capitalisation of
  sentence starts; disable with `injection.punctuation_commands: false`
  (MCC-15).

- Automatic clipboard paste for long dictations (`injection.clipboard_threshold`,
  default 100 characters): short fragments are still typed, long ones land
  instantly via the clipboard (MCC-14).

- Toggle-to-dictate mode (`hotkey.mode: "toggle"`): press the hotkey once to
  start recording and again to stop, alongside the default push-to-talk
  (MCC-13).

- Wayland support: on a Wayland session, global hotkeys are read via an evdev
  listener (requires membership in the `input` group) and injection prefers
  ydotool automatically (MCC-12).

- Live streaming injection with the Vosk engine: each utterance is typed into
  the focused window as it finalises, and hotkey release just flushes the last
  utterance — no duplicate batch pass (MCC-11).
- Modifier-only hotkey combos (e.g. Alt+Ctrl+Super): the hotkey dialog captures
  them on key release, and the listener accepts a modifier as the trigger key
  (MCC-26).
- Moonshine STT engine (`stt.engine: moonshine`) — fast English-only ASR on
  onnxruntime, no torch required.
- Energy-based silence trimming before batch transcription
  (`vad.trim_silence`, `vad.trim_threshold_db`); a silent recording now skips
  transcription entirely (MCC-7).
- Startup validation of numeric config values (sample rate, chunk size, beam
  size, batch size, injection delay, trim threshold) with errors that name the
  offending key (MCC-8).
- This changelog (MCC-17).

### Changed

- `uninstall.sh` and `update.sh` only stop the Verbal Code that belongs to
  the current `HOME`, so a scratch-`HOME` test run never stops the real
  instance (MCC-193).

- uninstall.sh now keeps your custom dictionary (`dictionary.json`, or the
  file named by `dictionary.path`) so a reinstall picks it up — curated terms
  take time to build. Everything else is still removed; the output says where
  the dictionary was kept. Pass `--purge` to delete the dictionary as well.
  install.sh reports when it finds an existing dictionary (MCC-128).

- install.sh's engine menu now offers only the optional extras (moonshine,
  vosk; default none), since parakeet, sherpa and whisper are always
  installed. Everything installs through the package and its extras, so the
  version pins in pyproject.toml apply (previously core and engine packages
  were installed unpinned). The installer also installs ruff and warns when
  a running instance needs a restart to pick up the update (MCC-127).

- The template config (copied by install.sh on a fresh install) now
  defaults to the parakeet engine, with the sherpa live-streaming preset
  documented alongside it. New optional `stt.cpu_threads` (1-256) sets
  inference threads for parakeet, sherpa, and whisper; unset means one per
  physical core. Existing configs are unchanged, and a config without
  `stt.engine` still uses whisper (MCC-123).

- Whisper now runs one CTranslate2 thread per physical CPU core (6 on a
  Ryzen 5 5600G) instead of CTranslate2's default of 4: about 11-13% lower
  latency across distil-small.en, distil-medium.en, and distil-large-v3.5 on
  that CPU. `distil-medium.en` and `distil-large-v3.5` were added to the
  tray's Whisper models (MCC-122).

- New core dependencies `onnx-asr[cpu,hub]` (NVIDIA Parakeet TDT models on
  onnxruntime, which faster-whisper already pulls in) and `sherpa-onnx`
  (true live-streaming transducers), groundwork for the Parakeet and
  sherpa engines. Both are hard dependencies rather than extras — together
  they add ~45 MB — so every install can offer the new engines in the tray.
  Moonshine stays on the optional `useful-moonshine-onnx` extra (MCC-118).

- Dependencies carry upper bounds (next major version) in requirements.txt
  and pyproject.toml so an incompatible release can't break an install
  (MCC-24).

- The tray prefers the maintained AyatanaAppIndicator3 library, falling back
  to the deprecated AppIndicator3 where Ayatana isn't available; install.sh
  installs whichever the distribution ships (MCC-23).

- Audio capture stores each chunk once: the streaming consumer walks the
  session buffer with a read cursor instead of a second queue (MCC-22).

- Default whisper `beam_size` lowered from 5 to 2 — roughly half the CPU
  latency with negligible accuracy loss on short dictations; set
  `stt.whisper.beam_size: 5` to restore the old behaviour (MCC-19).

- The default hotkey is `super+alt+space` everywhere; the code fallback
  previously disagreed with config.yaml and the README (MCC-5).
- `validate_config()` runs before the `--test-audio` / `--test-transcribe` /
  `--test-inject` diagnostic modes, so a missing STT package produces the
  friendly install hint instead of a traceback (MCC-6).
- `logging.file` is sanitized before use: `~` expands, symlinks and
  directories are refused, and an unusable path degrades to console-only
  logging instead of crashing (MCC-9).
- `--test-audio` writes its WAV through `tempfile.mkstemp` instead of a fixed
  `/tmp` path (MCC-10).
- Whisper batch transcription runs through faster-whisper's
  `BatchedInferencePipeline` with the built-in Silero VAD filter; the default
  model is `distil-small.en`.

### Fixed

- A malformed saved hotkey in config.yaml (wrong types, unknown modifier
  names) now falls back to the default combo with a warning instead of
  breaking startup; saved hotkeys are validated once and used consistently
  by the listener, ready banner, and hotkey editor (MCC-32).

- Streaming thread lifecycle: stop state is initialised (shutdown previously
  raised `AttributeError`), the per-session thread is joined on dictation stop
  instead of spinning forever, and queued audio is drained on stop so the tail
  of a dictation isn't lost (MCC-11).
- Streaming loop re-transcribed the entire buffer on every audio chunk,
  growing CPU cost quadratically with utterance length (P0).
- Streaming inference ran during recording even though its output was
  discarded (P0).
- Hotkeys combining Ctrl with a letter never activated on X11 (P0).
- Clipboard injection restored the clipboard before slow applications
  processed the paste (P0).
- `injection.delay_ms` is per keystroke, not a one-time delay; the shipped
  default is now 0 and the semantics are documented (P0).
- Non-16 kHz `audio.sample_rate` with the whisper engine silently produced
  garbled transcriptions; it is now rejected at startup (P0).
- `app.stop()` leaked the streaming thread (P1).

### Removed

- The torch/torchaudio dependency (~2 GB): voice-activity detection uses
  faster-whisper's bundled ONNX Silero VAD, and `install.sh` now uninstalls
  torch from existing venvs on upgrade (MCC-18).
- `BACKLOG.md` — the backlog moved to Linear.

## [0.1.0] - 2026-08-26

Initial development, built as vertical slices (specs 00–12 in `specs/`).

### Added

- Push-to-talk dictation for Linux Mint/X11: hold a global hotkey, speak,
  release, and the transcribed text is injected into the focused window
  (slices 00–04).
- Audio capture via sounddevice with per-session buffering (slice 01).
- Whisper transcription through faster-whisper (slice 02).
- Text injection via xdotool typing simulation with clipboard-paste fallback,
  plus a ydotool injector for future Wayland use (slice 03).
- Global hotkey listener built on pynput (slice 04).
- Vosk as a lightweight alternative STT engine (slice 05).
- Streaming transcription machinery (slice 06).
- System tray indicator with status states and notifications (slice 07).
- Silero voice-activity detection integration (slice 08).
- `install.sh` guided installer, launcher script, and `--list-devices` /
  `--test-audio` / `--test-transcribe` / `--test-inject` diagnostics
  (slice 09).
- `uninstall.sh` (slice 10).
- Application menu desktop entry and icon (slice 11).
- In-app hotkey editor dialog reachable from the tray menu (slice 12).
