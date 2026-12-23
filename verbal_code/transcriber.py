import contextlib
import gc
import glob
import json
import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Generator
from typing import Any, NamedTuple

import numpy as np

logger = logging.getLogger("verbal_code")

_DEFAULT_SAMPLE_RATE = 16000
_STREAM_INTERVAL_SECONDS = 1.5
_VOSK_PCM_CHUNK_SIZE = 4000
# Moonshine accepts 0.1s–64s per call; split long recordings into 30s windows.
_MOONSHINE_CHUNK_SECONDS = 30
_MOONSHINE_MIN_SECONDS = 0.1
# Parakeet's FastConformer attention is tuned for segments up to ~25-30s;
# longer recordings are cut at quiet points into windows of at most this.
_PARAKEET_CHUNK_SECONDS = 25
# transcribe_cpp takes audio of any length, with peak VRAM growing with it
# (RX 9060 XT: 846 MiB at 25 s, 905 at 30 s, 1160 at 45 s, 1961 at 300 s).
# Cutting a 26-27 s utterance at 25 s lost words: typed WER on the personal
# set rose from 3.2% to 3.7% (MCC-243). 30 s keeps every utterance in that
# set whole and the peak under 1000 MiB.
TCPP_CHUNK_SECONDS = 30
_PARAKEET_MIN_SECONDS = 0.1


class ParakeetExport(NamedTuple):
    """An onnx-asr-format Parakeet export, pinned to one Hugging Face commit."""

    onnx_asr_model: str  # the name or type load_model() gets with the path
    repo: str
    revision: str


# Every catalog Parakeet model loads from a pinned commit (MCC-222), never
# from "main": a model download must not change what the app runs. The two
# 0.6B repos were re-exported on 2026-12-12..17, and onnx-asr 0.12 and 0.13
# both decode the new int8 files to empty or garbled text; these are the
# last revisions before that (2026-02-17). Move a revision only after a
# real transcription test (scripts/benchmark_cpu.py with a reference text).
# onnx-asr has no name for the 110M model, so it loads by type.
PARAKEET_EXPORTS: dict[str, ParakeetExport] = {
    "nemo-parakeet-tdt-0.6b-v2": ParakeetExport(
        "nemo-parakeet-tdt-0.6b-v2", "istupakov/parakeet-tdt-0.6b-v2-onnx",
        "adf8a747f5575a5305f17542fba5c695b2adea18"),
    "nemo-parakeet-tdt-0.6b-v3": ParakeetExport(
        "nemo-parakeet-tdt-0.6b-v3", "istupakov/parakeet-tdt-0.6b-v3-onnx",
        "96a516af41686ac16739edcdf3f3292d8cab5789"),
    "nemo-parakeet-tdt_ctc-110m": ParakeetExport(
        "nemo-conformer-tdt", "OpenVoiceOS/nvidia-parakeet-tdt_ctc-110m-onnx",
        "40cd0e28e787fc8a2635abf5258e0f886b5304a9"),
}


def parakeet_files(quantization: str | None) -> list[str]:
    """The files one quantization of a Parakeet TDT export needs (onnx-asr's
    names), as snapshot_download allow_patterns. ``?data`` matches a float
    model's external weights, ``.onnx.data`` or ``.onnx_data``."""
    suffix = f".{quantization}" if quantization else ""
    models = [f"encoder-model{suffix}.onnx", f"decoder_joint-model{suffix}.onnx"]
    return ["config.json", "vocab.txt", *models, *(f"{m}?data" for m in models)]

# Silence appended before input_finished() so the transducer emits the
# trailing tokens still inside its lookahead window when the stream ends.
# Measured on the Kroko Zipformer: 0.6s (sherpa's usual example value)
# dropped the last words of an utterance that followed a mid-stream endpoint
# reset; 1.5s was the shortest padding that never did.
_SHERPA_TAIL_PADDING_SECONDS = 1.5
_PCM_MAX_AMPLITUDE = 32767
_PCM_MIN_AMPLITUDE = -32768
_SYSFS_CPU_ROOT = "/sys/devices/system/cpu"


def physical_core_count(sysfs_root: str = _SYSFS_CPU_ROOT) -> int:
    """Return the number of physical CPU cores, ignoring SMT siblings.

    ONNX Runtime and CTranslate2 inference saturates a core per thread, so
    running one thread per *physical* core is the sweet spot; SMT siblings
    share execution units and add contention rather than throughput.
    ``os.cpu_count()`` reports logical CPUs (12 on a 6-core Ryzen 5 5600G),
    so cores are counted from the sysfs topology instead, falling back to
    ``os.cpu_count()`` where that isn't readable.
    """
    cores: set[tuple[str, str]] = set()
    for topology in glob.glob(os.path.join(sysfs_root, "cpu[0-9]*", "topology")):
        try:
            with open(os.path.join(topology, "physical_package_id")) as f:
                package = f.read().strip()
            with open(os.path.join(topology, "core_id")) as f:
                core = f.read().strip()
        except OSError:
            continue
        cores.add((package, core))
    return len(cores) or os.cpu_count() or 4


class TranscriberBase(ABC):
    """Abstract interface for speech-to-text backends."""

    #: True when :meth:`transcribe_stream` yields only *final* text that the
    #: engine will never revise, making it safe to inject as it arrives.
    #: Engines whose partials are revisable (Whisper re-decodes the whole
    #: buffer each interval) must leave this False.
    supports_live_streaming: bool = False

    @abstractmethod
    def load_model(self) -> None:
        """Load the model into memory.  May take several seconds on first call."""
        ...

    @abstractmethod
    def transcribe_batch(self, audio: np.ndarray) -> str:
        """Transcribe a complete float32 audio array and return the text."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset any internal state between dictation sessions."""
        ...

    def transcribe_stream(self, chunk: np.ndarray) -> Generator[str]:
        """Accumulate ``chunk`` and yield incremental text when available.

        The default implementation yields nothing; engines without streaming
        support fall back to batch transcription on hotkey release.
        """
        return
        yield  # unreachable — turns this method into a generator

    def stream_finalize(self) -> str:
        """Return text for audio still buffered when the stream ends."""
        return ""

    def unload_model(self) -> None:
        """Release the loaded model so its memory can be reclaimed.

        The default does nothing; engines that hold a model override it.
        """
        return

    def is_model_downloaded(self) -> bool:
        """Return True when the model files are already on disk.

        The default can't tell and returns False; :meth:`download_model` then
        does the work, and engines skip files they already have.
        """
        return False

    def download_model(self) -> None:
        """Fetch the model files so the first dictation doesn't wait on them.

        The default loads the model (every engine downloads on first load)
        and releases it again; engines that can download without loading
        override this.
        """
        self.load_model()
        self.unload_model()


# CTranslate2 compute types that run on CPU. A GPU fallback keeps an
# explicit one of these and otherwise uses int8.
_CPU_COMPUTE_TYPES = frozenset({"int8", "int8_float32", "int16", "float32"})
WHISPER_DEVICES = ("auto", "cpu", "cuda")
WHISPER_COMPUTE_TYPES = (
    "auto", "default", "int8", "int8_float32", "int8_float16", "int8_bfloat16",
    "int16", "float16", "bfloat16", "float32",
)
_DOCTOR_HINT = "Run 'verbal-code --doctor' for details."


# Approximate float16 weight size of each Whisper model in MiB (parameter
# count x 2 bytes), plus what decoding needs on top: the CUDA context,
# activations and the batched beams. Rough on purpose; the pre-check only
# has to catch a GPU that is clearly full (MCC-198). int8 halves the
# weights, float32 doubles them.
#
# The overhead is measured (MCC-207, RX 9060 XT, batch_size 8,
# scripts/benchmark_cpu.py --device cuda). Peak process VRAM: distil-small.en
# 1326 MiB, distil-large-v3.5 2675, large-v3-turbo 2845. The runtime context
# alone is ~620 MiB (idle VRAM minus weights) and decoding adds 390-560 MiB,
# so with the old 400 MiB allowance every estimate was 29-45% below the
# measured peak. 1250 MiB puts all three at or up to 20% above it.
_WHISPER_FP16_WEIGHTS_MIB: dict[str, int] = {
    "base.en": 150,
    "distil-small.en": 330,
    "small.en": 490,
    "distil-medium.en": 790,
    "distil-large-v3.5": 1510,
    "large-v3-turbo": 1620,
}
_WHISPER_WORKING_MIB = 1250
_UNKNOWN_MODEL_FP16_MIB = 1620


def whisper_vram_estimate(model: str, compute_type: str) -> int:
    """Bytes of free VRAM a Whisper model should have to load and decode."""
    weights = _WHISPER_FP16_WEIGHTS_MIB.get(model, _UNKNOWN_MODEL_FP16_MIB)
    if compute_type.startswith("int8"):
        weights //= 2
    elif compute_type == "float32":
        weights *= 2
    return (weights + _WHISPER_WORKING_MIB) * 1024 * 1024


# Peak host RAM a model needs while it loads and first runs, in MiB, beyond
# the app itself (MCC-209). From the MCC-207 baseline (peak PSS minus the
# ~130 MiB a bare process uses) where measured, else scaled from model size.
# Rough on purpose: the switch only has to tell "both fit" from "clearly not".
_HOST_PEAK_MIB: dict[tuple[str, str], int] = {
    ("parakeet", "nemo-parakeet-tdt-0.6b-v2"): 1250,  # measured: 1364 peak
    ("parakeet", "nemo-parakeet-tdt-0.6b-v3"): 1250,
    ("parakeet", "nemo-parakeet-tdt_ctc-110m"): 350,
    ("sherpa", "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06"): 100,
    ("sherpa",
     "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25"): 900,
    ("moonshine", "moonshine/base"): 600,
    ("moonshine", "moonshine/tiny"): 300,
    ("vosk", "vosk-model-small-en-us-0.15"): 300,
}
_UNKNOWN_HOST_PEAK_MIB = 1500
# transcribe_cpp on Vulkan (MCC-241), measured on the reference machine
# (RX 9060 XT, Mint 27): Parakeet TDT 0.6B v2 Q8_0 holds 707 MiB of VRAM in
# use, peaks at 905 MiB on a TCPP_CHUNK_SECONDS (30 s) piece (MCC-243; 770
# on the 21 s clip MCC-239 measured), and the whole process peaks at
# 138-143 MB of PSS (the weights are memory-mapped, MCC-239). The load requires the peak
# plus a margin to be free. On the CPU the worker holds the weights in RAM
# (1,100 MiB of PSS with 6 threads, MCC-260).
_TCPP_VRAM_PEAK_MIB: dict[str, int] = {"parakeet-tdt-0.6b-v2": 910,
                                       "parakeet-unified-en-0.6b": 910}
_TCPP_HOST_PEAK_MIB: dict[str, int] = {"parakeet-tdt-0.6b-v2": 150,
                                       "parakeet-unified-en-0.6b": 150}
_TCPP_VRAM_MARGIN_MIB = 128
_TCPP_CPU_HOST_PEAK_MIB = 1250


def tcpp_vram_need(model: str) -> int:
    """Bytes of free VRAM a transcribe_cpp model needs before it loads:
    its measured peak plus a margin."""
    return (_TCPP_VRAM_PEAK_MIB.get(model, 1024) + _TCPP_VRAM_MARGIN_MIB) * 1024 * 1024
# The CUDA runtime's own host allocation on the first GPU decode
# (MCC-207: ~650 MiB) plus slack.
_GPU_RUNTIME_HOST_MIB = 700


def model_footprint(engine: str, model: str, on_gpu: bool) -> tuple[int, int]:
    """(peak host RAM, VRAM) in bytes a model needs to load and run
    (MCC-209). Whisper on the GPU holds its weights in VRAM but still reads
    them into RAM while loading; on the CPU its int8 copy is built from the
    float16 file."""
    mib = 1024 * 1024
    if engine == "transcribe_cpp":
        if on_gpu:
            return (_TCPP_HOST_PEAK_MIB.get(model, 300) * mib,
                    tcpp_vram_need(model))
        return _TCPP_CPU_HOST_PEAK_MIB * mib, 0
    if engine == "whisper":
        weights = _WHISPER_FP16_WEIGHTS_MIB.get(model, _UNKNOWN_MODEL_FP16_MIB)
        if on_gpu:
            return ((weights + _GPU_RUNTIME_HOST_MIB) * mib,
                    whisper_vram_estimate(model, "float16"))
        # measured: distil-small.en int8 peaks at 564 MiB (430 over a bare
        # process) from 330 MiB of float16 weights
        return int(weights * 1.3) * mib, 0
    return _HOST_PEAK_MIB.get((engine, model), _UNKNOWN_HOST_PEAK_MIB) * mib, 0


def footprint_label(engine: str, model: str, on_gpu: bool) -> str:
    """``~1.3 GB RAM`` or ``~150 MB RAM, ~0.9 GB VRAM``: model_footprint
    as the tray's model menu shows it (MCC-241)."""
    host, vram = model_footprint(engine, model, on_gpu)
    text = f"~{_size(host)} RAM"
    return f"{text}, ~{_size(vram)} VRAM" if vram else text


def _size(nbytes: int) -> str:
    mb = nbytes / 1_000_000
    if mb < 1000:
        return f"{max(10, round(mb, -1)):.0f} MB"
    return f"{mb / 1000:.1f} GB"


# CPU threads for Whisper's non-GPU work (VAD, feature extraction) when the
# model runs on the GPU and stt.cpu_threads is unset (MCC-211). Measured on
# a 6-core Ryzen 5 5600G with large-v3-turbo: 2 and 6 threads gave the same
# latency (366/490 vs 364/485 ms) and PSS (1017 vs 1018 MiB), so the cap
# only leaves the other cores free.
WHISPER_GPU_CPU_THREADS = 2


class _Fallback:
    """Why Whisper is on CPU; ``warn`` when that's worth a WARNING and a
    tray notification (a GPU that should have worked) rather than INFO (no
    GPU at all); ``retry`` when the cause can clear by itself (low free
    VRAM), so the GPU is tried again after later dictations (MCC-206)."""

    def __init__(self, reason: str, warn: bool = False, retry: bool = False):
        self.reason = reason
        self.warn = warn
        self.retry = retry


class GpuRequiredError(RuntimeError):
    """``stt.whisper.gpu_required`` is on and the GPU can't be used: no CPU
    model is loaded, and the next load or dictation tries the GPU again."""


def cuda_device_count() -> tuple[int, str]:
    """(NVIDIA GPUs CTranslate2 can see, why none). Never raises: a broken
    CTranslate2 reads as zero devices."""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count(), ""
    except Exception as exc:  # noqa: BLE001 — any failure means "no GPU"
        return 0, f"{type(exc).__name__}: {_first_line(exc)}"


def _no_gpu_reason(error: str) -> _Fallback:
    """Why CTranslate2 sees no GPU. An AMD card is one Whisper can never use
    (MCC-257), so that notifies and names the engine that can."""
    from verbal_code import gpu

    if gpu.amd_gpu_present() and gpu.detect().vendor == "none":
        return _Fallback(gpu.AMD_WHISPER_REASON, warn=True)
    return _Fallback(f"no usable GPU ({error})" if error else "no usable GPU")


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


class WhisperTranscriber(TranscriberBase):
    """faster-whisper backed transcriber for push-to-talk dictation.

    Each dictation is transcribed in a single pass on release via
    :class:`~faster_whisper.BatchedInferencePipeline`, which segments the audio
    with Silero VAD and decodes the segments in parallel batches.  This is
    several times faster than a plain sequential ``transcribe`` on multi-segment
    audio and removes the need for a separate live-streaming pass.

    GPU use (MCC-197): ``device`` ``auto`` runs on a GPU CTranslate2 can see
    (NVIDIA only, MCC-257) and on CPU otherwise; ``cuda`` insists on the GPU
    but still falls back so dictation keeps working. Any GPU failure — while
    loading, warming up, or in the middle of a session — drops to CPU with
    one log line saying why;
    ``device``/``compute_type`` then report what is actually in use and
    ``fallback_reason`` the cause. A fallback for low free VRAM is retried
    (:meth:`retry_gpu`); any other cause stays on CPU for the session.
    ``gpu_required`` turns every fallback into :class:`GpuRequiredError`
    instead (MCC-206).
    """

    def __init__(
        self,
        model_size: str = "distil-small.en",
        device: str = "auto",
        compute_type: str = "auto",
        language: str = "en",
        beam_size: int = 2,
        batch_size: int = 8,
        initial_prompt: str = "",
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
        cpu_threads: int | None = None,
        device_index: int = 0,
        gpu_required: bool = False,
    ):
        self.model_size = model_size
        # What the config asked for; device/compute_type below are what runs.
        self.requested_device = device
        self.requested_compute_type = compute_type
        self.device = device
        self.compute_type = compute_type
        self.device_index = device_index
        # CTranslate2 defaults to 4 threads; one per physical core is faster
        # on anything bigger (6 on a Ryzen 5 5600G).
        self.cpu_threads = cpu_threads or physical_core_count()
        # On the GPU the CPU only runs the VAD and feature extraction, so
        # an unset stt.cpu_threads is capped there (MCC-211); an explicit
        # value is always used as given.
        self._threads_explicit = cpu_threads is not None
        self.language = language
        self.beam_size = beam_size
        self.batch_size = batch_size
        # faster-whisper expects None (not "") when there is no prompt.
        self.initial_prompt = initial_prompt or None
        self.sample_rate = sample_rate
        #: Never load a CPU model: a GPU failure raises GpuRequiredError.
        self.gpu_required = gpu_required
        #: Why a GPU-capable config is running on CPU, or None.
        self.fallback_reason: str | None = None
        #: Set when a fallback from the GPU deserves a tray notification and
        #: the app hasn't shown it yet; the app clears it (MCC-206). Any
        #: fallback on a machine with a usable GPU counts, under ``auto``
        #: too; a machine without a GPU under ``auto`` is not an error.
        self.fallback_notify = False
        #: The fallback was for low free VRAM: retry_gpu() may move back.
        self.gpu_retry_pending = False
        self._gpu_device: Any = None  # the GpuDevice in use, for the log line
        self._model: Any = None
        self._batched: Any = None
        self._lock = threading.Lock()
        # Held while the model is being replaced outside load_model (the GPU
        # retry) and around "is a model loaded?" checks, so a dictation or an
        # unload waits for the swap instead of racing it. Always taken
        # before _lock.
        self._load_lock = threading.RLock()
        self._stream_buffer: list[np.ndarray] = []
        self._stream_samples: int = 0
        self._last_transcribed_samples: int = 0
        self._last_stream_text: str = ""
        self._stream_interval_samples = int(_STREAM_INTERVAL_SECONDS * sample_rate)

    # ── Device selection ──

    def _compute_type_for(self, device: str) -> str:
        requested = self.requested_compute_type or "auto"
        if requested == "auto":
            return "float16" if device == "cuda" else "int8"
        if device == "cpu" and self.requested_device != "cpu" \
                and requested not in _CPU_COMPUTE_TYPES:
            return "int8"  # a GPU-only type on the CPU fallback
        return requested

    def _plan_device(self) -> tuple[str, _Fallback | None]:
        """("cuda", None) to try the GPU, else ("cpu", why the GPU is out —
        None when the config asked for CPU)."""
        self._gpu_device = None
        if self.requested_device == "cpu":
            return "cpu", None
        count, error = cuda_device_count()
        if count > self.device_index:
            shortfall = self._vram_shortfall()
            if shortfall:
                return "cpu", _Fallback(shortfall, warn=True, retry=True)
            return "cuda", None
        if count:
            return "cpu", _Fallback(
                f"stt.whisper.device_index is {self.device_index} but only "
                f"{count} GPU(s) are visible", warn=True)
        return "cpu", _no_gpu_reason(error)

    def _vram_shortfall(self) -> str | None:
        """MCC-198: the reason to skip the GPU when it lacks the free memory
        this model needs (another app, typically Ollama, holds it); None
        when it fits or free VRAM can't be read. A failed load would also
        fall back, but a load that *nearly* fits tends to fail later, in a
        dictation, instead."""
        from verbal_code import gpu

        report = gpu.detect()
        self._gpu_device = next(
            (d for d in report.devices
             if d.index == self.device_index and d.supported), None)
        free = self._gpu_device.vram_free if self._gpu_device else None
        return self._shortfall_message(free)

    def _shortfall_message(self, free: int | None) -> str | None:
        if free is None:
            return None
        need = whisper_vram_estimate(self.model_size,
                                     self._compute_type_for("cuda"))
        if free >= need:
            return None
        mib = 1024 * 1024
        return (
            f"not enough free GPU memory for Whisper {self.model_size} "
            f"({free // mib} MiB free, ~{need // mib} MiB needed): another GPU "
            "app (for example Ollama) is using VRAM. Free it with "
            "`ollama stop <model>`, or set OLLAMA_KEEP_ALIVE shorter"
        )

    def _gpu_label(self) -> str:
        """``cuda, 8.9, idx 0`` for the startup line; best effort."""
        device = getattr(self, "_gpu_device", None)
        if device is None:
            return f"idx {self.device_index}"
        return f"cuda, {device.target}, idx {self.device_index}"

    # ── Loading ──

    def _build(self, device: str, compute_type: str) -> tuple[Any, Any]:
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        t0 = time.monotonic()
        model = WhisperModel(
            self.model_size,
            device=device,
            device_index=self.device_index if device == "cuda" else 0,
            compute_type=compute_type,
            cpu_threads=self.threads_for(device),
        )
        batched = BatchedInferencePipeline(model=model)
        logger.info("Whisper model loaded in %.2fs", time.monotonic() - t0)
        return model, batched

    def threads_for(self, device: str) -> int:
        """CPU threads for a model on ``device``: the full count on the CPU
        (and for a CPU fallback), at most WHISPER_GPU_CPU_THREADS on the GPU
        unless stt.cpu_threads was set."""
        if device == "cuda" and not self._threads_explicit:
            return min(self.cpu_threads, WHISPER_GPU_CPU_THREADS)
        return self.cpu_threads

    def _construct(self, device: str, compute_type: str) -> None:
        self._model, self._batched = self._build(device, compute_type)

    def _release(self) -> None:
        """Free a (possibly half-built) model, GPU memory included."""
        with self._lock:
            self._batched = None
            self._model = None
        gc.collect()

    def load_model(self) -> None:
        """Download (if needed) and load the Whisper model, then warm it up.

        A GPU load or warmup failure falls back to CPU instead of raising.
        """
        logger.info(
            "Loading Whisper model '%s' (device=%s, compute_type=%s, threads=%d)...",
            self.model_size,
            self.requested_device,
            self.requested_compute_type,
            self.cpu_threads,
        )
        device, reason = self._plan_device()
        if device == "cuda":
            compute_type = self._compute_type_for("cuda")
            try:
                # Construction and warmup in one try: a bad CUDA setup
                # often loads fine and only fails on the first inference.
                self._construct("cuda", compute_type)
                self._warmup(strict=True)
            except Exception as exc:  # noqa: BLE001 — any GPU failure → CPU
                self._release()
                reason = _Fallback(
                    f"GPU load failed ({type(exc).__name__}: {_first_line(exc)})",
                    warn=True)
            else:
                self._on_gpu(compute_type)
                return
        self._fall_back_to_cpu(reason)

    def _on_gpu(self, compute_type: str) -> None:
        self.device, self.compute_type = "cuda", compute_type
        self.fallback_reason = None
        self.fallback_notify = False
        self.gpu_retry_pending = False
        self._log_setup(f"cuda({self._gpu_label()})")

    def _require_gpu(self, fallback: _Fallback) -> None:
        """gpu_required: report the failure instead of loading a CPU model.
        Nothing stays loaded, so the next load_model() retries the GPU."""
        self._release()
        self.fallback_reason = fallback.reason
        self.gpu_retry_pending = False
        logger.error("GPU required (stt.whisper.gpu_required) but unavailable: "
                     "%s. Not loading a CPU model; the next dictation tries the "
                     "GPU again. %s", fallback.reason, _DOCTOR_HINT)
        raise GpuRequiredError(fallback.reason)

    def _fall_back_to_cpu(
        self, fallback: _Fallback | None, mid_session: bool = False
    ) -> None:
        if fallback is not None and self.gpu_required:
            self._require_gpu(fallback)
        compute_type = self._compute_type_for("cpu")
        if fallback is not None:
            reason = fallback.reason
            # One notification per move off the GPU: a retry that fails, or
            # a reload for the same cause, doesn't notify again.
            fresh = self.fallback_reason is None
            self.fallback_reason = reason
            self.gpu_retry_pending = fallback.retry
            explicit = self.requested_device == "cuda"
            if fresh and (explicit or mid_session or fallback.warn):
                self.fallback_notify = True
            message = "%s; falling back to CPU %s. %s"
            if mid_session:
                message = ("%s; retrying this dictation on CPU %s and staying "
                           "on CPU for this session. %s")
            elif fallback.retry:
                message = ("%s; falling back to CPU %s and trying the GPU "
                           "again after each dictation. %s")
            if explicit:
                logger.error(message, reason, compute_type, _DOCTOR_HINT)
            elif fallback.warn or mid_session:
                logger.warning(message, reason, compute_type, _DOCTOR_HINT)
            else:
                logger.info("Whisper on CPU: %s", reason)
        self._construct("cpu", compute_type)
        self.device, self.compute_type = "cpu", compute_type
        self._warmup()
        self._log_setup("cpu")

    def _log_setup(self, device_label: str) -> None:
        logger.info(
            "Whisper: model=%s device=%s compute_type=%s",
            self.model_size, device_label, self.compute_type,
        )

    def _warmup(self, strict: bool = False, batched: Any = None) -> None:
        """Run one throwaway inference so the first dictation isn't penalised by
        lazy init. ``strict`` re-raises a failure (the GPU path treats it as
        a broken GPU); otherwise warmup is best-effort. ``batched`` warms a
        pipeline that isn't installed yet (retry_gpu) without the lock."""
        try:
            silence = np.zeros(self.sample_rate, dtype=np.float32)
            with self._lock if batched is None else contextlib.nullcontext():
                segments, _ = (batched or self._batched).transcribe(
                    silence,
                    language=self.language,
                    beam_size=1,
                    batch_size=self.batch_size,
                    vad_filter=True,
                )
                for _ in segments:  # segments are lazy; drain to force the work
                    pass
            logger.info("Whisper warmup complete")
        except Exception as exc:  # noqa: BLE001 — warmup is best-effort
            if strict:
                raise
            logger.debug("Warmup skipped: %s", exc)

    def transcribe_batch(self, audio: np.ndarray) -> str:
        """Run full-utterance transcription and return the joined text.

        A GPU failure mid-session (out of memory, a driver fault) retries this
        same audio once on CPU and stays on CPU for the session, so the
        dictation isn't lost. The swap is safe here: Whisper never streams
        live, so this transcriber is only used from the one dictation
        thread, and while it runs the app's ``_processing`` flag keeps a tray
        model switch from committing (MCC-44, MCC-125).
        """
        # Held for the whole call (an RLock, so load_model may re-enter it):
        # a GPU retry or an unload must not swap the model out between the
        # "loaded?" check and the inference.
        with self._load_lock:
            if self._model is None:
                self.load_model()
            try:
                return self._transcribe_batch(audio)
            except Exception as exc:
                if self.device != "cuda":
                    raise
                reason = _Fallback(f"GPU transcription failed ({type(exc).__name__}: "
                                   f"{_first_line(exc)})", warn=True)
                self._release()
                self._fall_back_to_cpu(reason, mid_session=True)
                return self._transcribe_batch(audio)

    def retry_gpu(self) -> bool:
        """After a low-VRAM fallback, move back to the GPU once enough VRAM
        is free again (MCC-206). Cheap when it can't: one sysfs re-read of
        free VRAM. Returns True when it moved to the GPU.

        The CPU model is released *before* the GPU one is built, and glibc's
        mmap threshold is pinned first: otherwise the GPU load's buffers
        stay in the heap after a CPU model was freed (measured with
        large-v3-turbo: 1890 instead of 315 MiB PSS). The
        swap holds ``_load_lock``, so a dictation that arrives meanwhile
        waits for it (one or two seconds) and an unload (a committed model
        switch) happens after it. A GPU failure here reloads the CPU model
        and ends the retries until the next model load.
        """
        from verbal_code import gpu
        from verbal_code.memstats import pin_mmap_threshold, trim_heap

        if not self.gpu_retry_pending or self.device == "cuda":
            return False
        device = self._gpu_device
        free = gpu.free_vram(device) if device is not None else None
        shortfall = self._shortfall_message(free)
        if free is None or shortfall:
            logger.debug("GPU retry: still short of VRAM (%s)", shortfall)
            return False
        with self._load_lock:
            if self._model is None or self.device == "cuda":
                return False  # unloaded, or moved, meanwhile
            logger.info("Enough GPU memory is free again; moving Whisper back "
                        "to the GPU")
            with self._lock:  # waits for a transcription still running
                self._model = self._batched = None
            gc.collect()
            trim_heap()
            # Freeing the CPU model raised glibc's mmap threshold; without
            # this the GPU load's buffers stay in the heap (~1.6 GB).
            pin_mmap_threshold()
            compute_type = self._compute_type_for("cuda")
            try:
                model, batched = self._build("cuda", compute_type)
                self._warmup(strict=True, batched=batched)
            except Exception as exc:  # noqa: BLE001 — back to a working CPU model
                model = batched = None
                gc.collect()
                # Stop retrying: enough VRAM was free, so the GPU itself is
                # failing, and each retry costs a CPU rebuild. The next model
                # load (a model switch, or a restart) checks
                # again from scratch.
                self.gpu_retry_pending = False
                self.fallback_reason = (f"GPU retry failed ({type(exc).__name__}: "
                                        f"{_first_line(exc)})")
                logger.warning("%s; reloading on CPU and staying there until the "
                               "model reloads. %s", self.fallback_reason,
                               _DOCTOR_HINT)
                self._construct("cpu", self._compute_type_for("cpu"))
                self._warmup()
                return False
            with self._lock:
                self._model, self._batched = model, batched
            self._on_gpu(compute_type)
        return True

    def _transcribe_batch(self, audio: np.ndarray) -> str:
        duration = len(audio) / self.sample_rate
        logger.info("Transcribing %.2fs of audio...", duration)

        t0 = time.monotonic()
        with self._lock:
            segments, info = self._batched.transcribe(
                audio,
                language=self.language,
                beam_size=self.beam_size,
                batch_size=self.batch_size,
                # Short dictations have no coherent prior context; conditioning on
                # it is the main cause of Whisper repetition/hallucination loops.
                condition_on_previous_text=False,
                initial_prompt=self.initial_prompt,
                vad_filter=True,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())

        logger.info(
            "Transcription done in %.2fs (language=%s, prob=%.2f)",
            time.monotonic() - t0,
            info.language,
            info.language_probability,
        )
        return text

    def transcribe_stream(self, chunk: np.ndarray) -> Generator[str]:
        """Accumulate ``chunk`` and yield a text delta when the buffer is large
        enough."""
        if self._model is None:
            self.load_model()

        self._stream_buffer.append(chunk)
        self._stream_samples += len(chunk)

        # Run inference at most once per interval of *new* audio; otherwise every
        # chunk after the first interval would re-transcribe the whole session.
        new_samples = self._stream_samples - self._last_transcribed_samples
        if new_samples < self._stream_interval_samples:
            return
        self._last_transcribed_samples = self._stream_samples

        audio = np.concatenate(self._stream_buffer)
        stream_beam = max(1, self.beam_size // 2)

        with self._lock:
            segments, _ = self._model.transcribe(
                audio,
                language=self.language,
                beam_size=stream_beam,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
            )
            full_text = " ".join(
                seg.text.strip() for seg in segments if seg.text.strip()
            )

        if full_text and full_text != self._last_stream_text:
            delta = self._extract_delta(full_text)
            self._last_stream_text = full_text
            if delta:
                yield delta

    def _extract_delta(self, full_text: str) -> str:
        """Return the portion of ``full_text`` that follows the last emitted text."""
        if full_text.startswith(self._last_stream_text):
            return full_text[len(self._last_stream_text) :].strip()
        return full_text

    def reset(self) -> None:
        """Clear the streaming buffer for the next dictation session."""
        self._stream_buffer = []
        self._stream_samples = 0
        self._last_transcribed_samples = 0
        self._last_stream_text = ""

    def unload_model(self) -> None:
        """Drop the CTranslate2 model so its memory can be reclaimed."""
        with self._load_lock, self._lock:
            self._batched = None
            self._model = None
        self.reset()
        gc.collect()


class VoskTranscriber(TranscriberBase):
    """Vosk-backed transcriber.  Lightweight; works offline without a GPU.

    Vosk's streaming recognizer finalises an utterance whenever it detects a
    pause; finalised text is never revised afterwards, so it can be injected
    live as each utterance completes.
    """

    supports_live_streaming = True

    def __init__(
        self,
        model_name: str = "vosk-model-small-en-us-0.15",
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
    ):
        self.model_name = model_name
        self.sample_rate = sample_rate
        self._model: Any = None
        self._recognizer: Any = None
        self._lock = threading.Lock()

    @staticmethod
    def _to_pcm(audio: np.ndarray) -> bytes:
        """Convert float32 audio to 16-bit PCM bytes expected by Vosk."""
        return (
            np.clip(audio * _PCM_MAX_AMPLITUDE, _PCM_MIN_AMPLITUDE, _PCM_MAX_AMPLITUDE)
            .astype(np.int16)
            .tobytes()
        )

    def load_model(self) -> None:
        """Load the Vosk model, downloading it first if not cached locally."""
        import vosk

        vosk.SetLogLevel(-1)

        model_dir = os.path.join(
            os.path.expanduser("~/.cache/verbal-code/models"), self.model_name
        )
        logger.info("Loading Vosk model '%s'...", self.model_name)
        t0 = time.monotonic()

        if os.path.isdir(model_dir):
            self._model = vosk.Model(model_path=model_dir)
        else:
            os.makedirs(os.path.dirname(model_dir), exist_ok=True)
            logger.info("Model not found locally, downloading...")
            self._model = vosk.Model(model_name=self.model_name)

        logger.info("Vosk model loaded in %.2fs", time.monotonic() - t0)
        self._new_recognizer()

    def _new_recognizer(self) -> None:
        import vosk

        self._recognizer = vosk.KaldiRecognizer(self._model, self.sample_rate)
        self._recognizer.SetWords(True)

    def transcribe_batch(self, audio: np.ndarray) -> str:
        """Feed the full audio to the Vosk recognizer and return the final text."""
        if self._model is None:
            self.load_model()

        duration = len(audio) / self.sample_rate
        logger.info("Transcribing %.2fs of audio (Vosk)...", duration)

        t0 = time.monotonic()
        pcm = self._to_pcm(audio)

        with self._lock:
            self._new_recognizer()
            for i in range(0, len(pcm), _VOSK_PCM_CHUNK_SIZE):
                self._recognizer.AcceptWaveform(pcm[i : i + _VOSK_PCM_CHUNK_SIZE])
            result = json.loads(self._recognizer.FinalResult())

        text: str = result.get("text", "")
        logger.info("Vosk transcription done in %.2fs", time.monotonic() - t0)
        return text

    def transcribe_stream(self, chunk: np.ndarray) -> Generator[str]:
        """Feed ``chunk`` to the recognizer; yield each utterance as it finalises."""
        if self._model is None:
            self.load_model()

        pcm = self._to_pcm(np.asarray(chunk, dtype=np.float32))
        with self._lock:
            finalised = self._recognizer.AcceptWaveform(pcm)
            text = (
                json.loads(self._recognizer.Result()).get("text", "")
                if finalised
                else ""
            )
        if text:
            yield text

    def stream_finalize(self) -> str:
        """Flush the utterance still open when the stream ended."""
        if self._model is None:
            return ""
        with self._lock:
            text: str = json.loads(self._recognizer.FinalResult()).get("text", "")
            self._new_recognizer()
        return text

    def reset(self) -> None:
        """Reset the Vosk recognizer state for a new dictation session."""
        if self._model is not None:
            self._new_recognizer()

    def unload_model(self) -> None:
        """Drop the Kaldi model and recognizer so their memory can be reclaimed."""
        with self._lock:
            self._recognizer = None
            self._model = None
        gc.collect()


class MoonshineTranscriber(TranscriberBase):
    """Moonshine (ONNX) backend — fast English-only ASR tuned for short audio.

    Runs on onnxruntime with no torch/CUDA dependency and is markedly faster
    than Whisper on short utterances, making it a strong fit for push-to-talk
    dictation on modest CPUs.  Moonshine accepts segments up to ~64s, so longer
    recordings are split into ``_MOONSHINE_CHUNK_SECONDS`` windows and rejoined.
    """

    def __init__(
        self,
        model_name: str = "moonshine/base",
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
    ):
        self.model_name = model_name
        self.sample_rate = sample_rate
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()

    def load_model(self) -> None:
        """Load the Moonshine ONNX model and tokenizer, then warm them up."""
        from moonshine_onnx import MoonshineOnnxModel, load_tokenizer

        logger.info("Loading Moonshine model '%s'...", self.model_name)
        t0 = time.monotonic()
        self._model = MoonshineOnnxModel(model_name=self.model_name)
        self._tokenizer = load_tokenizer()
        logger.info("Moonshine model loaded in %.2fs", time.monotonic() - t0)
        self._warmup()

    def _warmup(self) -> None:
        """Run one throwaway inference so the first dictation isn't penalised by
        lazy init."""
        try:
            silence = np.zeros(self.sample_rate, dtype=np.float32)
            with self._lock:
                self._generate(silence)
            logger.info("Moonshine warmup complete")
        except Exception as exc:  # noqa: BLE001 — warmup is best-effort
            logger.debug("Warmup skipped: %s", exc)

    def _generate(self, segment: np.ndarray) -> str:
        """Transcribe a single in-range segment (caller holds the lock)."""
        tokens = self._model.generate(segment[None, ...])
        decoded: list[str] = self._tokenizer.decode_batch(tokens)
        return decoded[0].strip() if decoded else ""

    def transcribe_batch(self, audio: np.ndarray) -> str:
        """Transcribe ``audio``, segmenting recordings longer than the model limit."""
        if self._model is None:
            self.load_model()

        audio = np.asarray(audio, dtype=np.float32)
        duration = len(audio) / self.sample_rate
        logger.info("Transcribing %.2fs of audio (Moonshine)...", duration)
        if duration < _MOONSHINE_MIN_SECONDS:
            return ""

        t0 = time.monotonic()
        chunk_samples = _MOONSHINE_CHUNK_SECONDS * self.sample_rate
        parts: list[str] = []
        with self._lock:
            for start in range(0, len(audio), chunk_samples):
                segment = audio[start : start + chunk_samples]
                if len(segment) / self.sample_rate < _MOONSHINE_MIN_SECONDS:
                    continue
                text = self._generate(segment)
                if text:
                    parts.append(text)

        logger.info("Moonshine transcription done in %.2fs", time.monotonic() - t0)
        return " ".join(parts)

    def reset(self) -> None:
        """No persistent per-session state; retained for interface compatibility."""
        return

    def unload_model(self) -> None:
        """Drop the ONNX sessions and tokenizer so their memory can be reclaimed."""
        with self._lock:
            self._model = None
            self._tokenizer = None
        gc.collect()


# onnxruntime session memory options for Parakeet (stt.onnx, MCC-211). An
# option is off by default only if that cuts host PSS by 15% or more for
# under 10% more release-to-text latency. Measured (Parakeet v2, 3.8/15.4 s
# clips): arena off -29% PSS but +15%/+6% latency; mem_pattern off -9% PSS.
# Neither qualifies, so both stay on.
ONNX_CPU_MEM_ARENA_DEFAULT = True
ONNX_MEM_PATTERN_DEFAULT = True


class ParakeetTranscriber(TranscriberBase):
    """NVIDIA Parakeet TDT via onnx-asr — INT8 on onnxruntime, batch only.

    Parakeet decodes a whole utterance in one pass (well under a second for a
    typical dictation on a desktop CPU) and emits punctuated, capitalised text.
    It has no incremental output, so like Whisper it transcribes once on
    hotkey release.  Recordings longer than ``_PARAKEET_CHUNK_SECONDS`` are cut
    at quiet points and the pieces rejoined.
    """

    def __init__(
        self,
        model_name: str = "nemo-parakeet-tdt-0.6b-v2",
        quantization: str | None = "int8",
        cpu_threads: int | None = None,
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
        cpu_mem_arena: bool = ONNX_CPU_MEM_ARENA_DEFAULT,
        mem_pattern: bool = ONNX_MEM_PATTERN_DEFAULT,
    ):
        self.model_name = model_name
        #: onnxruntime SessionOptions.enable_cpu_mem_arena / enable_mem_pattern
        #: (stt.onnx, MCC-211).
        self.cpu_mem_arena = cpu_mem_arena
        self.mem_pattern = mem_pattern
        # onnx-asr expects None (not "") for the unquantized float model.
        self.quantization = quantization or None
        self.cpu_threads = cpu_threads or physical_core_count()
        self.sample_rate = sample_rate
        self._model: Any = None
        self._lock = threading.Lock()

    def load_model(self) -> None:
        """Download (if needed) and load the Parakeet model, then warm it up."""
        import onnx_asr
        import onnxruntime as ort

        logger.info(
            "Loading Parakeet model '%s' (quantization=%s, threads=%d)...",
            self.model_name,
            self.quantization,
            self.cpu_threads,
        )
        t0 = time.monotonic()
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = self.cpu_threads
        # One utterance at a time: parallelism comes from intra-op threads.
        sess_options.inter_op_num_threads = 1
        sess_options.enable_cpu_mem_arena = self.cpu_mem_arena
        sess_options.enable_mem_pattern = self.mem_pattern
        export = PARAKEET_EXPORTS.get(self.model_name)
        if export is None:
            # A model outside the catalog, set by hand in config.yaml:
            # whatever onnx-asr resolves for it.
            source, path = self.model_name, None
        else:
            source, path = export.onnx_asr_model, self._snapshot_path()
        self._model = onnx_asr.load_model(
            source,
            path,
            quantization=self.quantization,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        logger.info("Parakeet model loaded in %.2fs", time.monotonic() - t0)
        self._warmup()

    def _snapshot(self, *, local_files_only: bool) -> str:
        """The pinned export's directory in the Hugging Face cache, with only
        the selected quantization's files."""
        from huggingface_hub import snapshot_download

        export = PARAKEET_EXPORTS[self.model_name]
        return snapshot_download(
            export.repo,
            revision=export.revision,
            allow_patterns=parakeet_files(self.quantization),
            local_files_only=local_files_only,
        )

    def _cached_snapshot(self) -> str | None:
        """The pinned snapshot's directory when every model file is cached,
        without touching the network; else None."""
        try:
            path = self._snapshot(local_files_only=True)
        except FileNotFoundError:  # huggingface_hub's LocalEntryNotFoundError
            return None
        needed = [f for f in parakeet_files(self.quantization) if "?" not in f]
        if all(os.path.isfile(os.path.join(path, f)) for f in needed):
            return path
        return None

    def _snapshot_path(self) -> str:
        """The pinned snapshot's directory, downloaded first if needed."""
        return self._cached_snapshot() or self._snapshot(local_files_only=False)

    def is_model_downloaded(self) -> bool:
        """Check the Hugging Face cache for every file the model needs,
        without touching the network."""
        if self.model_name in PARAKEET_EXPORTS:
            return self._cached_snapshot() is not None
        from onnx_asr.loader import create_asr_resolver

        try:
            create_asr_resolver(self.model_name, offline=True).resolve_model(
                quantization=self.quantization
            )
        except FileNotFoundError:
            return False
        return True

    def download_model(self) -> None:
        """Download the model files (only the selected quantization) into the
        Hugging Face cache without loading them."""
        if self.model_name in PARAKEET_EXPORTS:
            self._snapshot_path()
            return
        from onnx_asr.loader import create_asr_resolver

        create_asr_resolver(self.model_name).resolve_model(
            quantization=self.quantization
        )

    def _warmup(self) -> None:
        """Run one throwaway inference so the first dictation isn't penalised by
        lazy init."""
        try:
            silence = np.zeros(self.sample_rate, dtype=np.float32)
            with self._lock:
                self._model.recognize(silence, sample_rate=self.sample_rate)
            logger.info("Parakeet warmup complete")
        except Exception as exc:  # noqa: BLE001 — warmup is best-effort
            logger.debug("Warmup skipped: %s", exc)

    def transcribe_batch(self, audio: np.ndarray) -> str:
        """Transcribe ``audio``, splitting recordings longer than the model's
        comfortable window at quiet points."""
        from verbal_code.audio import split_at_quiet_points

        if self._model is None:
            self.load_model()

        audio = np.asarray(audio, dtype=np.float32)
        duration = len(audio) / self.sample_rate
        logger.info("Transcribing %.2fs of audio (Parakeet)...", duration)
        if duration < _PARAKEET_MIN_SECONDS:
            return ""

        t0 = time.monotonic()
        parts: list[str] = []
        with self._lock:
            for segment in split_at_quiet_points(
                audio, self.sample_rate, _PARAKEET_CHUNK_SECONDS
            ):
                if len(segment) / self.sample_rate < _PARAKEET_MIN_SECONDS:
                    continue
                text = self._model.recognize(segment, sample_rate=self.sample_rate)
                if text and text.strip():
                    parts.append(text.strip())

        logger.info("Parakeet transcription done in %.2fs", time.monotonic() - t0)
        return " ".join(parts)

    def reset(self) -> None:
        """No persistent per-session state; retained for interface compatibility."""
        return

    def unload_model(self) -> None:
        """Drop the onnxruntime sessions so their memory can be reclaimed."""
        with self._lock:
            self._model = None
        gc.collect()


class SherpaOnnxTranscriber(TranscriberBase):
    """True live-streaming transducer STT via sherpa-onnx.

    Runs streaming Zipformer / Nemotron transducers.  Endpoint detection ends
    an utterance after a pause; the text is then final and the stream is
    reset, so every yielded utterance is new text the engine will never
    revise (no duplicated prefixes) and is safe to inject live.  Models are
    downloaded on first use and checksum-verified (see
    :mod:`verbal_code.sherpa_models`).
    """

    supports_live_streaming = True

    def __init__(
        self,
        model_name: str = "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06",
        cpu_threads: int | None = None,
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
        cache_dir: str | None = None,
    ):
        self.model_name = model_name
        self.cpu_threads = cpu_threads or physical_core_count()
        # Capture rate of the audio we're fed; sherpa-onnx resamples it to
        # the model's 16 kHz feature rate internally.
        self.sample_rate = sample_rate
        self.cache_dir = cache_dir
        self._recognizer: Any = None
        self._stream: Any = None
        self._lock = threading.Lock()

    def load_model(self) -> None:
        """Download (if needed) and load the transducer, then open a stream."""
        import sherpa_onnx

        from verbal_code.sherpa_models import (
            DEFAULT_SHERPA_CACHE_DIR,
            ensure_sherpa_model_downloaded,
            resolve_transducer_files,
        )

        logger.info(
            "Loading sherpa-onnx model '%s' (threads=%d)...",
            self.model_name,
            self.cpu_threads,
        )
        t0 = time.monotonic()
        model_dir = ensure_sherpa_model_downloaded(
            self.model_name, self.cache_dir or DEFAULT_SHERPA_CACHE_DIR
        )
        encoder, decoder, joiner, tokens = resolve_transducer_files(model_dir)
        recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=tokens,
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
            num_threads=self.cpu_threads,
            sample_rate=_DEFAULT_SAMPLE_RATE,
            feature_dim=80,
            enable_endpoint_detection=True,
            # An utterance ends after 2.4s of silence with nothing decoded,
            # 1.2s of silence after speech, or at 20s regardless.
            rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=1.2,
            rule3_min_utterance_length=20.0,
            decoding_method="greedy_search",
            provider="cpu",
        )
        with self._lock:
            self._recognizer = recognizer
            self._stream = recognizer.create_stream()
        logger.info("sherpa-onnx model loaded in %.2fs", time.monotonic() - t0)

    def _decode_ready(self, stream: Any) -> None:
        """Decode every frame the stream has buffered (caller holds the lock)."""
        while self._recognizer.is_ready(stream):
            self._recognizer.decode_stream(stream)

    def _finish(self, stream: Any) -> str:
        """Pad, close, and fully decode ``stream``; return its text (caller
        holds the lock)."""
        tail = np.zeros(
            int(_SHERPA_TAIL_PADDING_SECONDS * self.sample_rate), dtype=np.float32
        )
        stream.accept_waveform(self.sample_rate, tail)
        stream.input_finished()
        self._decode_ready(stream)
        text: str = self._recognizer.get_result(stream).strip()
        return text

    def transcribe_stream(self, chunk: np.ndarray) -> Generator[str]:
        """Feed ``chunk``; yield an utterance each time an endpoint is detected."""
        if self._recognizer is None:
            self.load_model()

        samples = np.asarray(chunk, dtype=np.float32)
        text = ""
        with self._lock:
            self._stream.accept_waveform(self.sample_rate, samples)
            self._decode_ready(self._stream)
            if self._recognizer.is_endpoint(self._stream):
                text = self._recognizer.get_result(self._stream).strip()
                # Start the next utterance from scratch so its text never
                # repeats what was just yielded.
                self._recognizer.reset(self._stream)
        if text:
            yield text

    def stream_finalize(self) -> str:
        """Flush the utterance still open when the stream ended."""
        if self._recognizer is None:
            return ""
        with self._lock:
            text = self._finish(self._stream)
            # input_finished() is one-way, so the next recording needs a
            # fresh stream rather than a reset of this one.
            self._stream = self._recognizer.create_stream()
        return text

    def transcribe_batch(self, audio: np.ndarray) -> str:
        """Decode a complete recording on a fresh one-shot stream."""
        if self._recognizer is None:
            self.load_model()

        audio = np.asarray(audio, dtype=np.float32)
        duration = len(audio) / self.sample_rate
        logger.info("Transcribing %.2fs of audio (sherpa-onnx)...", duration)
        t0 = time.monotonic()
        with self._lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(self.sample_rate, audio)
            text = self._finish(stream)
        logger.info("sherpa-onnx transcription done in %.2fs", time.monotonic() - t0)
        return text

    def reset(self) -> None:
        """Open a fresh stream so a new dictation never inherits buffered audio."""
        with self._lock:
            if self._recognizer is not None:
                self._stream = self._recognizer.create_stream()

    def unload_model(self) -> None:
        """Drop the recognizer and stream so their memory can be reclaimed."""
        with self._lock:
            self._stream = None
            self._recognizer = None
        gc.collect()

    def _cache_root(self) -> str:
        from verbal_code.sherpa_models import DEFAULT_SHERPA_CACHE_DIR

        return self.cache_dir or DEFAULT_SHERPA_CACHE_DIR

    def is_model_downloaded(self) -> bool:
        """The model directory only appears once a verified download is
        fully extracted (see :func:`ensure_sherpa_model_downloaded`)."""
        return os.path.isdir(os.path.join(self._cache_root(), self.model_name))

    def download_model(self) -> None:
        """Download, verify and unpack the model without loading it."""
        from verbal_code.sherpa_models import ensure_sherpa_model_downloaded

        ensure_sherpa_model_downloaded(self.model_name, self._cache_root())


TCPP_DEFAULT_THREADS = 2  # mirrors tcpp_engine.DEFAULT_THREADS (no import)
TCPP_DEVICES = ("auto", "cpu")
#: The model that types while the user speaks (MCC-254): what transcribe_cpp
#: loads when stt.streaming_enabled is on, whatever its ``model`` says,
#: because Parakeet TDT can't stream. It also does batch.
TCPP_LIVE_MODEL = "parakeet-unified-en-0.6b"
#: Audio sent to the worker at a time while streaming, in seconds.
TCPP_FEED_SECONDS = 0.1


class TranscribeCppTranscriber(TranscriberBase):
    """Parakeet (GGUF) on a Vulkan GPU through transcribe.cpp (MCC-231).

    One batch pass on hotkey release or, with a model that streams
    (:data:`TCPP_LIVE_MODEL`), text while the user speaks (MCC-256).
    It loads only allow-listed GGUF files that passed their size and SHA-256
    check (``gguf_models``, MCC-230). The model runs in a worker process
    (``tcpp_worker``, MCC-235): the app itself never imports
    ``transcribe_cpp``, a crash in it is a GPU failure (CPU fallback), and
    unloading ends the worker, which returns all of its RAM and VRAM.
    Measured in the MCC-227 spike on an RX 9060 XT: 54 / 116 ms on 3.8 /
    15 s clips, 136 MB host RAM and 707 MiB VRAM in use.

    CPU fallback (MCC-233), Whisper's pattern (MCC-206): no usable Vulkan
    device, a failed load, or a failure during a dictation moves to the same
    model file on the CPU, in a worker of its own (MCC-260), and a
    dictation in progress is retried
    there with the same audio. ``fallback_notify`` asks the app for one
    notification per move off the GPU. ``gpu_retry_pending`` makes the app
    call :meth:`retry_gpu` after dictations. ``gpu_required`` raises
    :class:`GpuRequiredError` instead of falling back. ``device: cpu`` runs
    on the CPU from the start, without a fallback notice.

    Live typing: :meth:`transcribe_stream` yields committed text, which can
    end inside a word (``stream_yields_fragments``). There is no streaming on
    the CPU, so when the GPU fails mid-dictation, or was already lost,
    ``stream_lost`` turns True and nothing more is yielded. The caller then
    passes the whole recording to :meth:`transcribe_batch`, which does the
    usual fallback, and types what follows the text it already has.
    """

    #: Streamed text comes in pieces of the transcript, spaces included, not
    #: whole utterances: the app puts it through live_text.LiveText.
    stream_yields_fragments = True

    #: How the app names this engine in fallback notifications.
    display_name = "Parakeet"
    #: Builds an engine, on Vulkan or with ``backend="cpu"``. None:
    #: tcpp_worker.WorkerEngine, the model
    #: in a worker process (MCC-235). Tests put tcpp_engine.Engine here to
    #: run it in-process against a fake library.
    engine_factory: Any = None

    def __init__(
        self,
        model_name: str = "parakeet-tdt-0.6b-v2",
        n_threads: int = TCPP_DEFAULT_THREADS,
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
        device_uuid: str | None = None,
        requested_device: str = "auto",
        gpu_required: bool = False,
        cpu_threads: int | None = None,
    ):
        self.model_name = model_name
        self.n_threads = n_threads
        self.sample_rate = sample_rate
        #: The Vulkan device to open: the installer's choice (MCC-232); None
        #: lets the engine choose (an install that predates it).
        self.device_uuid = device_uuid
        self.requested_device = requested_device
        self.gpu_required = gpu_required
        from verbal_code import gguf_models

        entry = gguf_models.GGUF_MODELS.get(model_name)
        #: Live typing needs a model that streams, on the GPU.
        self.supports_live_streaming = (
            entry is not None and entry.streams and requested_device != "cpu")
        #: This dictation's stream can't go on; see the class docstring.
        self.stream_lost = False
        self._stream_failure: _Fallback | None = None  # not acted on yet
        self._unfed: list[np.ndarray] = []  # audio not sent to the worker yet
        # Set while no stream is open in the worker: other calls on the model
        # would fail as busy meanwhile.
        self._stream_closed = threading.Event()
        self._stream_closed.set()
        self._abandoned = False  # a stream reset() found open
        #: Threads when the model runs on the CPU (stt.cpu_threads). One per
        #: physical core was the fastest; twice that took 3-4 times as long.
        self.cpu_threads = cpu_threads or physical_core_count()
        #: Where the model runs: "vulkan" (the tray shows "on GPU") or "cpu".
        self.device = "cpu" if requested_device == "cpu" else "vulkan"
        self.compute_type = "Q8_0"
        #: Why it runs on the CPU although the GPU was wanted, or None.
        self.fallback_reason: str | None = None
        #: A move off the GPU the app hasn't notified yet; the app clears it.
        self.fallback_notify = False
        #: retry_gpu() may move back to the GPU after a dictation.
        self.gpu_retry_pending = False
        #: Called with "after worker start" / "after worker crash" (the app
        #: logs its "Memory …" line, MCC-240); None: nobody listens.
        self.on_memory_event: Any = None
        # The GPU in use came back through retry_gpu(): if it fails again,
        # stay on the CPU until the model reloads instead of flapping.
        self._retried = False
        self._engine: Any = None  # tcpp_worker.WorkerEngine on Vulkan
        self._cpu: Any = None  # the same, on the CPU
        self._lock = threading.Lock()
        # Held across "is a model loaded?" and the use of it, and while the
        # model is replaced (fallback, retry); taken before _lock.
        self._load_lock = threading.RLock()

    # ── Loading ──

    def _build_engine(self, backend: str = "vulkan") -> Any:
        """A loaded, warmed-up engine; raises on any failure."""
        from verbal_code import gguf_models

        path = gguf_models.ensure_downloaded(self.model_name)
        factory = self.engine_factory
        if factory is None:
            import importlib.util

            # Checked here, without importing it: the worker imports it.
            if importlib.util.find_spec("transcribe_cpp") is None:
                raise RuntimeError("transcribe.cpp is not installed; run "
                                   "./update.sh")
            from verbal_code.tcpp_worker import WorkerEngine as factory
        if backend == "cpu":
            engine = factory(path, n_threads=self.cpu_threads, backend="cpu")
        else:
            engine = factory(path, n_threads=self.n_threads,
                             device_uuid=self.device_uuid,
                             vram_need=tcpp_vram_need(self.model_name))
        try:
            engine.load()
        except BaseException:
            engine.close()
            raise
        return engine

    @staticmethod
    def _gpu_failure(exc: BaseException, what: str) -> _Fallback:
        name = getattr(exc, "kind", None) or type(exc).__name__
        reason = (str(exc) if getattr(exc, "plain_reason", False)
                  else f"{what} ({name}: {_first_line(exc)})")
        return _Fallback(reason, warn=True, retry=True)

    def load_model(self) -> None:
        """Load on the Vulkan GPU (downloading and verifying the GGUF first)
        and warm up; any GPU failure falls back to the CPU. A GGUF that
        fails its check raises GgufVerificationError (not a GPU problem)."""
        from verbal_code.gguf_models import GgufVerificationError

        with self._load_lock:
            self._retried = False
            if self.requested_device == "cpu":
                self._load_cpu()
                return
            logger.info("Loading transcribe.cpp model '%s' (threads=%d)...",
                        self.model_name, self.n_threads)
            t0 = time.monotonic()
            try:
                engine = self._build_engine()
            except GgufVerificationError:
                raise
            except Exception as exc:  # noqa: BLE001 — any GPU failure → CPU
                self._fall_back_to_cpu(self._gpu_failure(exc, "GPU load failed"))
                return
            with self._lock:
                self._engine = engine
            self._on_gpu()
            logger.info("transcribe.cpp model loaded and warmed up in %.2fs",
                        time.monotonic() - t0)
            self._memory_event("after worker start")

    def _memory_event(self, event: str) -> None:
        if self.on_memory_event is not None:
            try:
                self.on_memory_event(event)
            except Exception as exc:  # noqa: BLE001 — reporting never fails a load
                logger.debug("Memory report failed: %s", exc)

    def _on_gpu(self) -> None:
        self.device = "vulkan"
        self.fallback_reason = None
        self.fallback_notify = False
        self.gpu_retry_pending = False

    def _load_cpu(self) -> None:
        """The same model on the CPU, loaded and warmed up."""
        t0 = time.monotonic()
        cpu = self._build_engine("cpu")
        with self._lock:
            self._cpu = cpu
        self.device = "cpu"
        logger.info("transcribe.cpp model loaded on the CPU in %.2fs "
                    "(threads=%d)", time.monotonic() - t0, self.cpu_threads)
        self._memory_event("after worker start")

    def _require_gpu(self, fallback: _Fallback) -> None:
        """gpu_required: nothing stays loaded, and the next load or
        dictation tries the GPU again."""
        self._release()
        self.fallback_reason = fallback.reason
        self.gpu_retry_pending = False
        logger.error("GPU required (stt.transcribe_cpp.gpu_required) but "
                     "unavailable: %s. Not loading a CPU model; the next "
                     "dictation tries the GPU again. %s",
                     fallback.reason, _DOCTOR_HINT)
        raise GpuRequiredError(fallback.reason)

    def _fall_back_to_cpu(self, fallback: _Fallback,
                          mid_session: bool = False) -> None:
        if self.gpu_required:
            self._require_gpu(fallback)
        # One notification per move off the GPU: a reload or a failed retry
        # for a cause already reported doesn't notify again.
        if self.fallback_reason is None:
            self.fallback_notify = True
        self.fallback_reason = fallback.reason
        self.gpu_retry_pending = fallback.retry and not self._retried
        if mid_session:
            logger.warning("%s; retrying this dictation with Parakeet on the "
                           "CPU and trying the GPU again after dictations. %s",
                           fallback.reason, _DOCTOR_HINT)
        else:
            logger.warning("%s; using Parakeet on the CPU and trying the GPU "
                           "again after dictations. %s", fallback.reason,
                           _DOCTOR_HINT)
        self._load_cpu()

    def _release(self) -> None:
        with self._lock:
            engine, self._engine = self._engine, None
            cpu, self._cpu = self._cpu, None
        self._stream_closed.set()
        for loaded in (engine, cpu):
            if loaded is not None:
                loaded.close()
        gc.collect()

    @property
    def model_licence(self) -> str:
        """The model's terms, when the user should see them first."""
        from verbal_code import gguf_models

        entry = gguf_models.GGUF_MODELS.get(self.model_name)
        return entry.licence if entry is not None else ""

    def is_model_downloaded(self) -> bool:
        from verbal_code import gguf_models

        return gguf_models.is_downloaded(self.model_name)

    def download_model(self) -> None:
        """Download and verify the GGUF without loading it."""
        from verbal_code import gguf_models

        gguf_models.ensure_downloaded(self.model_name)

    # ── Transcription ──

    def transcribe_batch(self, audio: np.ndarray) -> str:
        """Transcribe ``audio``. A GPU failure retries this same audio on the
        CPU, so the dictation isn't lost."""
        with self._load_lock:
            if self._stream_failure is not None:
                # The stream of this same recording failed: go on as if this
                # call had (nothing is loaded now).
                failure, self._stream_failure = self._stream_failure, None
                self._fall_back_to_cpu(failure, mid_session=True)
            self._ensure_loaded()
            if not self._stream_closed.is_set():
                # Another dictation's stream, or one nobody finished. The
                # model does one thing at a time: a dictation that is still
                # streaming goes on as after a failure, so it loses nothing.
                self.stream_lost = not self._abandoned
                self._drop_stream()
            if self._engine is not None:
                try:
                    return self._transcribe_with(self._engine, audio)
                except Exception as exc:  # noqa: BLE001 — retried on the CPU
                    self._release()
                    if getattr(exc, "crashed", False):
                        self._memory_event("after worker crash")
                    self._fall_back_to_cpu(
                        self._gpu_failure(exc, "GPU transcription failed"),
                        mid_session=True)
            try:
                return self._transcribe_with(self._cpu, audio)
            except Exception as exc:
                if getattr(exc, "crashed", False):
                    self._release()  # the next dictation loads a model again
                    self._memory_event("after worker crash")
                raise

    def _ensure_loaded(self) -> None:
        """Under _load_lock: a model is loaded, and its worker is alive."""
        loaded = self._engine or self._cpu
        if loaded is not None and not getattr(loaded, "alive", True):
            # It died between dictations (MCC-242): not a failure of
            # this dictation, so start a new one rather than fall back.
            logger.warning("The transcribe.cpp worker exited while idle; "
                           "starting a new one")
            self._release()
            self._memory_event("after worker crash")
        if self._engine is None and self._cpu is None:
            self.load_model()

    # ── Live typing (MCC-256) ──

    def transcribe_stream(self, chunk: np.ndarray) -> Generator[str]:
        """Feed ``chunk``; yield the text it committed, if any."""
        self._unfed.append(np.asarray(chunk, dtype=np.float32))
        if sum(map(len, self._unfed)) < TCPP_FEED_SECONDS * self.sample_rate:
            return
        text = self._feed()
        if text:
            yield text

    def stream_finalize(self) -> str:
        """Feed what is left and return the rest of the text."""
        text = self._feed()
        with self._load_lock:
            if self.stream_lost or self._engine is None:
                return text
            try:
                with self._lock:
                    text += self._engine.stream_finish()
            except Exception as exc:  # noqa: BLE001 — see stream_lost
                self._lose_stream(exc)
            else:
                self._stream_closed.set()
        return text

    def _feed(self) -> str:
        unfed, self._unfed = self._unfed, []
        if not unfed or self.stream_lost:
            return ""
        with self._load_lock:
            if self._stream_closed.is_set():
                self._ensure_loaded()
            if self._engine is None:  # on the CPU, which can't stream
                self.stream_lost = True
                return ""
            if self._abandoned:
                self._abandoned = False
                self._drop_stream()
            self._stream_closed.clear()
            try:
                with self._lock:
                    return self._engine.stream_feed(np.concatenate(unfed))
            except Exception as exc:  # noqa: BLE001 — see stream_lost
                self._lose_stream(exc)
                return ""

    def _lose_stream(self, exc: Exception) -> None:
        """Under _load_lock: the GPU failed during a stream. The CPU model
        loads later, in transcribe_batch, not while the user speaks."""
        self.stream_lost = True
        self._stream_failure = self._gpu_failure(exc, "GPU transcription failed")
        logger.warning("Live typing stopped (%s); the rest of this dictation "
                       "is typed after the release", self._stream_failure.reason)
        self._release()
        if getattr(exc, "crashed", False):
            self._memory_event("after worker crash")

    def _drop_stream(self) -> None:
        """Under _load_lock: close a stream nobody finished."""
        if self._stream_closed.is_set() or self._engine is None:
            return
        try:
            with self._lock:
                self._engine.stream_reset()
        except Exception as exc:  # noqa: BLE001 — the next call finds out
            logger.debug("Dropping a stream failed: %s", type(exc).__name__)
        self._stream_closed.set()

    def _transcribe_with(self, engine: Any, audio: np.ndarray) -> str:
        """Cut at quiet points into windows of at most
        ``TCPP_CHUNK_SECONDS``."""
        from verbal_code.audio import split_at_quiet_points

        audio = np.asarray(audio, dtype=np.float32)
        duration = len(audio) / self.sample_rate
        logger.info("Transcribing %.2fs of audio (transcribe.cpp)...", duration)
        if duration < _PARAKEET_MIN_SECONDS:
            return ""
        t0 = time.monotonic()
        parts: list[str] = []
        with self._lock:
            for segment in split_at_quiet_points(
                audio, self.sample_rate, TCPP_CHUNK_SECONDS
            ):
                if len(segment) / self.sample_rate < _PARAKEET_MIN_SECONDS:
                    continue
                text = engine.transcribe(segment)
                if text:
                    parts.append(text)
        logger.info("transcribe.cpp transcription done in %.2fs",
                    time.monotonic() - t0)
        return " ".join(parts)

    def retry_gpu(self) -> bool:
        """After a fallback, try the GPU again (the app calls this after a
        dictation, on its own thread). The Vulkan model is built beside the
        CPU one (a second worker, ~140 MB of RAM) and swapped in only if the
        CPU model is
        still the one loaded. A failure ends the retries until the next
        model load. Returns True when it moved to the GPU."""
        if not self.gpu_retry_pending or self.device != "cpu":
            return False
        cpu_before = self._cpu
        if cpu_before is None:
            return False
        try:
            engine = self._build_engine()
        except Exception as exc:  # noqa: BLE001 — stay on the working CPU model
            if getattr(exc, "vram_shortfall", False):
                # Another app still holds the VRAM: keep trying.
                logger.debug("GPU retry: %s", _first_line(exc))
                return False
            self.gpu_retry_pending = False
            self.fallback_reason = self._gpu_failure(exc, "GPU retry failed").reason
            logger.warning("%s; staying on the CPU until the model reloads. %s",
                           self.fallback_reason, _DOCTOR_HINT)
            return False
        with self._load_lock:
            if self._cpu is not cpu_before or self._engine is not None:
                engine.close()  # unloaded or replaced meanwhile
                return False
            with self._lock:  # waits for a transcription still running
                self._engine, self._cpu = engine, None
            self._on_gpu()
            self._retried = True
        cpu_before.close()
        gc.collect()
        logger.info("transcribe.cpp is back on the GPU")
        self._memory_event("after worker start")
        return True

    def warm_shaders(self) -> bool:
        """Transcribe noise of every shader_warmup.WARM_SECONDS length on
        the loaded Vulkan model, so Mesa's on-disk cache holds every
        pipeline a dictation needs (MCC-238). Each length takes the lock on
        its own, so a dictation that arrives meanwhile waits for one at
        most. False when no Vulkan model is loaded."""
        from verbal_code.shader_warmup import warm_signals

        t0 = time.monotonic()
        for signal in warm_signals():
            self._stream_closed.wait()  # a live dictation goes first
            with self._load_lock:
                if not self._stream_closed.is_set():
                    continue  # one started just now
                if self._engine is None:
                    return False
                with self._lock:
                    self._engine.transcribe(signal)
        logger.info("Vulkan shaders warmed in %.2fs", time.monotonic() - t0)
        return True

    def reset(self) -> None:
        """A new dictation: forget the last one's stream. Called with the
        hotkey just pressed, so a stream left open (its dictation failed) is
        closed by the first feed's thread, not here."""
        self._unfed = []
        self.stream_lost = False
        self._stream_failure = None
        self._abandoned = not self._stream_closed.is_set()

    def unload_model(self) -> None:
        """Close the model: frees its VRAM and unmaps the file, or the CPU
        fallback's memory."""
        with self._load_lock:
            self._release()


# Model choices offered in the tray's quick-switch menu, per engine.  The
# first entry of each list is that engine's default model.
AVAILABLE_MODELS: dict[str, list[str]] = {
    "parakeet": [
        # Best English accuracy; punctuated and capitalised output.
        "nemo-parakeet-tdt-0.6b-v2",
        # Multilingual (25 European languages + English).
        "nemo-parakeet-tdt-0.6b-v3",
        # Featherweight English model (~140 MB INT8) for low-end CPUs.
        "nemo-parakeet-tdt_ctc-110m",
    ],
    "sherpa": [
        # Lightweight live streaming (~57 MB download).
        "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06",
        # More accurate live streaming (~464 MB download, INT8).
        "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25",
    ],
    "whisper": [
        "distil-small.en",
        # Between distil-small.en and distil-large-v3.5 in size and accuracy.
        "distil-medium.en",
        # Faster than large-v3-turbo on short clips, with similar accuracy.
        "distil-large-v3.5",
        "base.en",
        "small.en",
        "large-v3-turbo",
    ],
    "moonshine": ["moonshine/base", "moonshine/tiny"],
    "vosk": ["vosk-model-small-en-us-0.15"],
    # Parakeet TDT 0.6B v2 Q8_0 on a Vulkan GPU (MCC-231); the names are
    # gguf_models.GGUF_MODELS keys.
    "transcribe_cpp": ["parakeet-tdt-0.6b-v2"],
}

_ENGINE_PACKAGES: dict[str, str] = {
    "parakeet": "onnx_asr",
    "sherpa": "sherpa_onnx",
    "whisper": "faster_whisper",
    "moonshine": "moonshine_onnx",
    "vosk": "vosk",
    "transcribe_cpp": "transcribe_cpp",
}

# Where each engine's model name lives in the config: stt.<section>.<key>.
_MODEL_CONFIG_KEYS: dict[str, tuple[str, str]] = {
    "parakeet": ("parakeet", "model"),
    "sherpa": ("sherpa", "model"),
    "whisper": ("whisper", "model"),
    "moonshine": ("moonshine", "model"),
    "vosk": ("vosk", "model_name"),
    "transcribe_cpp": ("transcribe_cpp", "model"),
}


def installed_engines() -> list[str]:
    """Return the engines whose Python packages are importable."""
    import importlib.util

    return [
        engine
        for engine, package in _ENGINE_PACKAGES.items()
        if importlib.util.find_spec(package) is not None
    ]


def _model_key(engine: str) -> tuple[str, str, str]:
    """Return (section, key, default model) for ``engine``; unknown engines
    resolve like whisper, matching :func:`create_transcriber`."""
    if engine not in _MODEL_CONFIG_KEYS:
        engine = "whisper"
    section, key = _MODEL_CONFIG_KEYS[engine]
    return section, key, AVAILABLE_MODELS[engine][0]


def default_engine() -> str:
    """The engine of a config that sets none: what a fresh install picks
    (MCC-252). ``transcribe_cpp`` when the installer recorded a Vulkan GPU
    and its package is there, else Parakeet on the CPU."""
    import importlib.util

    from verbal_code import vulkan

    if (vulkan.stamp_device() is not None
            and importlib.util.find_spec("transcribe_cpp") is not None):
        return "transcribe_cpp"
    return "parakeet"


def selected_engine(config: dict) -> str:
    """The config's ``stt.engine``, or :func:`default_engine`."""
    stt_cfg = config.get("stt") or {}
    return stt_cfg["engine"] if "engine" in stt_cfg else default_engine()


def current_selection(config: dict) -> tuple[str, str]:
    """Return the (engine, model) pair the config currently selects."""
    stt_cfg = config.get("stt", {})
    engine = selected_engine(config)
    section, key, default = _model_key(engine)
    model: str = (stt_cfg.get(section) or {}).get(key, default)
    if _types_live(stt_cfg, engine):
        model = TCPP_LIVE_MODEL
    return engine, model


def _types_live(stt_cfg: dict, engine: str) -> bool:
    """transcribe_cpp with live typing on, where TCPP_LIVE_MODEL replaces
    the configured model (MCC-256)."""
    return (engine == "transcribe_cpp"
            and bool(stt_cfg.get("streaming_enabled"))
            and (stt_cfg.get(engine) or {}).get("device") != "cpu")


def available_models(config: dict) -> dict[str, list[str]]:
    """:data:`AVAILABLE_MODELS` as ``config`` can use them: with live typing
    on, transcribe_cpp offers the model that streams."""
    if _types_live(config.get("stt") or {}, "transcribe_cpp"):
        return {**AVAILABLE_MODELS, "transcribe_cpp": [TCPP_LIVE_MODEL]}
    return AVAILABLE_MODELS


def apply_selection(config: dict, engine: str, model: str) -> None:
    """Write an (engine, model) choice into ``config`` in place."""
    from verbal_code.config_store import add_key

    stt_cfg = config.setdefault("stt", {})
    if "engine" in stt_cfg:
        stt_cfg["engine"] = engine
    else:
        add_key(stt_cfg, "engine", engine)
    section, key, _ = _model_key(engine)
    if engine == "transcribe_cpp" and model == TCPP_LIVE_MODEL \
            and stt_cfg.get("streaming_enabled"):
        return  # live typing chose it; ``model`` stays the batch choice
    if stt_cfg.get(section) is None:
        stt_cfg.pop(section, None)
        add_key(stt_cfg, section, {key: model})
    else:
        stt_cfg[section][key] = model


def create_transcriber(config: dict) -> TranscriberBase:
    """Instantiate and return the transcriber specified by ``config['stt']['engine']``.

    Supported engines: ``"whisper"``, ``"parakeet"``, ``"sherpa"``,
    ``"moonshine"``, ``"vosk"`` and ``"transcribe_cpp"``.
    """
    stt_cfg = config.get("stt", {})
    engine = selected_engine(config)
    sample_rate: int = config.get("audio", {}).get("sample_rate", _DEFAULT_SAMPLE_RATE)
    # Inference threads for the engines that expose it; None means one per
    # physical core (see physical_core_count).
    cpu_threads: int | None = stt_cfg.get("cpu_threads")
    _, model = current_selection(config)

    if engine == "parakeet":
        onnx_cfg = stt_cfg.get("onnx") or {}
        return ParakeetTranscriber(
            model_name=model,
            quantization=stt_cfg.get("parakeet", {}).get("quantization", "int8"),
            cpu_threads=cpu_threads,
            sample_rate=sample_rate,
            cpu_mem_arena=onnx_cfg.get("cpu_mem_arena", ONNX_CPU_MEM_ARENA_DEFAULT),
            mem_pattern=onnx_cfg.get("mem_pattern", ONNX_MEM_PATTERN_DEFAULT),
        )

    if engine == "sherpa":
        return SherpaOnnxTranscriber(
            model_name=model, cpu_threads=cpu_threads, sample_rate=sample_rate
        )

    if engine == "vosk":
        return VoskTranscriber(model_name=model, sample_rate=sample_rate)

    if engine == "moonshine":
        return MoonshineTranscriber(model_name=model, sample_rate=sample_rate)

    if engine == "transcribe_cpp":
        from verbal_code import vulkan

        tcpp_cfg = stt_cfg.get("transcribe_cpp") or {}
        return TranscribeCppTranscriber(
            model_name=model,
            n_threads=tcpp_cfg.get("n_threads") or TCPP_DEFAULT_THREADS,
            sample_rate=sample_rate,
            device_uuid=vulkan.stamp_device(),
            requested_device=tcpp_cfg.get("device", "auto"),
            gpu_required=tcpp_cfg.get("gpu_required", False),
            cpu_threads=cpu_threads,
        )

    whisper_cfg = stt_cfg.get("whisper", {})
    return WhisperTranscriber(
        model_size=model,
        device=whisper_cfg.get("device", "auto"),
        # auto: float16 on GPU, int8 on CPU (what the old default was).
        compute_type=whisper_cfg.get("compute_type", "auto"),
        device_index=whisper_cfg.get("device_index", 0),
        language=whisper_cfg.get("language", "en"),
        beam_size=whisper_cfg.get("beam_size", 2),
        batch_size=whisper_cfg.get("batch_size", 8),
        initial_prompt=whisper_cfg.get("initial_prompt", ""),
        sample_rate=sample_rate,
        cpu_threads=cpu_threads,
        gpu_required=whisper_cfg.get("gpu_required", False),
    )
