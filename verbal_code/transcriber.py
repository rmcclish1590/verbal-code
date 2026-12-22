import gc
import glob
import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from typing import Any

import numpy as np

logger = logging.getLogger("verbal_code")

_DEFAULT_SAMPLE_RATE = 16000
# transcribe_cpp takes audio of any length, with peak VRAM growing with it
# (RX 9060 XT: 846 MiB at 25 s, 905 at 30 s, 1160 at 45 s, 1961 at 300 s).
# Cutting a 26-27 s utterance at 25 s lost words: typed WER on the personal
# set rose from 3.2% to 3.7% (MCC-243). 30 s keeps every utterance in that
# set whole and the peak under 1000 MiB.
TCPP_CHUNK_SECONDS = 30
_MIN_SECONDS = 0.1


_SYSFS_CPU_ROOT = "/sys/devices/system/cpu"


def physical_core_count(sysfs_root: str = _SYSFS_CPU_ROOT) -> int:
    """Return the number of physical CPU cores, ignoring SMT siblings.

    Inference saturates a core per thread, so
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
    #: Engines whose partials are revisable must leave this False.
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

        The default loads the model, which downloads it, and releases it
        again; engines that can download without loading override this.
        """
        self.load_model()
        self.unload_model()


_DOCTOR_HINT = "Run 'verbal-code --doctor' for details."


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


def model_footprint(model: str, on_gpu: bool) -> tuple[int, int]:
    """(peak host RAM, VRAM) in bytes a model needs to load and run
    (MCC-209)."""
    mib = 1024 * 1024
    if on_gpu:
        return (_TCPP_HOST_PEAK_MIB.get(model, 300) * mib,
                tcpp_vram_need(model))
    return _TCPP_CPU_HOST_PEAK_MIB * mib, 0


def footprint_label(model: str, on_gpu: bool) -> str:
    """``~1.3 GB RAM`` or ``~150 MB RAM, ~0.9 GB VRAM``: model_footprint
    as the tray's model menu shows it (MCC-241)."""
    host, vram = model_footprint(model, on_gpu)
    text = f"~{_size(host)} RAM"
    return f"{text}, ~{_size(vram)} VRAM" if vram else text


def _size(nbytes: int) -> str:
    mb = nbytes / 1_000_000
    if mb < 1000:
        return f"{max(10, round(mb, -1)):.0f} MB"
    return f"{mb / 1000:.1f} GB"


class _Fallback:
    """Why the model is on the CPU; ``warn`` when that's worth a WARNING and a
    tray notification (a GPU that should have worked) rather than INFO (no
    GPU at all); ``retry`` when the cause can clear by itself (low free
    VRAM), so the GPU is tried again after later dictations (MCC-206)."""

    def __init__(self, reason: str, warn: bool = False, retry: bool = False):
        self.reason = reason
        self.warn = warn
        self.retry = retry


class GpuRequiredError(RuntimeError):
    """``stt.transcribe_cpp.gpu_required`` is on and the GPU can't be used: no CPU
    model is loaded, and the next load or dictation tries the GPU again."""


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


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

    CPU fallback (MCC-233): no usable Vulkan
    device, a failed load, or a failure during a dictation moves to the same
    model file on the CPU, in a worker of its own (MCC-260), and a
    dictation in progress is retried
    there with the same audio. ``fallback_notify`` asks the app for one
    notification per move off the GPU. ``gpu_retry_pending`` makes the app
    call :meth:`retry_gpu` after dictations. ``gpu_required`` raises
    :class:`GpuRequiredError` instead of falling back. ``device: cpu`` runs
    on the CPU from the start, without a fallback notice.

    Live typing: :meth:`transcribe_stream` yields committed text, which can
    end inside a word. There is no streaming on
    the CPU, so when the GPU fails mid-dictation, or was already lost,
    ``stream_lost`` turns True and nothing more is yielded. The caller then
    passes the whole recording to :meth:`transcribe_batch`, which does the
    usual fallback, and types what follows the text it already has.
    """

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
        vocabulary_hints: bool = True,
    ):
        self.model_name = model_name
        self.n_threads = n_threads
        #: Pass the dictionary's terms to the engine (MCC-253).
        self.vocabulary_hints = vocabulary_hints
        #: Returns the terms, asked before every dictation so an edit counts
        #: at once; the app sets it. None: no dictionary, no hints.
        self.vocabulary: Callable[[], list[str]] | None = None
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
            self._note_vocabulary(engine)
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
        self._note_vocabulary(cpu)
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

    def _note_vocabulary(self, engine: Any) -> None:
        if self.vocabulary_hints and not engine.supports_vocabulary:
            logger.info("The model '%s' takes no vocabulary hints: the "
                        "dictionary only corrects its text afterwards",
                        self.model_name)

    def _vocabulary_terms(self) -> list[str]:
        """The dictionary's terms for this dictation. Never raises: a hint
        problem must not look like a GPU failure. Never logs a term (the
        privacy rule)."""
        if not self.vocabulary_hints or self.vocabulary is None:
            return []
        try:
            # The library takes C strings: a NUL would make it refuse the run.
            return [t for t in self.vocabulary() if t.strip() and "\0" not in t]
        except Exception as exc:  # noqa: BLE001 — dictate without hints
            logger.warning("Could not read the dictionary for vocabulary "
                           "hints (%s)", type(exc).__name__)
            return []

    def _transcribe_with(self, engine: Any, audio: np.ndarray) -> str:
        """Cut at quiet points into windows of at most
        ``TCPP_CHUNK_SECONDS``."""
        from verbal_code.audio import split_at_quiet_points

        audio = np.asarray(audio, dtype=np.float32)
        duration = len(audio) / self.sample_rate
        logger.info("Transcribing %.2fs of audio (transcribe.cpp)...", duration)
        if duration < _MIN_SECONDS:
            return ""
        t0 = time.monotonic()
        parts: list[str] = []
        terms = self._vocabulary_terms()
        with self._lock:
            for segment in split_at_quiet_points(
                audio, self.sample_rate, TCPP_CHUNK_SECONDS
            ):
                if len(segment) / self.sample_rate < _MIN_SECONDS:
                    continue
                text = engine.transcribe(segment, terms)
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
    # Parakeet TDT 0.6B v2 Q8_0 (MCC-231); the names are
    # gguf_models.GGUF_MODELS keys.
    "transcribe_cpp": ["parakeet-tdt-0.6b-v2"],
}
DEFAULT_ENGINE = "transcribe_cpp"

_ENGINE_PACKAGES: dict[str, str] = {"transcribe_cpp": "transcribe_cpp"}


def installed_engines() -> list[str]:
    """Return the engines whose Python packages are importable."""
    import importlib.util

    return [
        engine
        for engine, package in _ENGINE_PACKAGES.items()
        if importlib.util.find_spec(package) is not None
    ]


def selected_engine(config: dict) -> str:
    """The config's ``stt.engine``, or :data:`DEFAULT_ENGINE`."""
    engine: str = (config.get("stt") or {}).get("engine", DEFAULT_ENGINE)
    return engine


def tcpp_device(config: dict) -> str:
    """Where transcribe_cpp should run: ``stt.transcribe_cpp.device``, and
    ``cpu`` for ``auto`` when the installer found no Vulkan GPU, so such a
    machine isn't told about a lost GPU at every load (MCC-260)."""
    from verbal_code import vulkan

    section = (config.get("stt") or {}).get("transcribe_cpp") or {}
    device: str = section.get("device", "auto")
    if (device == "auto" and not section.get("gpu_required")
            and vulkan.no_gpu_recorded()):
        return "cpu"
    return device


def current_selection(config: dict) -> tuple[str, str]:
    """Return the (engine, model) pair the config currently selects."""
    engine = selected_engine(config)
    if _types_live(config):
        return engine, TCPP_LIVE_MODEL
    section = (config.get("stt") or {}).get("transcribe_cpp") or {}
    return engine, section.get("model", AVAILABLE_MODELS["transcribe_cpp"][0])


def _types_live(config: dict) -> bool:
    """Live typing is on and the GPU it needs is there: TCPP_LIVE_MODEL then
    replaces the configured model (MCC-256)."""
    return (bool((config.get("stt") or {}).get("streaming_enabled"))
            and tcpp_device(config) != "cpu")


def available_models(config: dict) -> dict[str, list[str]]:
    """:data:`AVAILABLE_MODELS` as ``config`` can use them: with live typing
    on, transcribe_cpp offers the model that streams."""
    if _types_live(config):
        return {"transcribe_cpp": [TCPP_LIVE_MODEL]}
    return AVAILABLE_MODELS


def apply_selection(config: dict, engine: str, model: str) -> None:
    """Write an (engine, model) choice into ``config`` in place."""
    from verbal_code.config_store import add_key

    stt_cfg = config.setdefault("stt", {})
    if "engine" in stt_cfg:
        stt_cfg["engine"] = engine
    else:
        add_key(stt_cfg, "engine", engine)
    if model == TCPP_LIVE_MODEL and stt_cfg.get("streaming_enabled"):
        return  # live typing chose it; ``model`` stays the batch choice
    if stt_cfg.get(engine) is None:
        stt_cfg.pop(engine, None)
        add_key(stt_cfg, engine, {"model": model})
    else:
        stt_cfg[engine]["model"] = model


def create_transcriber(config: dict) -> TranscriberBase:
    """The transcriber ``config['stt']['engine']`` names."""
    from verbal_code import vulkan

    engine, model = current_selection(config)
    if engine != "transcribe_cpp":
        raise ValueError(f"unknown stt.engine {engine!r}")
    stt_cfg = config.get("stt") or {}
    tcpp_cfg = stt_cfg.get("transcribe_cpp") or {}
    return TranscribeCppTranscriber(
        model_name=model,
        n_threads=tcpp_cfg.get("n_threads") or TCPP_DEFAULT_THREADS,
        sample_rate=(config.get("audio") or {}).get(
            "sample_rate", _DEFAULT_SAMPLE_RATE),
        device_uuid=vulkan.stamp_device(),
        requested_device=tcpp_device(config),
        gpu_required=tcpp_cfg.get("gpu_required", False),
        # On the CPU; None means one per physical core (physical_core_count).
        cpu_threads=stt_cfg.get("cpu_threads"),
        vocabulary_hints=tcpp_cfg.get("vocabulary_hints", True),
    )
