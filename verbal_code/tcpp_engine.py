"""transcribe.cpp (MCC-231): the only module that imports
``transcribe_cpp``.

:class:`Engine` loads one verified GGUF on an explicitly chosen Vulkan GPU,
runs one warm-up transcription, and then transcribes mono 16 kHz float32
PCM. Without an explicit device the library can quietly run on the CPU, so
a machine with no Vulkan GPU raises :class:`NoVulkanDevice` instead, and a
model that ends up anywhere but Vulkan is refused. ``backend="cpu"`` runs
the same file on the CPU, for the fallback (MCC-260).

The library's own log lines go to the ``verbal_code.transcribe_cpp`` logger
at DEBUG. They describe devices and buffers, never transcripts (the
privacy rule), and transcript text is never logged here. The one line that
quotes the user, about a vocabulary term, has the term removed.

The library allows one compute call at a time per model; callers serialize
:meth:`Engine.transcribe` (the transcriber's lock does).
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import tempfile
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from verbal_code import vulkan, vulkan_workarounds

_log = logging.getLogger("verbal_code.transcribe_cpp")


@contextlib.contextmanager
def _stderr_to_debug_log() -> Iterator[None]:
    """Send what native code writes to fd 2 meanwhile to the log at DEBUG.

    Importing transcribe_cpp initializes its backends, and ggml and Mesa
    print device lines straight to stderr before any log callback can be
    installed. Python code writing to stderr during the import is caught
    too; the window is the import only (about 0.1 s).
    """
    try:
        sys.stderr.flush()
        saved = os.dup(2)
    except (OSError, ValueError):  # no usable fd 2: nothing to redirect
        yield
        return
    with tempfile.TemporaryFile(mode="w+b") as capture:
        os.dup2(capture.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            capture.seek(0)
            for line in capture.read().decode("utf-8", "replace").splitlines():
                if line.strip():
                    _log.debug("%s", line.rstrip())


# Known driver workarounds (MCC-234) must be in the environment before the
# native library loads; this is the only place transcribe_cpp is imported.
_workarounds = vulkan_workarounds.apply()
if _workarounds:
    _log.info("Vulkan driver workarounds applied: %s",
              ", ".join(f"{k}={v}" for k, v in sorted(_workarounds.items())))

with _stderr_to_debug_log():
    import transcribe_cpp as tc

#: Threads per session. With the model on the GPU, 2 threads gave the same
#: latency as the library default (all cores) for a third of the CPU time:
#: 0.06 / 0.16 CPU s on the 3.8 / 15 s clips against 0.19 / 0.47
#: (MCC-227 spike, Ryzen 5 5600G + RX 9060 XT).
DEFAULT_THREADS = 2
SAMPLE_RATE = 16000
#: The library copies the weights instead of mapping them when this is set.
NO_MMAP_ENV = "TRANSCRIBE_NO_MMAP"
_WARMUP_SECONDS = 1.0
#: Live typing (MCC-256): left context, chunk and right context in ms, the
#: setting the MCC-254 spike chose (docs/live-typing-spike.md).
STREAM_LEFT_MS, STREAM_CHUNK_MS, STREAM_RIGHT_MS = 5600, 560, 560


class NoVulkanDevice(RuntimeError):
    """No Vulkan GPU is usable, so the model can't load on the GPU. The
    message is the whole reason the app shows."""

    plain_reason = True


class NotEnoughVram(NoVulkanDevice):
    """The device lacks the free VRAM the model needs (MCC-241). Can clear
    by itself, when another app frees memory."""

    vram_shortfall = True


def free_vram(device: Any) -> int | None:
    """Free VRAM on ``device``: the driver's sysfs counters by PCI address,
    else what the Vulkan memory budget reports; None when neither is known."""
    free = vulkan.free_vram(getattr(device, "device_id", None))
    if free is None:
        free = getattr(device, "memory_free", None) or None
    return free


def check_vram(device: Any, need: int | None) -> None:
    """Raise NotEnoughVram when ``device`` has less than ``need`` bytes
    free. An unknown figure lets the load go ahead."""
    if not need:
        return
    free = free_vram(device)
    if free is None or free >= need:
        return
    mib = 1024 * 1024
    raise NotEnoughVram(
        f"not enough free VRAM for Parakeet on the GPU ({free // mib} MiB "
        f"free, ~{need // mib} MiB needed): another GPU app (for example "
        "Ollama) is using it. Free it with `ollama stop <model>`, or set "
        "OLLAMA_KEEP_ALIVE shorter")


def _route_library_log(level: int, message: str) -> None:
    message = message.rstrip()
    if "vocabulary" in message:
        # "vocabulary term 'x' has characters the model cannot write": x is
        # the user's, often a name or an email address (MCC-253).
        message = re.sub(r"'.*'", "'...'", message, flags=re.DOTALL)
    if message:
        _log.debug("%s", message)


# Once, before any model loads or thread starts (the library's contract).
tc.set_log_callback(_route_library_log)


def select_device(device_uuid: str | None) -> Any:
    """The device to open (MCC-232): the one with ``device_uuid`` (the
    installer's choice), else the best hardware Vulkan GPU. Raises
    NoVulkanDevice with the reason when there is none."""
    devices = tc.backends()
    device = vulkan.choose(devices, device_uuid)
    if device is not None:
        return device
    if device_uuid:
        raise NoVulkanDevice(f"Vulkan device {device_uuid} not found")
    raise NoVulkanDevice(
        "no Vulkan GPU found (check `vulkaninfo --summary` and that "
        "mesa-vulkan-drivers is installed)")


def list_devices() -> list[dict]:
    """Every device the native runtime registered, as plain data."""
    return [{"kind": d.kind, "device_type": d.device_type,
             "description": d.description, "device_id": d.device_id,
             "device_uuid": d.device_uuid, "memory_total": d.memory_total,
             "memory_free": d.memory_free} for d in tc.backends()]


class Engine:
    """One model on one Vulkan device, or on the CPU, with one session."""

    def __init__(self, path: str, n_threads: int = DEFAULT_THREADS,
                 device_uuid: str | None = None, vram_need: int | None = None,
                 backend: str = "vulkan"):
        self.path = path
        #: "vulkan", or "cpu" (device_uuid and vram_need don't apply).
        self.backend = backend
        #: Free VRAM the device must have before the model loads (MCC-241).
        self.vram_need = vram_need
        self.n_threads = n_threads
        #: The device to open (the stamp's vulkan_device=); None: choose.
        self.device_uuid = device_uuid
        self._model: Any = None
        self._session: Any = None
        self._stream: Any = None
        self._committed = ""  # what the open stream has returned so far
        #: The device the model runs on, once loaded.
        self.device: Any = None
        #: The loaded model takes vocabulary hints (MCC-253).
        self.supports_vocabulary = False

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        """Load the model on the selected device, then warm it up."""
        device = None
        if self.backend == "vulkan":
            device = select_device(self.device_uuid)
            check_vram(device, self.vram_need)
        if os.environ.get(NO_MMAP_ENV, "") not in ("", "0"):
            _log.warning("%s is set: the model's weights are copied into RAM "
                         "instead of memory-mapped (about 730 MB more). Unset "
                         "it unless you need it.", NO_MMAP_ENV)
        # Memory-mapped (MCC-239): never no_mmap=True. The weights go to
        # VRAM through the shared page cache, so with the model on the GPU
        # the app holds ~140 MB, not the 730 MB file a second time.
        model = tc.Model(self.path, backend=self.backend, device=device,
                         no_mmap=False)
        try:
            if self.backend == "vulkan" and model.device.kind != "vulkan":
                raise NoVulkanDevice(
                    f"the model loaded on {model.device.kind}, not Vulkan")
            session = model.session(n_threads=self.n_threads)
        except BaseException:
            model.close()
            raise
        self._model, self._session, self.device = model, session, model.device
        self.supports_vocabulary = bool(model.supports("vocabulary"))
        _log.info("transcribe.cpp model on %s (%d threads)",
                  vulkan.describe(self.device),
                  self.n_threads)
        self._warm_up()

    def _warm_up(self) -> None:
        """One throwaway transcription: compiles the Vulkan pipelines and
        sizes the compute buffers, so the first dictation doesn't pay for
        it (about 50 ms in the spike)."""
        silence = np.zeros(int(SAMPLE_RATE * _WARMUP_SECONDS), dtype=np.float32)
        self._session.run(silence)
        capabilities = getattr(self._model, "capabilities", None)
        if (self.backend == "vulkan"  # live typing is GPU only
                and getattr(capabilities, "supports_streaming", False)):
            self.stream_feed(np.concatenate([silence, silence]))
            self.stream_finish()

    def transcribe(self, pcm: np.ndarray, vocabulary: Sequence[str] = ()) -> str:
        """Text for mono 16 kHz float32 ``pcm``. ``vocabulary``: terms the
        model should expect, ignored when it doesn't support them."""
        hints = ({"vocabulary": list(vocabulary)}
                 if vocabulary and self.supports_vocabulary else {})
        result = self._session.run(np.ascontiguousarray(pcm, dtype=np.float32),
                                   **hints)
        return result.text.strip()

    # ── Live typing (MCC-256) ──

    def stream_reset(self) -> None:
        """Drop an open stream and its audio."""
        stream, self._stream = self._stream, None
        self._committed = ""
        if stream is not None:
            stream.reset()

    def stream_feed(self, pcm: np.ndarray) -> str:
        """Add audio to the stream, opening one if needed. Returns the text
        committed since the last call: never revised, but it can end inside
        a word."""
        if self._stream is None:
            self._committed = ""
            self._stream = self._session.stream(
                family=tc.ParakeetBufferedStreamOptions(
                    left_ms=STREAM_LEFT_MS, chunk_ms=STREAM_CHUNK_MS,
                    right_ms=STREAM_RIGHT_MS))
        self._stream.feed(np.ascontiguousarray(pcm, dtype=np.float32))
        return self._new_text(self._stream.text().committed)

    def stream_finish(self) -> str:
        """End the stream. Returns the rest of its text."""
        if self._stream is None:
            return ""
        try:
            self._stream.finalize()
            text = self._stream.text()
            return self._new_text(text.committed or text.full)
        finally:
            self.stream_reset()

    def _new_text(self, committed: str) -> str:
        if not committed.startswith(self._committed):
            raise RuntimeError("the engine revised committed text")
        new = committed[len(self._committed):]
        self._committed = committed
        return new

    def close(self) -> None:
        """Free the session and the model (VRAM and the mapped file)."""
        with contextlib.suppress(Exception):
            self.stream_reset()
        session, model = self._session, self._model
        self._session = self._model = self.device = None
        if session is not None:
            session.close()
        if model is not None:
            model.close()


def main(argv: list[str] | None = None) -> int:
    """``--list-devices``: the devices as JSON on stdout, for
    vulkan.detect(), which runs this in a child process."""
    import argparse
    import json

    parser = argparse.ArgumentParser(prog="python -m verbal_code.tcpp_engine")
    parser.add_argument("--list-devices", action="store_true", required=True)
    parser.parse_args(argv)
    json.dump(list_devices(), sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
