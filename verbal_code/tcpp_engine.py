"""transcribe.cpp on Vulkan (MCC-231): the only module that imports
``transcribe_cpp``.

:class:`Engine` loads one verified GGUF on an explicitly chosen Vulkan GPU,
runs one warm-up transcription, and then transcribes mono 16 kHz float32
PCM. Without an explicit device the library can quietly run on the CPU, so
a machine with no Vulkan GPU raises :class:`NoVulkanDevice` instead, and a
model that ends up anywhere but Vulkan is refused.

The library's own log lines go to the ``verbal_code.transcribe_cpp`` logger
at DEBUG. They describe devices and buffers, never transcripts (the
privacy rule), and transcript text is never logged here.

The library allows one compute call at a time per model; callers serialize
:meth:`Engine.transcribe` (the transcriber's lock does).
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import tempfile
from collections.abc import Iterator
from typing import Any

import numpy as np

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


with _stderr_to_debug_log():
    import transcribe_cpp as tc

#: Threads per session. With the model on the GPU, 2 threads gave the same
#: latency as the library default (all cores) for a third of the CPU time:
#: 0.06 / 0.16 CPU s on the 3.8 / 15 s clips against 0.19 / 0.47
#: (MCC-227 spike, Ryzen 5 5600G + RX 9060 XT).
DEFAULT_THREADS = 2
SAMPLE_RATE = 16000
_WARMUP_SECONDS = 1.0


class NoVulkanDevice(RuntimeError):
    """No Vulkan GPU is usable, so the model can't load on the GPU."""


def _route_library_log(level: int, message: str) -> None:
    message = message.rstrip()
    if message:
        _log.debug("%s", message)


# Once, before any model loads or thread starts (the library's contract).
tc.set_log_callback(_route_library_log)


def vulkan_gpus() -> list[Any]:
    """The Vulkan devices that are GPUs, discrete ones first."""
    devices = [d for d in tc.backends() if d.kind == "vulkan"
               and d.device_type in ("gpu", "igpu")]
    return sorted(devices, key=lambda d: d.device_type != "gpu")


def describe(device: Any) -> str:
    """One line naming a device: description, PCI address, UUID."""
    parts = [device.description or device.name]
    if device.device_id:
        parts.append(f"PCI {device.device_id}")
    if device.device_uuid:
        parts.append(f"UUID {device.device_uuid}")
    return ", ".join(parts)


class Engine:
    """One model on one Vulkan device, with one session."""

    def __init__(self, path: str, n_threads: int = DEFAULT_THREADS):
        self.path = path
        self.n_threads = n_threads
        self._model: Any = None
        self._session: Any = None
        #: The device the model runs on, once loaded.
        self.device: Any = None

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        """Load the model on the first Vulkan GPU, then warm it up."""
        gpus = vulkan_gpus()
        if not gpus:
            raise NoVulkanDevice(
                "no Vulkan GPU found (check `vulkaninfo --summary` and that "
                "mesa-vulkan-drivers is installed)")
        model = tc.Model(self.path, backend="vulkan", device=gpus[0])
        try:
            if model.device.kind != "vulkan":
                raise NoVulkanDevice(
                    f"the model loaded on {model.device.kind}, not Vulkan")
            session = model.session(n_threads=self.n_threads)
        except BaseException:
            model.close()
            raise
        self._model, self._session, self.device = model, session, model.device
        _log.info("transcribe.cpp model on %s (%d threads)", describe(self.device),
                  self.n_threads)
        self._warm_up()

    def _warm_up(self) -> None:
        """One throwaway transcription: compiles the Vulkan pipelines and
        sizes the compute buffers, so the first dictation doesn't pay for
        it (about 50 ms in the spike)."""
        self._session.run(np.zeros(int(SAMPLE_RATE * _WARMUP_SECONDS),
                                   dtype=np.float32))

    def transcribe(self, pcm: np.ndarray) -> str:
        """Text for mono 16 kHz float32 ``pcm``."""
        result = self._session.run(np.ascontiguousarray(pcm, dtype=np.float32))
        return result.text.strip()

    def close(self) -> None:
        """Free the session and the model (VRAM and the mapped file)."""
        session, model = self._session, self._model
        self._session = self._model = self.device = None
        if session is not None:
            session.close()
        if model is not None:
            model.close()
