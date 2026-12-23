"""Warm Mesa's Vulkan shader cache for transcribe_cpp (MCC-238).

The GPU compiles a pipeline the first time a shape of work runs, and Mesa
keeps the result in its on-disk cache (``~/.cache/mesa_shader_cache_db``
and ``mesa_shader_cache``, shared by every program). A Mesa update empties
it. Measured on an RX 9060 XT with an empty cache: the engine's own
per-load warm-up (1 s of silence) leaves most pipelines uncompiled, so the
first dictation took 161 ms on a 3.8 s clip and 276 ms on 21 s (later
ones: 52 and 133 ms). Which pipelines
run depends on the audio's length, so :func:`warm` transcribes noise of
several lengths up to the 25 s chunk the engine cuts at. That takes about
0.5 s, after which a new process's first dictation is as fast as its
second at every length.

``python -m verbal_code.shader_warmup [--record]`` is the install and
update step: one line of output, always exit code 0. ``--record`` writes
the Mesa version it ran with to the installed-version stamp
(``mesa_version=``), which the app compares with the running Mesa at start.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

#: Lengths of audio to warm, in seconds. Up to the 25 s the engine cuts at.
WARM_SECONDS = (1, 2, 4, 8, 15, 25)
SAMPLE_RATE = 16000
STAMP_KEY = "mesa_version"


def warm_signals() -> list[np.ndarray]:
    """Low-level noise of each WARM_SECONDS length (deterministic)."""
    noise = (0.05 * np.random.default_rng(0).standard_normal(
        SAMPLE_RATE * max(WARM_SECONDS))).astype(np.float32)
    return [noise[: SAMPLE_RATE * s] for s in WARM_SECONDS]


@dataclass
class WarmResult:
    status: str  # "warmed", "skipped" or "failed"
    detail: str = ""
    seconds: float = 0.0
    mesa: str | None = None

    def describe(self) -> str:
        if self.status == "warmed":
            return (f"warmed in {self.seconds:.1f} s"
                    + (f" (Mesa {self.mesa})" if self.mesa else ""))
        return f"{self.status}: {self.detail}"


def warm(model_name: str = "parakeet-tdt-0.6b-v2", create=None,
         mesa=None) -> WarmResult:
    """Load the transcribe_cpp model on the recorded Vulkan device, warm
    every length, unload. Never raises; never downloads the model."""
    import importlib.util

    from verbal_code import gguf_models, vulkan

    mesa_version = (mesa or vulkan.mesa_version)()
    if not gguf_models.is_downloaded(model_name):
        return WarmResult("skipped", "the transcribe_cpp model isn't downloaded",
                          mesa=mesa_version)
    if vulkan.no_gpu_recorded():
        return WarmResult("skipped", "no Vulkan GPU", mesa=mesa_version)
    if create is None:
        if importlib.util.find_spec("transcribe_cpp") is None:
            return WarmResult("skipped", "transcribe.cpp isn't installed",
                              mesa=mesa_version)
        from verbal_code.transcriber import TranscribeCppTranscriber

        def create():
            # The recorded device, or the engine's own choice (an install
            # from before MCC-232 recorded none).
            return TranscribeCppTranscriber(
                model_name, device_uuid=vulkan.stamp_device(), gpu_required=True)
    t0 = time.monotonic()
    transcriber = create()
    try:
        transcriber.load_model()
        transcriber.warm_shaders()
    except Exception as exc:  # noqa: BLE001 — a warm-up never fails an install
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        if reason.startswith("no Vulkan GPU"):
            return WarmResult("skipped", reason, mesa=mesa_version)
        return WarmResult("failed", f"{type(exc).__name__}: {reason}",
                          mesa=mesa_version)
    finally:
        transcriber.unload_model()
    return WarmResult("warmed", seconds=time.monotonic() - t0, mesa=mesa_version)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m verbal_code.shader_warmup")
    parser.add_argument("--record", action="store_true",
                        help="write the Mesa version to the installed-version "
                             "stamp after a successful warm-up")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    result = warm()
    if args.record and result.status == "warmed" and result.mesa:
        from verbal_code import vulkan

        vulkan.set_stamp_field(STAMP_KEY, result.mesa)
    print(result.describe())
    return 0


if __name__ == "__main__":
    sys.exit(main())
