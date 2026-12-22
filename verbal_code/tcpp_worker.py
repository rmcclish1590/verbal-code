"""transcribe.cpp in a worker process (MCC-235).

The daemon never imports ``transcribe_cpp``. :class:`WorkerEngine` has the
interface of :class:`verbal_code.tcpp_engine.Engine` (``load``,
``transcribe``, ``close``), but the model lives in a child process,
``python -m verbal_code.tcpp_worker``. Why:

* A crash in the native library ends the worker, not the app. The
  transcriber treats it as a GPU failure (MCC-233).
* ``close()`` ends the worker, which returns everything: the spike measured
  ~72 MB of host memory and 6 MiB of VRAM still held after an in-process
  ``Model.close()``, and none after the process exits.

The child is a fresh interpreter (``subprocess``, never ``fork``), so the
daemon's GTK, audio and hotkey threads aren't copied into it, and it
imports only what the engine needs.

Protocol, over the child's stdin and stdout (never a file): frames of an
8-byte header (two big-endian uint32: JSON length, payload length), a JSON
object, then raw payload bytes. Audio goes in as float32 samples, text
comes back as UTF-8. The child moves its own stdout to stderr first, so a
stray print can't corrupt the stream. Its log records come back as frames
too and are re-logged by the daemon under the same logger name, so they
reach the app's log file. Like the rest of the app, the worker logs no
transcript text.

The child ends when the daemon closes the pipe (``close()``, or the daemon
exiting, SIGKILL included: the kernel closes its end) and, should it be
stuck in native code meanwhile, when a watchdog sees it was re-parented.
``PR_SET_PDEATHSIG`` isn't used: it fires when the *thread* that started
the child exits, and the daemon starts workers from short-lived threads
(reloads, model switches).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import struct
import subprocess
import sys
import threading
from collections.abc import Sequence
from typing import Any, BinaryIO

import numpy as np

logger = logging.getLogger(__name__)

_HEADER = struct.Struct(">II")
#: In a CPU worker's environment (MCC-260): the Vulkan loader finds no
#: driver. The library starts every back end when it is imported, so a driver
#: that crashes there would take the CPU fallback down with the GPU worker.
_NO_VULKAN = {"VK_DRIVER_FILES": os.devnull, "VK_ICD_FILENAMES": os.devnull}
#: How long a worker may take to start, import the library and load.
LOAD_TIMEOUT_S = 120
#: How long close() waits for the worker to exit before killing it.
EXIT_TIMEOUT_S = 5
#: Watchdog period: how soon a worker stuck in native code notices that the
#: daemon is gone. It costs one getppid() per period.
WATCHDOG_S = 2.0


class WorkerCrashed(RuntimeError):
    """The worker process exited or its pipe broke mid-call."""

    crashed = True


class WorkerError(RuntimeError):
    """An exception the worker raised, carried back with its type name and
    the flags the transcriber reads (``plain_reason``, ``vram_shortfall``)."""

    def __init__(self, kind: str, message: str, plain_reason: bool = False,
                 vram_shortfall: bool = False):
        super().__init__(message)
        self.kind = kind
        self.plain_reason = plain_reason
        self.vram_shortfall = vram_shortfall


def _write_frame(stream: BinaryIO, header: dict, payload: bytes = b"") -> None:
    data = json.dumps(header).encode()
    stream.write(_HEADER.pack(len(data), len(payload)) + data + payload)
    stream.flush()


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    chunks = []
    while n:
        chunk = stream.read(n)
        if not chunk:
            raise EOFError("pipe closed")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def _read_frame(stream: BinaryIO) -> tuple[dict, bytes]:
    size, nbytes = _HEADER.unpack(_read_exact(stream, _HEADER.size))
    header = json.loads(_read_exact(stream, size))
    return header, _read_exact(stream, nbytes) if nbytes else b""


def _exit_description(code: int | None) -> str:
    if code is None:
        return "still running"
    if code < 0:
        return f"killed by signal {-code}"
    return f"exit code {code}"


class WorkerEngine:
    """The engine in a child process; see the module docstring."""

    def __init__(self, path: str, n_threads: int = 2,
                 device_uuid: str | None = None, vram_need: int | None = None,
                 backend: str = "vulkan",
                 python: str | None = None, env: dict[str, str] | None = None):
        self.path = path
        self.n_threads = n_threads
        self.device_uuid = device_uuid
        self.vram_need = vram_need
        self.backend = backend
        self._python = python or sys.executable
        self._env = env
        self._proc: subprocess.Popen | None = None
        # One request at a time; the transcriber serializes calls already.
        self._io_lock = threading.Lock()
        #: The device the model runs on (its description), once loaded.
        self.device: str | None = None
        #: The loaded model takes vocabulary hints (MCC-253).
        self.supports_vocabulary = False

    @property
    def loaded(self) -> bool:
        return self.device is not None and self._proc is not None

    @property
    def alive(self) -> bool:
        """The worker process is still running (it may have been killed
        while idle, by the OOM killer for example)."""
        return self._proc is not None and self._proc.poll() is None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def load(self) -> None:
        """Start the worker and load the model in it."""
        level = logging.getLogger("verbal_code").getEffectiveLevel()
        env = self._env
        if self.backend == "cpu":
            env = {**(os.environ if env is None else env), **_NO_VULKAN}
        self._proc = subprocess.Popen(
            [self._python, "-m", "verbal_code.tcpp_worker",
             "--parent", str(os.getpid()), "--log-level", str(level)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            cwd="/", env=env, close_fds=True,
        )
        logger.info("transcribe.cpp worker started (pid %d)", self._proc.pid)
        try:
            reply, _ = self._call({
                "op": "load", "path": self.path, "n_threads": self.n_threads,
                "device_uuid": self.device_uuid, "vram_need": self.vram_need,
                "backend": self.backend,
            })
        except BaseException:
            self.close()
            raise
        self.device = reply["device"]
        self.supports_vocabulary = reply.get("vocabulary", False)

    def transcribe(self, pcm: np.ndarray, vocabulary: Sequence[str] = ()) -> str:
        """Text for mono 16 kHz float32 ``pcm``, from the worker, with
        ``vocabulary`` (the user's dictionary terms) as hints."""
        data = np.ascontiguousarray(pcm, dtype=np.float32).tobytes()
        _, text = self._call({"op": "transcribe",
                              "vocabulary": list(vocabulary)}, data)
        return text.decode()

    def stream_reset(self) -> None:
        """Drop an open stream (MCC-256)."""
        self._call({"op": "stream_reset"})

    def stream_feed(self, pcm: np.ndarray) -> str:
        """Add audio to the live stream; the text committed since the last
        call (tcpp_engine.Engine.stream_feed)."""
        data = np.ascontiguousarray(pcm, dtype=np.float32).tobytes()
        _, text = self._call({"op": "stream_feed"}, data)
        return text.decode()

    def stream_finish(self) -> str:
        """End the live stream; the rest of its text."""
        _, text = self._call({"op": "stream_finish"})
        return text.decode()

    def close(self) -> None:
        """End the worker: frees all of its RAM and VRAM. Never raises."""
        proc, self._proc, self.device = self._proc, None, None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()  # EOF: the worker closes the model, exits
        except OSError:
            pass
        try:
            proc.wait(timeout=EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            logger.warning("transcribe.cpp worker %d didn't exit; killing it",
                           proc.pid)
            proc.kill()
            proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
        logger.info("transcribe.cpp worker %d stopped (%s)", proc.pid,
                    _exit_description(proc.returncode))

    def _call(self, request: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        proc = self._proc
        if proc is None:
            raise WorkerCrashed("the transcribe.cpp worker isn't running")
        with self._io_lock:
            try:
                _write_frame(proc.stdin, request, payload)
                while True:
                    header, data = _read_frame(proc.stdout)
                    if "log" not in header:
                        break
                    logging.getLogger(header["name"]).log(
                        header["log"], "%s", header["msg"])
            except (OSError, EOFError, ValueError, struct.error) as exc:
                raise self._crashed(proc) from exc
        if "error" in header:
            raise WorkerError(header["kind"], header["error"],
                              header.get("plain_reason", False),
                              header.get("vram_shortfall", False))
        return header, data

    def _crashed(self, proc: subprocess.Popen) -> WorkerCrashed:
        try:
            code = proc.wait(timeout=EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait()
        return WorkerCrashed(
            f"the transcribe.cpp worker stopped ({_exit_description(code)})")


# ── The worker process ──


class _PipeLogHandler(logging.Handler):
    """Sends log records to the daemon as frames."""

    def __init__(self, send):
        super().__init__()
        self._send = send

    def emit(self, record: logging.LogRecord) -> None:
        # Logging must never fail the worker.
        with contextlib.suppress(Exception):
            self._send({"log": record.levelno, "name": record.name,
                        "msg": record.getMessage()})


def _watch_parent(parent: int) -> None:
    import time

    while True:
        time.sleep(WATCHDOG_S)
        if os.getppid() != parent:
            os._exit(0)


def _error_reply(exc: BaseException) -> dict:
    return {"error": str(exc) or type(exc).__name__, "kind": type(exc).__name__,
            "plain_reason": bool(getattr(exc, "plain_reason", False)),
            "vram_shortfall": bool(getattr(exc, "vram_shortfall", False))}


def worker_main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m verbal_code.tcpp_worker")
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--log-level", type=int, default=logging.INFO)
    args = parser.parse_args(argv)

    # The protocol keeps private copies of stdin and stdout; fd 1 becomes
    # stderr, so nothing else can write into the stream.
    reader = os.fdopen(os.dup(0), "rb", buffering=0)
    writer = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    if os.getppid() != args.parent:
        return 0  # the daemon is already gone
    threading.Thread(target=_watch_parent, args=(args.parent,), daemon=True,
                     name="parent-watchdog").start()

    write_lock = threading.Lock()

    def send(header: dict, payload: bytes = b"") -> None:
        with write_lock:
            _write_frame(writer, header, payload)

    root = logging.getLogger()
    root.handlers[:] = [_PipeLogHandler(send)]
    root.setLevel(args.log_level)

    engine: Any = None
    try:
        while True:
            try:
                request, payload = _read_frame(reader)
            except EOFError:
                break  # the daemon closed the pipe, or exited
            op = request.get("op")
            try:
                if op == "load":
                    from verbal_code import tcpp_engine, vulkan

                    engine = tcpp_engine.Engine(
                        request["path"], n_threads=request["n_threads"],
                        device_uuid=request.get("device_uuid"),
                        vram_need=request.get("vram_need"),
                        backend=request.get("backend", "vulkan"))
                    engine.load()
                    send({"device": vulkan.describe(engine.device),
                          "vocabulary": engine.supports_vocabulary})
                elif op == "transcribe":
                    pcm = np.frombuffer(payload, dtype=np.float32)
                    send({}, engine.transcribe(
                        pcm, request.get("vocabulary") or ()).encode())
                elif op == "stream_feed":
                    pcm = np.frombuffer(payload, dtype=np.float32)
                    send({}, engine.stream_feed(pcm).encode())
                elif op == "stream_finish":
                    send({}, engine.stream_finish().encode())
                elif op == "stream_reset":
                    engine.stream_reset()
                    send({})
                else:
                    send({"error": f"unknown request {op!r}", "kind": "ValueError"})
            except Exception as exc:  # noqa: BLE001 — reported to the daemon
                send(_error_reply(exc))
    except (BrokenPipeError, OSError):
        pass  # the daemon went away mid-reply
    finally:
        if engine is not None:
            engine.close()
    return 0


if __name__ == "__main__":
    # os._exit: skip interpreter teardown of the native library's threads.
    code = worker_main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
