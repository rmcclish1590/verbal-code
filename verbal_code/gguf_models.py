"""Allow-listed, verified GGUF model files for the transcribe.cpp engine
(MCC-230).

transcribe.cpp loads a single GGUF file. The first use of a model downloads
it from Hugging Face at a pinned commit into
``~/.cache/verbal-code/gguf/<file name>``. Only models listed in
:data:`GGUF_MODELS` are ever downloaded. A download goes to a temporary
``.part`` file, is checked against the pinned size and SHA-256, and only then
renamed into place, so an interrupted or tampered download never looks
cached.

A file already in the cache is checked once, size and SHA-256, before its
first load. The result is recorded next to it (``<file>.verified``: size,
mtime and digest), so later loads, such as a reload after an idle release,
compare size and mtime instead of hashing 730 MB again. A file that fails the
check is removed, so the next load downloads it afresh, and the failure
raises :class:`GgufVerificationError` with the reason.

This module imports no GPU library: the daemon uses it to download and check
files, and the speech engine only receives a verified path.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import BinaryIO

logger = logging.getLogger("verbal_code")

DEFAULT_GGUF_CACHE_DIR = os.path.expanduser("~/.cache/verbal-code/gguf")

_URL = "https://huggingface.co/{repo}/resolve/{revision}/{filename}"
_BLOCK_SIZE = 1 << 20
_VERIFIED_SUFFIX = ".verified"


@dataclass(frozen=True)
class GgufModel:
    """One downloadable model file, pinned by commit, size and digest."""

    repo: str
    revision: str
    filename: str
    size: int
    sha256: str
    #: Can transcribe while audio arrives (live typing, MCC-256).
    streams: bool = False
    #: Shown before the download when the terms are more than attribution.
    licence: str = ""

    @property
    def url(self) -> str:
        return _URL.format(repo=self.repo, revision=self.revision,
                           filename=self.filename)


#: Model name (as in the config and the tray) -> pinned file. Values measured
#: and checked in the MCC-227 spike (docs/transcribe-cpp-vulkan-spike.md,
#: Setup), against Hugging Face's LFS SHA-256.
GGUF_MODELS: dict[str, GgufModel] = {
    # Parakeet TDT 0.6B v2, Q8_0 (CC-BY-4.0): the Gate 0 default (MCC-229).
    "parakeet-tdt-0.6b-v2": GgufModel(
        repo="handy-computer/parakeet-tdt-0.6b-v2-gguf",
        revision="58239cf6d0ecb0af921e7936c1e5e0a8dba91dbb",
        filename="parakeet-tdt-0.6b-v2-Q8_0.gguf",
        size=729_574_912,
        sha256="f0d0e99cebb6d3b83f1f7069b82b5d3c2e39a54545b0da039cb4bafd9c4e5caa",
    ),
    # Parakeet Unified EN 0.6B, Q8_0: live typing (docs/live-typing-spike.md,
    # MCC-254). Loaded only when stt.streaming_enabled is on.
    "parakeet-unified-en-0.6b": GgufModel(
        repo="handy-computer/parakeet-unified-en-0.6b-gguf",
        revision="843b1b175ace04f5a89d379c79e2518c0d065b25",
        filename="parakeet-unified-en-0.6b-Q8_0.gguf",
        size=731_357_568,
        sha256="4b50b6dd862bf6e346929aaf4f5eaacec003bfa3f56462d6c874b41ef2f38795",
        streams=True,
        licence="NVIDIA Open Model License, "
                "https://www.nvidia.com/en-us/agreements/enterprise-software/"
                "nvidia-open-model-license/",
    ),
}


class GgufVerificationError(RuntimeError):
    """A model file failed its size or SHA-256 check and was removed; the
    next load downloads it again. The message is safe to show the user."""


def _entry(name: str) -> GgufModel:
    try:
        return GGUF_MODELS[name]
    except KeyError:
        raise ValueError(
            f"Unknown transcribe.cpp model {name!r}: not one of "
            f"{', '.join(sorted(GGUF_MODELS))}"
        ) from None


def cache_dir_or_default(cache_dir: str | None) -> str:
    """``cache_dir``, or the module's default read at call time (tests
    point it at a scratch directory)."""
    return cache_dir or DEFAULT_GGUF_CACHE_DIR


def model_path(name: str, cache_dir: str | None = None) -> str:
    """Where ``name``'s file lives in the cache, downloaded or not."""
    return os.path.join(cache_dir_or_default(cache_dir), _entry(name).filename)


def is_downloaded(name: str, cache_dir: str | None = None) -> bool:
    """True when the file is in the cache at its pinned size. Doesn't hash
    it; :func:`verified_path` does that before the first load."""
    try:
        return os.path.getsize(model_path(name, cache_dir)) == _entry(name).size
    except OSError:
        return False


def _fingerprint(path: str) -> str:
    st = os.stat(path)
    return f"{st.st_size} {st.st_mtime_ns}"


def _read_record(path: str) -> str | None:
    try:
        with open(path + _VERIFIED_SUFFIX) as f:
            return f.read().strip()
    except OSError:
        return None


def _write_record(path: str, digest: str) -> None:
    try:
        with open(path + _VERIFIED_SUFFIX, "w") as f:
            f.write(f"{_fingerprint(path)} {digest}\n")
    except OSError as exc:  # the next load just hashes again
        logger.debug("Could not record the verified model file: %s", exc)


def _remove(path: str) -> None:
    for p in (path, path + _VERIFIED_SUFFIX):
        with contextlib.suppress(FileNotFoundError):
            os.remove(p)


def _sha256_file(path: str) -> str:
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(_BLOCK_SIZE):
            sha256.update(block)
    return sha256.hexdigest()


def check_file(name: str, cache_dir: str | None = None) -> str | None:
    """Why the cached file fails its check, or None when it passes (or
    isn't there). Never removes anything: ``--doctor`` reports with it."""
    entry = _entry(name)
    path = model_path(name, cache_dir)
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    if size != entry.size:
        return f"size is {size:,} bytes, expected {entry.size:,}"
    record = _read_record(path)
    if record == f"{_fingerprint(path)} {entry.sha256}":
        return None
    digest = _sha256_file(path)
    if digest != entry.sha256:
        return f"SHA-256 is {digest}, expected {entry.sha256}"
    _write_record(path, digest)
    return None


def verified_path(name: str, cache_dir: str | None = None) -> str:
    """The cached file's path once it passes its size and SHA-256 check.

    Raises FileNotFoundError when it isn't downloaded, and
    GgufVerificationError (after removing the file) when it fails.
    """
    path = model_path(name, cache_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(f"transcribe.cpp model {name!r} is not "
                                f"downloaded ({path})")
    problem = check_file(name, cache_dir)
    if problem is not None:
        _remove(path)
        raise GgufVerificationError(
            f"The {name} model file failed its check ({problem}) and was "
            "removed; it downloads again on the next load"
        )
    return path


def ensure_downloaded(
    name: str,
    cache_dir: str | None = None,
    opener: Callable[[str], BinaryIO] | None = None,
) -> str:
    """Return the verified path of ``name``, downloading it first if needed.

    Raises ValueError for a model outside the allow-list (nothing is
    fetched), and GgufVerificationError when a cached file or a fresh
    download fails its check. ``opener`` replaces ``urllib.request.urlopen``
    in tests.
    """
    entry = _entry(name)
    cache_dir = cache_dir_or_default(cache_dir)
    path = model_path(name, cache_dir)
    if os.path.exists(path):
        return verified_path(name, cache_dir)

    os.makedirs(cache_dir, exist_ok=True)
    clean_partial(cache_dir)
    fd, part = tempfile.mkstemp(dir=cache_dir, prefix=f".{entry.filename}.",
                                suffix=".part")
    try:
        logger.info("Downloading the transcribe.cpp model '%s' (%d MB)...",
                    name, entry.size // 1_000_000)
        with os.fdopen(fd, "wb") as out:
            size, digest = _download(entry.url, out, opener)
        if size != entry.size or digest != entry.sha256:
            raise GgufVerificationError(
                f"The {name} model download failed its check ({size:,} bytes, "
                f"SHA-256 {digest}; expected {entry.size:,} bytes, "
                f"{entry.sha256}) and was discarded"
            )
        # Rename into place last: an interrupted download leaves only the
        # .part file, which never looks cached.
        os.replace(part, path)
        _write_record(path, digest)
        logger.info("transcribe.cpp model '%s' saved to %s", name, path)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return path


def _download(url: str, out: BinaryIO,
              opener: Callable[[str], BinaryIO] | None) -> tuple[int, str]:
    """Stream ``url`` into ``out``; return (bytes written, SHA-256 hex)."""
    sha256 = hashlib.sha256()
    size = 0
    open_url = opener or urllib.request.urlopen
    with open_url(url) as response:  # noqa: S310 — pinned https URL
        while block := response.read(_BLOCK_SIZE):
            sha256.update(block)
            out.write(block)
            size += len(block)
    return size, sha256.hexdigest()


def clean_partial(cache_dir: str | None = None) -> int:
    """Remove leftover ``.part`` files from interrupted downloads; returns
    how many. A download that was killed (not interrupted) can't clean up
    after itself."""
    removed = 0
    cache_dir = cache_dir_or_default(cache_dir)
    try:
        names = os.listdir(cache_dir)
    except OSError:
        return 0
    for entry in names:
        if entry.startswith(".") and entry.endswith(".part"):
            try:
                os.remove(os.path.join(cache_dir, entry))
                removed += 1
            except OSError:
                pass
    return removed
