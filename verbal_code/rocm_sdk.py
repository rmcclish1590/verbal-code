"""AMD's own ROCm libraries for GPUs the system's ROCm runs slowly (MCC-223).

Ubuntu's ROCm 7.1 (Linux Mint 27) builds rocBLAS without hipBLASLt, and for
RDNA4 (gfx1200, gfx1201) it ships only rocBLAS's generic fallback kernels:
Whisper on an RX 9060 XT takes 845/1075 ms where AMD's ROCm takes about
half that. hipBLASLt is the whole difference (ROCBLAS_USE_HIPBLASLT=0 on
AMD's build is as slow as Ubuntu's).

AMD publishes ROCm as pip wheels per GPU family ("TheRock"). This module
pins one release, downloads its two wheels, verifies their SHA-256, and
unpacks the libraries into ``SDK_ROOT``, outside the venv: a venv rebuild
doesn't download them again, and update.sh's venv backup doesn't copy
4.6 GB. Nothing is installed with pip.

The pinned CTranslate2 ROCm wheel links ``libamdhip64.so.7``,
``libhipblas.so.3`` and ``libhiprand.so.1`` by soname. :func:`preload`
loads the SDK's copies (and the rocBLAS/hipBLASLt behind them) with
RTLD_GLOBAL before ``ctranslate2`` is first imported, so the loader uses
them instead of the system's. That covers the app, the benchmark and
``--doctor`` alike, with no LD_LIBRARY_PATH.

The SDK is wanted only when the GPU's family is pinned here and the
system's rocBLAS lacks hipBLASLt; with AMD's ROCm 7.2 (Mint 22) nothing
changes. Set ``VERBAL_CODE_ROCM_SDK=0`` to neither install nor load it.

**To bump the pin:** download the new ``rocm_sdk_core`` and
``rocm_sdk_libraries_<family>`` wheels from ``INDEX_URL``, ``sha256sum``
them, update ``VERSION`` and ``FAMILIES`` together, then check that the
libraries still carry the sonames ``ct2_backend.ROCM_WHEEL_NEEDS`` names and
re-run the benchmark (README → GPU acceleration). AMD's index publishes no
hashes: the pins are what was downloaded over HTTPS from repo.amd.com.

Run with the venv interpreter: ``python -m verbal_code.rocm_sdk <cmd>``
(scripts/install-lib.sh does). Exit status 0 = done, 3 = not installed but
Whisper still runs on the system's ROCm, 1 = a hard failure.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass

logger = logging.getLogger(__name__)

VERSION = "7.13.0"


@dataclass(frozen=True)
class SdkWheel:
    filename: str
    size: int
    sha256: str


@dataclass(frozen=True)
class SdkFamily:
    """One of TheRock's per-GPU-family builds."""

    name: str  # TheRock's family, as in INDEX_URL
    targets: frozenset[str]  # gfx targets it has kernels for
    wheels: tuple[SdkWheel, ...]
    lib_dirs: tuple[str, ...]  # relative to the install dir

    @property
    def download_size(self) -> int:
        return sum(w.size for w in self.wheels)


FAMILIES = (
    SdkFamily(
        name="gfx120X-all",
        targets=frozenset({"gfx1200", "gfx1201"}),
        wheels=(
            SdkWheel(f"rocm_sdk_core-{VERSION}-py3-none-linux_x86_64.whl",
                     413_902_152,
                     "dacf00f3ae333907ddd1740d693cfd463f08b003a8bb9287f622eecdbf0dbde1"),
            SdkWheel(f"rocm_sdk_libraries_gfx120x_all-{VERSION}-py3-none-"
                     "linux_x86_64.whl",
                     1_062_477_188,
                     "8f3459fa698acbe17c349bdbc28d6d946f30431fbd04215e20cd8facaf210b9e"),
        ),
        lib_dirs=("_rocm_sdk_core/lib", "_rocm_sdk_libraries_gfx120X_all/lib"),
    ),
)
INDEX_URL = "https://repo.amd.com/rocm/whl/{family}/{filename}"
# Unpacked size, for the free-space check (measured: 4.6 GB for gfx120X).
UNPACKED_BYTES = 5_000_000_000

SDK_ROOT = os.path.expanduser("~/.local/share/verbal-code/rocm-sdk")
DISABLE_ENV = "VERBAL_CODE_ROCM_SDK"
# Load order: each library's dependencies first. libamdhip64 is in the
# core wheel, the rest in the family's.
PRELOAD = ("libamdhip64.so.7", "libhipblaslt.so.1", "librocblas.so.5",
           "libhipblas.so.3", "libhiprand.so.1")
# Written last into a finished install: a directory without it is partial.
_COMPLETE = ".verbal-code-complete"
# Only these top-level directories of the wheels hold libraries; the
# Python packages and dist-info beside them aren't needed.
_WANTED_PREFIX = "_rocm_sdk_"
_DOWNLOAD_TIMEOUT_SECONDS = 60
_CHUNK = 1024 * 1024

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_SKIPPED = 3


class SdkError(Exception):
    """The SDK could not be installed; the message says why."""


@dataclass(frozen=True)
class Installed:
    family: SdkFamily
    path: str

    def lib_dirs(self) -> list[str]:
        return [os.path.join(self.path, d) for d in self.family.lib_dirs]


def disabled(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return (env.get(DISABLE_ENV) or "").strip().lower() in ("0", "off", "no", "false")


def family_for(target: str) -> SdkFamily | None:
    return next((f for f in FAMILIES if target in f.targets), None)


def install_dir(family: SdkFamily, root: str | None = None) -> str:
    root = SDK_ROOT if root is None else root
    return os.path.join(root, f"{VERSION}-{family.name}")


def _stamp(family: SdkFamily) -> str:
    return "\n".join([VERSION, family.name,
                      *(f"{w.filename} {w.sha256}" for w in family.wheels)]) + "\n"


def installed(root: str | None = None) -> Installed | None:
    """The finished install of a pinned family under ``root``, or None."""
    root = SDK_ROOT if root is None else root
    for family in FAMILIES:
        path = install_dir(family, root)
        try:
            with open(os.path.join(path, _COMPLETE)) as f:
                if f.read() == _stamp(family):
                    return Installed(family, path)
        except OSError:
            continue
    return None


def wanted(report) -> SdkFamily | None:
    """The family to install for a ``gpu.GpuReport``: the ROCm backend, a
    GPU in a pinned family, and a system rocBLAS without hipBLASLt."""
    chosen = report.chosen
    if (report.recommended_backend != "rocm" or chosen is None
            or chosen.vendor != "amd" or report.rocblas_hipblaslt is not False):
        return None
    return family_for(chosen.target)


# ── Loading ──

_preloaded: Installed | None = None
_preload_tried = False


def preload(root: str | None = None, env: Mapping[str, str] | None = None,
            loader: Callable[..., object] = ctypes.CDLL) -> Installed | None:
    """Load the SDK's libraries, once per process, so ``ctranslate2`` links
    against them. Returns the install used, or None when there is none, it
    is disabled, or it failed to load (then the system's ROCm is used, as
    before). Never raises. Call it before ``ctranslate2`` is imported."""
    root = SDK_ROOT if root is None else root
    global _preloaded, _preload_tried
    if _preload_tried:
        return _preloaded
    _preload_tried = True
    if disabled(env):
        return None
    sdk = installed(root)
    if sdk is None:
        return None
    if "ctranslate2" in sys.modules:
        logger.warning("ROCm SDK not used: ctranslate2 was imported first")
        return None
    dirs = sdk.lib_dirs()
    try:
        for name in PRELOAD:
            path = next((os.path.join(d, name) for d in dirs
                         if os.path.exists(os.path.join(d, name))), None)
            if path is None:
                raise OSError(f"{name} is missing from {sdk.path}")
            loader(path, mode=ctypes.RTLD_GLOBAL)
    except OSError as exc:
        logger.warning("ROCm SDK not used, falling back to the system's "
                       "ROCm: %s", exc)
        return None
    logger.info("Using AMD ROCm %s (%s) from %s", VERSION, sdk.family.name,
                sdk.path)
    _preloaded = sdk
    return sdk


# ── Installing ──

def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def fetch_wheel(family: SdkFamily, wheel: SdkWheel, dest_dir: str,
                opener: Callable[..., object] = urllib.request.urlopen) -> str:
    """Download one wheel into ``dest_dir`` and verify its size and SHA-256.
    A partial or wrong file is deleted; nothing unverified is kept."""
    url = INDEX_URL.format(family=family.name, filename=wheel.filename)
    path = os.path.join(dest_dir, wheel.filename)
    part = path + ".part"
    _log(f"Downloading {url} (~{wheel.size // 1_000_000} MB)...")
    try:
        with opener(url, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as response, \
                open(part, "wb") as out:
            shutil.copyfileobj(response, out, _CHUNK)
    except (OSError, ValueError) as exc:
        _remove(part)
        raise SdkError(f"download failed ({exc})") from exc
    size = os.path.getsize(part)
    actual = sha256_file(part)
    if size != wheel.size or actual != wheel.sha256:
        _remove(part)
        raise SdkError(f"SHA-256 mismatch for {wheel.filename}: expected "
                       f"{wheel.sha256}, got {actual}. Nothing was installed.")
    os.replace(part, path)
    return path


def unpack_wheel(wheel_path: str, dest: str) -> None:
    """Extract the wheel's library directories into ``dest``. Refuses any
    member that would land outside it."""
    root = os.path.realpath(dest)
    try:
        with zipfile.ZipFile(wheel_path) as archive:
            for member in archive.infolist():
                if not member.filename.startswith(_WANTED_PREFIX):
                    continue
                target = os.path.realpath(os.path.join(root, member.filename))
                if os.path.commonpath([root, target]) != root:
                    raise SdkError(f"unsafe path in {os.path.basename(wheel_path)}: "
                                   f"{member.filename}")
                archive.extract(member, root)
    except (OSError, zipfile.BadZipFile) as exc:
        raise SdkError(f"could not unpack {os.path.basename(wheel_path)}: "
                       f"{exc}") from exc


def _remove(path: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.remove(path)


def remove(root: str | None = None, keep: str | None = None) -> list[str]:
    """Delete every install under ``root`` except ``keep``; the paths
    removed. Leaves ``root`` itself when something is kept."""
    root = SDK_ROOT if root is None else root
    if not os.path.isdir(root):
        return []
    removed = []
    for entry in sorted(os.listdir(root)):
        path = os.path.join(root, entry)
        if path == keep or not os.path.isdir(path) or os.path.islink(path):
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed.append(path)
    if keep is None:
        with contextlib.suppress(OSError):
            os.rmdir(root)
    return removed


def _probe_script(path: str) -> str:
    return (
        "import sys; from verbal_code import rocm_sdk; "
        f"sdk = rocm_sdk.preload(root={os.path.dirname(path)!r}); "
        "import ctranslate2; "
        "print(sdk.path if sdk else ''); print(ctranslate2.get_cuda_device_count())"
    )


RunFn = Callable[..., subprocess.CompletedProcess]


def verify(path: str, run: RunFn = subprocess.run,
           python: str = sys.executable) -> tuple[bool, str]:
    """(True, "") when a fresh interpreter preloads the install at ``path``
    and ctranslate2 then sees a GPU; else (False, why)."""
    env = {k: v for k, v in os.environ.items() if k != DISABLE_ENV}
    try:
        result = run([python, "-c", _probe_script(path)], capture_output=True,
                     text=True, timeout=120, cwd="/", env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"verification did not run: {exc}"
    # The first line may be empty (nothing preloaded): strip only the end.
    lines = result.stdout.rstrip("\n").split("\n")
    if result.returncode != 0 or len(lines) < 2:
        err = [ln for ln in result.stderr.strip().splitlines() if ln.strip()]
        return False, err[-1] if err else f"exit status {result.returncode}"
    if lines[-2] != path:
        return False, "the libraries did not load (see the app log)"
    if lines[-1].strip() in ("", "0"):
        return False, "ctranslate2 sees no GPU with these libraries"
    return True, ""


def install(family: SdkFamily, root: str | None = None,
            fetch: Callable[..., str] = fetch_wheel,
            check: Callable[[str], tuple[bool, str]] = verify,
            disk_free: Callable[[str], int] = lambda p: shutil.disk_usage(p).free,
            ) -> Installed:
    """Download, verify, unpack and test ``family``'s pinned wheels. The
    install appears complete or not at all; older pins are removed only
    after the new one works."""
    root = SDK_ROOT if root is None else root
    os.makedirs(root, exist_ok=True)
    needed = family.download_size + UNPACKED_BYTES
    free = disk_free(root)
    if free < needed:
        raise SdkError(f"needs {needed / 1e9:.1f} GB free in {root}, "
                       f"{free / 1e9:.1f} GB available")
    final = install_dir(family, root)
    with tempfile.TemporaryDirectory(prefix=".partial-", dir=root) as work:
        staged = os.path.join(work, "sdk")
        os.makedirs(staged)
        for wheel in family.wheels:
            path = fetch(family, wheel, work)
            unpack_wheel(path, staged)
            os.remove(path)  # 1.4 GB: don't keep both
        with open(os.path.join(staged, _COMPLETE), "w") as f:
            f.write(_stamp(family))
        if os.path.isdir(final):
            shutil.rmtree(final)
        os.replace(staged, final)
    ok, why = check(final)
    if not ok:
        shutil.rmtree(final, ignore_errors=True)
        raise SdkError(f"AMD's ROCm {VERSION} libraries don't work here: {why}")
    remove(root, keep=final)
    return Installed(family, final)


def ensure(report, root: str | None = None, env: Mapping[str, str] | None = None,
           do_install: Callable[..., Installed] = install) -> tuple[int, str]:
    """Bring ``root`` in line with ``report``: install the wanted family if
    missing, remove installs nobody needs. (exit code, message)."""
    root = SDK_ROOT if root is None else root
    if disabled(env):
        return EXIT_SKIPPED, f"{DISABLE_ENV}=0: not using AMD's ROCm libraries"
    family = wanted(report)
    current = installed(root)
    if family is None:
        gone = remove(root)
        return EXIT_OK, ("removed AMD's ROCm libraries (no longer needed)"
                         if gone else "not needed")
    if current is not None and current.family == family:
        return EXIT_OK, f"AMD ROCm {VERSION} ({family.name}) already installed"
    try:
        sdk = do_install(family, root)
    except SdkError as exc:
        return EXIT_SKIPPED, (f"AMD's ROCm libraries not installed: {exc}. "
                              "Whisper keeps the system's slower ROCm.")
    return EXIT_OK, f"installed AMD ROCm {VERSION} ({family.name}) in {sdk.path}"


def plan(report, root: str | None = None, env: Mapping[str, str] | None = None) -> str:
    """What :func:`ensure` would do, for update.sh --dry-run."""
    root = SDK_ROOT if root is None else root
    if disabled(env):
        return "none (disabled)"
    family = wanted(report)
    current = installed(root)
    if family is None:
        return "remove" if os.path.isdir(root) and os.listdir(root) else "none"
    if current is not None and current.family == family:
        return "keep"
    return f"download {family.download_size // 1_000_000} MB"


def describe(root: str | None = None, env: Mapping[str, str] | None = None) -> str:
    """One line for --doctor."""
    root = SDK_ROOT if root is None else root
    sdk = installed(root)
    if sdk is None:
        return "not installed (the system's ROCm is used)"
    suffix = f"; disabled by {DISABLE_ENV}=0" if disabled(env) else ""
    return f"AMD ROCm {VERSION} ({sdk.family.name}) in {sdk.path}{suffix}"


# ── CLI (scripts/install-lib.sh) ──

def main(argv: list[str] | None = None) -> int:
    from verbal_code import gpu

    parser = argparse.ArgumentParser(prog="python -m verbal_code.rocm_sdk")
    parser.add_argument("command", choices=("ensure", "plan", "status", "remove"))
    parser.add_argument("--root", default=None)
    args = parser.parse_args(argv)
    if args.command == "status":
        print(describe(args.root))
        return EXIT_OK
    if args.command == "remove":
        for path in remove(args.root):
            print(f"removed {path}")
        return EXIT_OK
    report = gpu.detect()
    if args.command == "plan":
        print(plan(report, args.root))
        return EXIT_OK
    code, message = ensure(report, args.root)
    print(message)
    return code


if __name__ == "__main__":
    sys.exit(main())
