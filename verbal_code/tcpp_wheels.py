"""The transcribe.cpp wheels, pinned by SHA-256 (MCC-231).

``pyproject.toml`` pins the versions in its ``transcribe-cpp`` extra, but
``pip install -e .`` doesn't install that extra: install.sh and update.sh
call ``python -m verbal_code.tcpp_wheels ensure``, which installs exactly
these two files with ``pip --require-hashes``, so a swapped or corrupted
wheel is refused before anything is unpacked. A failure leaves the rest of
the install working; the engine then reports itself as not installed.

The native wheel carries ggml with its Vulkan backend (22.9 MB); the Python
wheel is the ctypes binding. Pin values from the MCC-227 spike
(docs/transcribe-cpp-vulkan-spike.md, Setup). **To bump:** download both
wheels from PyPI, ``sha256sum`` them, update :data:`VERSION` and
:data:`WHEELS` together with the extra in ``pyproject.toml``
(``test_pyproject_pins_match`` checks), then rerun the benchmark.

Imports nothing from transcribe_cpp: it must work when the package is
missing or broken.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import subprocess
import sys
import tempfile
from typing import NamedTuple

VERSION = "0.6.0"


class Wheel(NamedTuple):
    distribution: str
    filename: str
    sha256: str


WHEELS: tuple[Wheel, ...] = (
    Wheel("transcribe-cpp", "transcribe_cpp-0.6.0-py3-none-any.whl",
          "332a5bd73a62b6d63d6b2f06e4b52d9b3c2322de3674ba34609e75947cfae6b1"),
    Wheel("transcribe-cpp-native",
          "transcribe_cpp_native-0.6.0-py3-none-manylinux_2_27_x86_64."
          "manylinux_2_28_x86_64.whl",
          "3e3bad2ba39de3ba6ebd3e9bee2a7a8bc50cf90e016394ba5be4d9703af90fbb"),
)


def requirements() -> str:
    """A pip requirements file that admits only the pinned files."""
    return "".join(f"{w.distribution}=={VERSION} --hash=sha256:{w.sha256}\n"
                   for w in WHEELS)


def installed_versions() -> dict[str, str | None]:
    """Each pinned distribution's installed version, or None."""
    versions: dict[str, str | None] = {}
    for wheel in WHEELS:
        try:
            versions[wheel.distribution] = importlib.metadata.version(
                wheel.distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[wheel.distribution] = None
    return versions


def is_current() -> bool:
    """Both wheels installed at the pinned version."""
    return all(v == VERSION for v in installed_versions().values())


def install_command(requirements_path: str) -> list[str]:
    return [sys.executable, "-m", "pip", "install", "--quiet",
            "--disable-pip-version-check", "--require-hashes", "--no-deps",
            "--only-binary=:all:", "--force-reinstall", "-r", requirements_path]


def install(run=subprocess.run) -> tuple[bool, str]:
    """Install the pinned wheels, hash-checked. (ok, message)."""
    fd, path = tempfile.mkstemp(prefix="verbal-code-tcpp-", suffix=".txt")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(requirements())
        result = run(install_command(path), capture_output=True, text=True)
    finally:
        os.remove(path)
    if result.returncode == 0:
        return True, f"transcribe.cpp {VERSION} installed (SHA-256 verified)"
    output = (result.stderr or "") + (result.stdout or "")
    if "DO NOT MATCH THE HASHES" in output:
        why = ("a downloaded wheel did not match its pinned SHA-256, so "
               "nothing was installed")
    elif "No matching distribution" in output or "Could not find" in output:
        why = "PyPI has no matching wheel for this machine, or it is unreachable"
    else:
        lines = [ln for ln in output.strip().splitlines() if ln.strip()]
        why = lines[-1] if lines else f"pip exited {result.returncode}"
    return False, (f"transcribe.cpp {VERSION} was not installed: {why}. The "
                   "rest of Verbal Code is unaffected; the transcribe_cpp "
                   "engine stays unavailable until ./update.sh succeeds.")


def ensure(run=subprocess.run) -> tuple[bool, str]:
    """Install the wheels unless both are already at the pinned version."""
    if is_current():
        return True, f"transcribe.cpp {VERSION} already installed"
    return install(run)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m verbal_code.tcpp_wheels")
    parser.add_argument("command", choices=("ensure", "status", "requirements"))
    args = parser.parse_args(argv)
    if args.command == "requirements":
        sys.stdout.write(requirements())
        return 0
    if args.command == "status":
        versions = installed_versions()
        print(" ".join(f"{d}={v or 'missing'}" for d, v in versions.items()))
        return 0 if is_current() else 1
    ok, message = ensure()
    print(message, file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
