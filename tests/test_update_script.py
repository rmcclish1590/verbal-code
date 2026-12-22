"""update.sh end to end (MCC-193), against a scratch HOME.

Each test copies the scripts into a throwaway git checkout and runs them
with HOME pointing at a temp dir. The venv's ``python`` is a bash stub:
``-m pip`` logs its arguments and fails on demand (``FAKE_FAIL``), and
``-m verbal_code`` with no arguments idles like the running app. The
scripts' process match is anchored on the scratch HOME's venv path, so the
real Verbal Code is never stopped.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# Where CTranslate2 keeps its library, under site-packages.
CT2_LIB = "ctranslate2.libs/libctranslate2-x.so"

FAKE_PYTHON = r"""#!/usr/bin/env bash
venv="$(cd "$(dirname "$0")/.." && pwd)"
if [ "${1:-}" = -m ] && [ "${2:-}" = pip ]; then
    shift 2
    echo "pip $*" >> "$FAKE_LOG"
    case "$1" in
        show)
            for arg in "${@:2}"; do
                case "$arg" in
                    -*) ;;
                    *) [[ " ${FAKE_INSTALLED:-} " == *" $arg "* ]]
                       exit ;;
                esac
            done ;;
        wheel)
            [ "${FAKE_FAIL:-}" = build ] && { echo "error: build broke" >&2; exit 1; }
            exit 0 ;;
        install)
            if [[ " $* " == *" --dry-run "* ]]; then
                [ "${FAKE_FAIL:-}" = resolve ] && exit 1
                # An extra with no build for this Python (MCC-216).
                if [ -n "${FAKE_UNRESOLVABLE:-}" ] \
                    && [[ "$*" == *"[$FAKE_UNRESOLVABLE]"* ]]; then
                    exit 1
                fi
                echo "Would install verbal-code-0.1.0"
                exit 0
            fi
            pid_file="$FAKE_LOG.app-pid"
            if [ -f "$pid_file" ] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
                echo "app running during install" >> "$FAKE_LOG"
            fi
            touch "$venv/deployed-marker"
            # pip's post-install resolver note about another package.
            if [ -n "${FAKE_RESOLVER_NOTE:-}" ]; then
                printf '%s %s %s\n' \
                    "ERROR: pip's dependency resolver does not currently take" \
                    "into account all the packages that are installed. This" \
                    "behaviour is the source of the following dependency conflicts." >&2
                echo "$FAKE_RESOLVER_NOTE" >&2
            fi
            # PyPI's CTranslate2 put back over the ROCm build (MCC-257).
            if [[ " $* " == *" --force-reinstall "* ]]; then
                echo "force-reinstall ${*: -1}" >> "$FAKE_LOG"
                [ "${FAKE_FAIL:-}" = ct2 ] && { echo "no network" >&2; exit 1; }
                echo "pypi build" > "$venv/lib/python3.14/site-packages/$CT2_LIB"
                exit 0
            fi
            [ "${FAKE_FAIL:-}" = deploy ] && exit 1
            exit 0 ;;
        check)
            # FAKE_PIP_CHECK, or FAKE_PIP_CHECK_AFTER_DEPLOY once deployed.
            out=${FAKE_PIP_CHECK:-}
            if [ -f "$venv/deployed-marker" ] \
                && [ -n "${FAKE_PIP_CHECK_AFTER_DEPLOY:-}" ]; then
                out=$FAKE_PIP_CHECK_AFTER_DEPLOY
            fi
            [ -z "$out" ] && { echo "No broken requirements found."; exit 0; }
            echo "$out"
            exit 1 ;;
    esac
    exit 0
fi
# The real dependency check (MCC-202): Verbal Code's tree from the test
# interpreter's metadata, `pip check` answered by this stub.
if [ "${1:-}" = -m ] && [ "${2:-}" = verbal_code.depcheck ]; then
    echo "depcheck ${*:3}" >> "$FAKE_LOG"
    exec "$FAKE_REAL_PYTHON" -m verbal_code.depcheck --pip-python "$0" "${@:3}"
fi
# The transcribe.cpp wheels (MCC-231): FAKE_TCPP=install|fail|current.
if [ "${1:-}" = -m ] && [ "${2:-}" = verbal_code.tcpp_wheels ]; then
    echo "tcpp ${*:3}" >> "$FAKE_LOG"
    case "${3:-}:${FAKE_TCPP:-current}" in
        ensure:install) echo "transcribe.cpp 0.6.0 installed (SHA-256 verified)" ;;
        ensure:fail) echo "transcribe.cpp 0.6.0 was not installed:" \
                          "a wheel did not match its pinned SHA-256" >&2
                     exit 1 ;;
        ensure:*) echo "transcribe.cpp 0.6.0 already installed" ;;
        status:current) exit 0 ;;
        status:*) exit 1 ;;
    esac
    exit 0
fi
# The shader warm-up (MCC-238): FAKE_WARMUP = skip (default), warm, fail.
if [ "${1:-}" = -m ] && [ "${2:-}" = verbal_code.shader_warmup ]; then
    echo "warmup ${*:3}" >> "$FAKE_LOG"
    case "${FAKE_WARMUP:-skip}" in
        warm) stamp="$HOME/.local/share/verbal-code/installed-version"
              { grep -v '^mesa_version=' "$stamp"
                echo "mesa_version=26.2.4-1ubuntu1"; } > "$stamp.new"
              mv "$stamp.new" "$stamp"
              echo "warmed in 0.5 s (Mesa 26.2.4-1ubuntu1)" ;;
        fail) echo "boom" >&2; exit 1 ;;
        *) echo "skipped: no Vulkan GPU found" ;;
    esac
    exit 0
fi
# The Vulkan device (MCC-232): FAKE_VULKAN_LINE.
if [ "${1:-}" = -m ] && [ "${2:-}" = verbal_code.vulkan ]; then
    echo "vulkan" >> "$FAKE_LOG"
    echo "${FAKE_VULKAN_LINE:-vulkan_device=none missing=none}"
    exit 0
fi
# Engines that are gone (MCC-260): FAKE_RETIRED (the packages), FAKE_FAIL=
# retired, FAKE_RETIRED_NOTE (the config selects one).
if [ "${1:-}" = -m ] && [ "${2:-}" = verbal_code.retired ]; then
    echo "retired $3" >> "$FAKE_LOG"
    case "$3" in
        packages) [ "${FAKE_FAIL:-}" = retired ] && exit 1
                  [ -z "${FAKE_RETIRED:-}" ] || tr ' ' '\n' <<< "$FAKE_RETIRED" ;;
        engine) echo "${FAKE_RETIRED_NOTE:-}" ;;
    esac
    exit 0
fi
# The engine move offer (MCC-255): FAKE_MOVE=yes|fail|wait, else silent.
if [ "${1:-}" = -m ] && [ "${2:-}" = verbal_code.engine_move ]; then
    echo "move ${*:3}" >> "$FAKE_LOG"
    case "${FAKE_MOVE:-}" in
        yes) sed -i 's/engine: parakeet/engine: transcribe_cpp/' "$5" ;;
        fail) echo "The move failed (checksum)" >&2; exit 1 ;;
        wait) echo $$ > "$FAKE_LOG.move-pid"; sleep 30 ;;
    esac
    exit 0
fi
# install.sh reads the configured model through the app's own code.
if [ "${1:-}" = -c ] && [[ "${2:-}" == *current_selection* ]]; then
    selection=${FAKE_SELECTION:-parakeet nemo-parakeet-tdt-0.6b-v2}
    # install-lib's selected_engine prints the engine alone.
    if [[ "$2" == *"[0]"* ]]; then selection=${selection%% *}; fi
    echo "$selection"
    exit 0
fi
if [ "${1:-}" = -m ] && [ "${2:-}" = verbal_code ]; then
    case "$*" in *--set-model*|*--download-model*)
        echo "app ${*:3}" >> "$FAKE_LOG"; exit 0 ;;
    esac
    case "${3:-}" in
        --doctor) echo "Verdict: ${FAKE_VERDICT:-CPU (no GPU)}"; exit 0 ;;
        --version)
            [ "${FAKE_FAIL:-}" = health ] && exit 1
            echo "Verbal Code 0.1.0"; exit 0 ;;
        --list-models) echo "parakeet nemo-parakeet-tdt-0.6b-v2"; exit 0 ;;
        "")
            echo $$ > "$FAKE_LOG.app-pid"
            trap 'exit 0' TERM
            while :; do sleep 0.05; done ;;
    esac
    exit 0
fi
exec python3 "$@"
"""

# An "old" launcher that really starts the stub app, for restart tests.
LIVE_LAUNCHER = (
    "#!/usr/bin/env bash\n"
    'exec "$HOME/.local/share/verbal-code/venv/bin/python" -m verbal_code "$@"\n'
)

# python3 -m venv makes a venv around the stub interpreter above (a rebuild,
# MCC-217); every other python3 call goes to the real one.
FAKE_SYSTEM_PYTHON3 = r"""
if [ "${1:-}" = -m ] && [ "${2:-}" = venv ]; then
    dest="${!#}"
    echo "venv created" >> "$FAKE_LOG"
    [ "${FAKE_FAIL:-}" = venv ] && exit 1
    mkdir -p "$dest/bin"
    cp "$FAKE_VENV_PYTHON" "$dest/bin/python"
    chmod +x "$dest/bin/python"
    version=$("$FAKE_REAL_PYTHON3" -c \
        'import sys; print("%d.%d.%d" % sys.version_info[:3])')
    printf 'home = /usr/bin\nversion = %s\n' "$version" > "$dest/pyvenv.cfg"
    exit 0
fi
exec "$FAKE_REAL_PYTHON3" "$@"
"""

# System tools the scripts call that must not touch the real machine.
FAKE_TOOLS = {
    # Every system package "installed", except those in FAKE_MISSING_APT
    # (never installed) and FAKE_REMOVED_APT (removed, config left behind).
    "dpkg-query": ('for a; do case " ${FAKE_MISSING_APT:-} " in'
                   ' *" $a "*) exit 1 ;; esac;'
                   ' case " ${FAKE_REMOVED_APT:-} " in'
                   ' *" $a "*) printf config-files; exit 0 ;; esac; done;'
                   ' printf installed'),
    # Wayland setup checks (MCC-219): group membership and the ydotool daemon.
    "id": 'echo "${FAKE_GROUPS:-users input}"',
    "ydotool": "exit 0",
    "systemctl": 'exit "${FAKE_SYSTEMCTL_RC:-0}"',
    # Never runs its arguments; a test that expects a call names a log.
    "sudo": ('[ -n "${FAKE_SUDO_LOG:-}" ] || {'
             ' echo "sudo must not run in tests: $*" >&2; exit 1; }\n'
             'echo "$*" >> "$FAKE_SUDO_LOG"; exit "${FAKE_SUDO_RC:-0}"'),
    "gtk-update-icon-cache": "exit 0",
    "update-desktop-database": "exit 0",
    "python3": FAKE_SYSTEM_PYTHON3,
}

REAL_PYTHON3 = shutil.which("python3") or sys.executable
SYSTEM_MINOR = subprocess.run(
    [REAL_PYTHON3, "-c", 'import sys; print("%d.%d" % sys.version_info[:2])'],
    capture_output=True, text=True, check=True,
).stdout.strip()

GIT_ENV = {
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
}


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "init.defaultBranch=main", *args],
        cwd=cwd,
        env={**os.environ, **GIT_ENV},
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write_exe(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


def _digest_tree(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


class Sandbox:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.home = tmp / "home"
        self.repo = tmp / "repo"
        self.log = tmp / "calls.log"
        self.venv = self.home / ".local/share/verbal-code/venv"
        self.config_dir = self.home / ".config/verbal-code"
        self.launcher = self.home / ".local/bin/verbal-code"
        self.stamp = self.home / ".local/share/verbal-code/installed-version"
        self.backup = self.home / ".local/share/verbal-code/update-backup"
        self.fakebin = tmp / "fakebin"
        self.extra_env: dict[str, str] = {}

        for rel in ("update.sh", "install.sh", "scripts/install-lib.sh", "config.yaml",
                    "assets/verbal-code.svg", "verbal_code/__init__.py"):
            dest = self.repo / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, dest)
        _git(self.repo, "init", "-q")
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-qm", "initial")

        for name, body in FAKE_TOOLS.items():
            _write_exe(self.fakebin / name, f"#!/usr/bin/env bash\n{body}\n")
        self.venv_python = tmp / "fake-venv-python"
        _write_exe(self.venv_python, FAKE_PYTHON)
        self.log.touch()
        self.os_release = tmp / "os-release"
        self.os_release.write_text('NAME="Linux Mint"\nVERSION_ID="27"\n')

    # ── State helpers ──
    def install(self) -> None:
        """An existing install: venv, old launcher, stamp and user data."""
        _write_exe(self.venv / "bin/python", FAKE_PYTHON)
        (self.venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
        _write_exe(self.launcher, "#!/usr/bin/env bash\n# old launcher\n")
        self.stamp.write_text("version=0.0.9\ncommit=0ldc0de\n")
        self.config_dir.mkdir(parents=True)
        (self.config_dir / "config.yaml").write_text(
            "hotkey:\n  combo: [ctrl, alt]\nstt:\n  engine: parakeet\n"
            "  model: nemo-parakeet-tdt-0.6b-v3\nlogging:\n"
            "  file: ~/.config/verbal-code/vc-logging.log\n"
        )
        (self.config_dir / "dictionary.json").write_text('{"terms": ["liatrio"]}')
        (self.config_dir / "vc-logging.log").write_text("INFO started\n")
        sherpa = self.home / ".cache/verbal-code/sherpa-onnx/model"
        sherpa.mkdir(parents=True)
        (sherpa / "encoder.onnx").write_bytes(b"\x00" * 64)
        hub = self.home / ".cache/huggingface/hub/models--istupakov--parakeet-x/blobs"
        hub.mkdir(parents=True)
        (hub / "weights").write_bytes(b"\x01" * 64)

    def install_rocm(self) -> None:
        """An install with the ROCm path of before MCC-257."""
        self.install()
        self.stamp.write_text("version=0.0.9\ncommit=0ldc0de\ngpu_backend=rocm\n"
                              "ct2_wheel=ctranslate2-x.whl\nrocm_ld_path=1\n")
        self.launcher.write_text("export LD_LIBRARY_PATH=/opt/rocm/lib\n")
        self.ct2_lib.parent.mkdir(parents=True)
        self.ct2_lib.write_bytes(b"\x7fELF\x00libamdhip64.so.7\x00")
        for name in ("rocm-sdk/7.13.0/lib/librocblas.so", "wheels/ctranslate2-x.whl"):
            file = self.venv.parent / name
            file.parent.mkdir(parents=True)
            file.write_bytes(b"\x00" * 2_000_000)

    @property
    def ct2_lib(self) -> Path:
        return self.venv / "lib/python3.14/site-packages" / CT2_LIB

    def rocm_left(self) -> list[str]:
        """What is still there of the ROCm path."""
        left = [n for n in ("rocm-sdk", "wheels") if (self.venv.parent / n).exists()]
        if b"libamdhip64" in self.ct2_lib.read_bytes():
            left.append("ct2")
        if "LD_LIBRARY_PATH" in self.launcher.read_text():
            left.append("launcher")
        stamp = self.stamp.read_text()
        return left + [k for k in ("gpu_backend", "ct2_wheel", "rocm_ld_path")
                       if k in stamp]

    def make_stale(self, built: str = "3.1.5", dangling: bool = False,
                   extras: tuple[str, ...] = ()) -> None:
        """The venv as an OS upgrade leaves it (MCC-217): built for another
        Python, its interpreter symlink possibly dangling, with the extras'
        distributions under its old site-packages."""
        minor = ".".join(built.split(".")[:2])
        (self.venv / "pyvenv.cfg").write_text(
            f"home = /usr/bin\nversion = {built}\n")
        if dangling:
            (self.venv / "bin/python").unlink()
            (self.venv / "bin/python").symlink_to(f"/nonexistent/python{minor}")
        site = self.venv / f"lib/python{minor}/site-packages"
        site.mkdir(parents=True)
        for dist in extras:
            (site / f"{dist}-1.0.dist-info").mkdir()
        (self.venv / "old-venv-marker").touch()

    def user_data(self) -> dict[str, str]:
        return {
            **_digest_tree(self.config_dir),
            **_digest_tree(self.home / ".cache"),
        }

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines()

    def real_installs(self) -> list[str]:
        return [c for c in self.calls()
                if c.startswith("pip install") and "--dry-run" not in c
                and c != "pip install --quiet pytest ruff"]

    def env(self) -> dict[str, str]:
        return {
            **os.environ,
            **GIT_ENV,
            "HOME": str(self.home),
            "OS_RELEASE": str(self.os_release),
            "PATH": f"{self.fakebin}:{os.environ['PATH']}",
            "FAKE_LOG": str(self.log),
            "CT2_LIB": CT2_LIB,
            "FAKE_REAL_PYTHON": sys.executable,
            "FAKE_REAL_PYTHON3": REAL_PYTHON3,
            # create_venv must use the fake, never the real /usr/bin/python3.
            "VC_SYSTEM_PYTHON3": str(self.fakebin / "python3"),
            "FAKE_VENV_PYTHON": str(self.venv_python),
            "DISPLAY": ":test",
            "XDG_SESSION_TYPE": "x11",
            "WAYLAND_DISPLAY": "",
            **self.extra_env,
        }

    def run(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        self.extra_env.update(env)
        return subprocess.run(
            ["bash", str(self.repo / "update.sh"), *args],
            env=self.env(),
            capture_output=True,
            text=True,
            timeout=60,
        )

    # ── The fake running app ──
    def app_pid(self) -> int | None:
        pid_file = Path(f"{self.log}.app-pid")
        if not pid_file.exists():
            return None
        pid = int(pid_file.read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None
        return pid

    def start_app(self) -> int:
        subprocess.run(["setsid", "-f", str(self.venv / "bin/python"), "-m",
                        "verbal_code"], env=self.env(), check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            if (pid := self.app_pid()) is not None:
                return pid
            time.sleep(0.05)
        raise AssertionError("fake app did not start")

    def kill_apps(self) -> None:
        """Kills every fake app, including one still exec'ing from the launcher."""
        pattern = f"^bash {self.home}/.local/"
        for _ in range(40):
            pkill = ["pkill", "-KILL", "-f", pattern]
            if subprocess.run(pkill, check=False).returncode:
                return  # nothing left to kill
            time.sleep(0.05)

    def wait_for_new_app(self, old_pid: int) -> int | None:
        for _ in range(100):
            pid = self.app_pid()
            if pid not in (None, old_pid):
                return pid
            time.sleep(0.05)
        return None


@pytest.fixture
def sandbox(tmp_path: Path):
    box = Sandbox(tmp_path)
    yield box
    box.kill_apps()


def _output(result: subprocess.CompletedProcess[str]) -> str:
    return result.stdout + result.stderr


def test_no_install_fails_pointing_to_install_script(sandbox):
    result = sandbox.run()
    assert result.returncode != 0
    assert "No Verbal Code installation found" in _output(result)
    assert "./install.sh" in _output(result)
    assert not sandbox.launcher.exists()


def test_update_deploys_and_preserves_user_data(sandbox):
    sandbox.install()
    before = sandbox.user_data()
    commit = _git(sandbox.repo, "rev-parse", "--short", "HEAD")

    result = sandbox.run()

    assert result.returncode == 0, _output(result)
    assert sandbox.user_data() == before
    out = _output(result)
    assert f"0.0.9 (0ldc0de) → 0.1.0 ({commit})" in out
    assert "User data unchanged" in out
    # Build (a wheel, then a dry resolve) strictly before the deploy.
    calls = sandbox.calls()
    wheel = next(i for i, c in enumerate(calls) if c.startswith("pip wheel"))
    install = next(i for i, c in enumerate(calls) if c in sandbox.real_installs())
    assert wheel < install
    assert sandbox.real_installs() == [f"pip install --quiet -e {sandbox.repo}"]
    launcher = sandbox.launcher.read_text()
    assert 'exec "$VENV/bin/python" -m verbal_code "$@"' in launcher
    assert os.access(sandbox.launcher, os.X_OK)
    assert f"commit={commit}" in sandbox.stamp.read_text()
    assert not sandbox.backup.exists()


def test_update_keeps_installed_extras(sandbox):
    sandbox.install()
    result = sandbox.run(FAKE_INSTALLED="vosk")
    assert result.returncode == 0, _output(result)
    assert sandbox.real_installs() == [f"pip install --quiet -e {sandbox.repo}[vosk]"]


def test_extra_without_a_build_for_this_python_is_skipped(sandbox):
    sandbox.install()
    result = sandbox.run(FAKE_INSTALLED="vosk", FAKE_UNRESOLVABLE="vosk")
    assert result.returncode == 0, _output(result)
    assert sandbox.real_installs() == [f"pip install --quiet -e {sandbox.repo}"]
    lines = [line for line in _output(result).splitlines() if "vosk engine" in line]
    assert len(lines) == 1
    assert "Skipping the optional vosk engine" in lines[0]


def test_failed_build_changes_nothing(sandbox):
    sandbox.install()
    before = sandbox.user_data()

    result = sandbox.run(FAKE_FAIL="build")

    assert result.returncode != 0
    assert "Build failed" in _output(result)
    assert "not changed" in _output(result)
    assert sandbox.real_installs() == []
    assert "old launcher" in sandbox.launcher.read_text()
    assert "commit=0ldc0de" in sandbox.stamp.read_text()
    assert sandbox.user_data() == before


def test_unresolvable_dependencies_change_nothing(sandbox):
    sandbox.install()
    result = sandbox.run(FAKE_FAIL="resolve")
    assert result.returncode != 0
    assert "did not resolve" in _output(result)
    assert sandbox.real_installs() == []


@pytest.mark.parametrize("failure", ["deploy", "health"])
def test_failed_deploy_rolls_back(sandbox, failure):
    sandbox.install()
    before = sandbox.user_data()

    result = sandbox.run(FAKE_FAIL=failure)

    assert result.returncode != 0
    out = _output(result)
    assert "rolling back" in out
    assert "0.0.9 (0ldc0de) is installed, unchanged" in out
    # The pip stub marks the venv before failing; the restore undoes it.
    assert not (sandbox.venv / "deployed-marker").exists()
    assert (sandbox.venv / "bin/python").exists()
    assert "old launcher" in sandbox.launcher.read_text()
    assert sandbox.stamp.read_text() == "version=0.0.9\ncommit=0ldc0de\n"
    assert not sandbox.backup.exists()
    assert sandbox.user_data() == before


def test_running_app_is_stopped_then_restarted(sandbox):
    sandbox.install()
    _write_exe(sandbox.launcher, LIVE_LAUNCHER)
    old_pid = sandbox.start_app()

    result = sandbox.run()

    assert result.returncode == 0, _output(result)
    assert "app running during install" not in sandbox.calls()
    assert "Verbal Code restarted" in _output(result)
    assert sandbox.wait_for_new_app(old_pid) is not None


def test_no_restart_leaves_the_app_stopped(sandbox):
    sandbox.install()
    sandbox.start_app()

    result = sandbox.run("--no-restart")

    assert result.returncode == 0, _output(result)
    assert "Start Verbal Code again when ready" in _output(result)
    assert sandbox.app_pid() is None


def test_failed_update_restarts_the_previous_version(sandbox):
    sandbox.install()
    _write_exe(sandbox.launcher, LIVE_LAUNCHER)
    old_pid = sandbox.start_app()

    result = sandbox.run(FAKE_FAIL="deploy")

    assert result.returncode != 0
    assert "Verbal Code restarted" in _output(result)
    new_pid = sandbox.wait_for_new_app(old_pid)
    assert new_pid is not None
    # The rollback ignores Ctrl-C while it restores; the restarted app must
    # not inherit that and still stop on SIGTERM.
    os.kill(new_pid, signal.SIGTERM)
    for _ in range(40):
        if sandbox.app_pid() is None:
            break
        time.sleep(0.05)
    assert sandbox.app_pid() is None


def test_dry_run_changes_nothing(sandbox):
    sandbox.install()
    before = sandbox.user_data()
    old_pid = sandbox.start_app()

    result = sandbox.run("--dry-run")

    assert result.returncode == 0, _output(result)
    out = _output(result)
    assert "Dry run" in out
    assert "Installed:  0.0.9 (0ldc0de)" in out
    assert "verbal-code-0.1.0" in out
    assert "Files to replace: launcher desktop entry icon" in out
    assert "would be stopped, then restarted" in out
    assert sandbox.real_installs() == []
    assert not any(c.startswith("pip wheel") for c in sandbox.calls())
    assert "old launcher" in sandbox.launcher.read_text()
    assert sandbox.app_pid() == old_pid
    assert sandbox.user_data() == before


def test_interrupted_update_is_restored_first(sandbox):
    sandbox.install()
    # What a killed update leaves: a complete backup of the old venv, and a
    # half-updated venv in place.
    shutil.copytree(sandbox.venv, sandbox.backup / "venv", symlinks=True)
    (sandbox.backup / "venv/old-version").touch()
    (sandbox.backup / "files").mkdir()
    (sandbox.venv / "half-updated").touch()

    result = sandbox.run()

    assert result.returncode == 0, _output(result)
    assert "did not finish" in _output(result)
    assert (sandbox.venv / "old-version").exists()
    assert not (sandbox.venv / "half-updated").exists()
    assert not sandbox.backup.exists()


def _with_upstream(sandbox: Sandbox) -> Path:
    """Gives the checkout an upstream with one newer commit; returns it."""
    upstream = sandbox.tmp / "upstream.git"
    _git(sandbox.tmp, "clone", "-q", "--bare", str(sandbox.repo), str(upstream))
    _git(sandbox.repo, "remote", "add", "origin", str(upstream))
    _git(sandbox.repo, "fetch", "-q", "origin")
    _git(sandbox.repo, "branch", "-q", "--set-upstream-to=origin/main")
    other = sandbox.tmp / "other"
    _git(sandbox.tmp, "clone", "-q", str(upstream), str(other))
    (other / "NEWS").write_text("new\n")
    _git(other, "add", "NEWS")
    _git(other, "commit", "-qm", "newer")
    _git(other, "push", "-q", "origin", "main")
    return other


def test_pull_fast_forwards_before_building(sandbox):
    sandbox.install()
    other = _with_upstream(sandbox)
    newest = _git(other, "rev-parse", "--short", "HEAD")

    result = sandbox.run("--pull")

    assert result.returncode == 0, _output(result)
    assert _git(sandbox.repo, "rev-parse", "--short", "HEAD") == newest
    assert f"→ 0.1.0 ({newest})" in _output(result)


def test_failed_update_after_pull_restores_the_checkout(sandbox):
    sandbox.install()
    _with_upstream(sandbox)
    before = _git(sandbox.repo, "rev-parse", "HEAD")

    result = sandbox.run("--pull", FAKE_FAIL="deploy")

    assert result.returncode != 0
    assert _git(sandbox.repo, "rev-parse", "HEAD") == before


def test_pull_refuses_uncommitted_changes(sandbox):
    sandbox.install()
    _with_upstream(sandbox)
    (sandbox.repo / "config.yaml").write_text("edited: true\n")

    result = sandbox.run("--pull")

    assert result.returncode != 0
    assert "uncommitted changes" in _output(result)
    assert sandbox.real_installs() == []


def test_ctrl_c_during_deploy_rolls_back(sandbox):
    sandbox.install()
    # A pip that hangs mid-install, so the update can be interrupted there.
    stub = (sandbox.venv / "bin/python").read_text().replace(
        '[ "${FAKE_FAIL:-}" = deploy ] && exit 1',
        '[ "${FAKE_FAIL:-}" = hang ] && { echo hung >> "$FAKE_LOG"; sleep 30; }',
    )
    _write_exe(sandbox.venv / "bin/python", stub)
    sandbox.extra_env["FAKE_FAIL"] = "hang"
    proc = subprocess.Popen(
        ["bash", str(sandbox.repo / "update.sh")], env=sandbox.env(),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        start_new_session=True,
    )
    for _ in range(200):
        if "hung" in sandbox.calls():
            break
        time.sleep(0.05)
    else:
        proc.kill()
        raise AssertionError("update never reached the deploy")
    os.killpg(proc.pid, signal.SIGINT)  # Ctrl-C reaches the whole group
    out, _ = proc.communicate(timeout=60)

    assert proc.returncode != 0
    assert "rolling back" in out
    assert not (sandbox.venv / "deployed-marker").exists()
    assert "old launcher" in sandbox.launcher.read_text()
    assert not sandbox.backup.exists()


# ── The ROCm path is taken off an install that has it (MCC-257) ──

def test_update_removes_the_rocm_path_once(sandbox):
    sandbox.install_rocm()
    before = sandbox.user_data()

    result = sandbox.run()

    out = _output(result)
    assert result.returncode == 0, out
    assert sandbox.rocm_left() == []
    assert "no longer uses: 4 MB of disk space freed" in out
    # Only once nothing can roll back.
    assert out.index("Deployed") < out.index("disk space freed")
    assert sandbox.user_data() == before and "User data unchanged" in out

    again = sandbox.run()
    assert again.returncode == 0, _output(again)
    assert "ROCm" not in _output(again)
    assert len([c for c in sandbox.calls() if c.startswith("force-reinstall")]) == 1


def test_failed_ct2_replacement_rolls_back_and_deletes_nothing(sandbox):
    sandbox.install_rocm()
    before = (sandbox.user_data(), sandbox.stamp.read_text(), sandbox.rocm_left())
    result = sandbox.run(FAKE_FAIL="ct2")
    out = _output(result)
    assert result.returncode != 0
    assert "Could not replace the ROCm build" in out and "rolling back" in out
    assert (sandbox.user_data(), sandbox.stamp.read_text(),
            sandbox.rocm_left()) == before


def test_dry_run_names_what_it_would_delete(sandbox):
    sandbox.install_rocm()
    left = sandbox.rocm_left()
    out = _output(sandbox.run("--dry-run"))
    assert "ROCm files no longer used, to delete: 4 MB" in out
    assert sandbox.rocm_left() == left


def test_a_rebuilt_venv_needs_no_ct2_replacement(sandbox):
    """MCC-217: the new venv gets PyPI's build; the files go all the same."""
    sandbox.install_rocm()
    sandbox.make_stale(built="3.1.5", dangling=True)
    result = sandbox.run()
    assert result.returncode == 0, _output(result)
    assert not [c for c in sandbox.calls() if c.startswith("force-reinstall")]
    assert not (sandbox.venv.parent / "rocm-sdk").exists()


def test_reinstalling_removes_the_rocm_path_too(sandbox):
    sandbox.install_rocm()
    out = _fresh(sandbox)
    assert sandbox.rocm_left() == []
    assert "4 MB of disk space freed" in out


def test_an_install_without_rocm_hears_nothing_of_it(sandbox):
    sandbox.install()
    out = _output(sandbox.run())
    assert "ROCm" not in out and "freed" not in out


# ── Dependency conflicts (MCC-202) ──

# Linux Mint 27's own conflict, seen through --system-site-packages.
MINT_CONFLICT = ("proto-plus 1.27.1 has requirement protobuf<7.0.0,>=3.19.0, but you "
                 "have protobuf 7.37.1.")
MINT_RESOLVER_LINE = ("proto-plus 1.27.1 requires protobuf<7.0.0,>=3.19.0, but you "
                      "have protobuf 7.37.1 which is incompatible.")
OWN_CONFLICT = ("faster-whisper 1.2.1 has requirement ctranslate2<5,>=4.0, but "
                "you have ctranslate2 5.0.0.")


def test_unrelated_system_conflict_passes_with_one_note(sandbox):
    sandbox.install()
    result = sandbox.run(FAKE_PIP_CHECK=MINT_CONFLICT,
                         FAKE_RESOLVER_NOTE=MINT_RESOLVER_LINE)
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "ERROR:" not in out and "dependency resolver" not in out
    assert out.count("proto-plus wants protobuf<7.0.0,>=3.19.0") == 1
    assert "Verbal Code doesn't use them and isn't affected" in out
    assert not sandbox.backup.exists()


def test_own_dependency_conflict_fails_and_rolls_back(sandbox):
    sandbox.install()
    old_launcher = sandbox.launcher.read_text()
    result = sandbox.run(FAKE_PIP_CHECK=MINT_CONFLICT,
                         FAKE_PIP_CHECK_AFTER_DEPLOY=f"{MINT_CONFLICT}\n{OWN_CONFLICT}")
    out = result.stdout + result.stderr
    assert result.returncode != 0
    assert ("Verbal Code's dependencies conflict: faster-whisper 1.2.1 has "
            "requirement ctranslate2<5,>=4.0") in out
    assert "proto-plus" not in out.split("dependencies conflict:", 1)[1].splitlines()[0]
    assert "Rolled back" in out or "rolled back" in out
    assert sandbox.launcher.read_text() == old_launcher


def test_dry_run_ignores_unrelated_conflicts(sandbox):
    sandbox.install()
    result = sandbox.run("--dry-run", FAKE_PIP_CHECK=MINT_CONFLICT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ERROR:" not in result.stdout + result.stderr


# ── A venv left on an old Python by an OS upgrade (MCC-217) ──

def test_venv_with_a_dangling_interpreter_is_rebuilt(sandbox):
    sandbox.install()
    sandbox.make_stale(built="3.1.5", dangling=True,
                       extras=("vosk",))
    before = sandbox.user_data()
    commit = _git(sandbox.repo, "rev-parse", "--short", "HEAD")

    result = sandbox.run()

    out = _output(result)
    assert result.returncode == 0, out
    assert "No Verbal Code installation found" not in out
    assert "The existing install's Python 3.1 is gone" in out
    assert f"Rebuilding it for Python {SYSTEM_MINOR}." in out
    assert "venv created" in sandbox.calls()
    assert not (sandbox.venv / "old-venv-marker").exists()
    assert f"version = {SYSTEM_MINOR}." in (sandbox.venv / "pyvenv.cfg").read_text()
    # The extras read from the old site-packages are installed again.
    assert f"pip install --quiet -e {sandbox.repo}[vosk]" in sandbox.calls()
    stamp = sandbox.stamp.read_text()
    assert f"commit={commit}" in stamp
    assert sandbox.user_data() == before
    assert not sandbox.backup.exists()


def test_venv_built_for_another_python_is_rebuilt(sandbox):
    sandbox.install()
    sandbox.make_stale(built="3.1.5")
    result = sandbox.run()
    out = _output(result)
    assert result.returncode == 0, out
    assert (
        "The existing install was built for Python 3.1, which this system no "
        f"longer has. Rebuilding it for Python {SYSTEM_MINOR}."
    ) in out
    assert "venv created" in sandbox.calls()
    assert not (sandbox.venv / "old-venv-marker").exists()


def test_failed_rebuild_puts_the_previous_venv_back(sandbox):
    sandbox.install()
    sandbox.make_stale(built="3.1.5", dangling=True)
    before = sandbox.user_data()

    result = sandbox.run(FAKE_FAIL="build")

    out = _output(result)
    assert result.returncode != 0
    assert "Build failed" in out
    assert "rolling back" in out
    assert (sandbox.venv / "old-venv-marker").exists()
    assert "version = 3.1.5" in (sandbox.venv / "pyvenv.cfg").read_text()
    assert (sandbox.venv / "bin/python").is_symlink()
    assert sandbox.stamp.read_text() == "version=0.0.9\ncommit=0ldc0de\n"
    assert sandbox.user_data() == before
    assert not sandbox.backup.exists()


def test_dry_run_on_a_stale_venv_changes_nothing(sandbox):
    sandbox.install()
    sandbox.make_stale(built="3.1.5", dangling=True, extras=("vosk",))
    result = sandbox.run("--dry-run")
    out = _output(result)
    assert result.returncode == 0, out
    assert f"An update rebuilds it for Python {SYSTEM_MINOR}." in out
    assert "Extras to reinstall: [vosk]" in out
    assert "venv created" not in sandbox.calls()
    assert (sandbox.venv / "old-venv-marker").exists()


def test_healthy_venv_is_not_rebuilt(sandbox):
    sandbox.install()
    (sandbox.venv / "pyvenv.cfg").write_text(
        f"home = /usr/bin\nversion = {SYSTEM_MINOR}.0\n")
    result = sandbox.run()
    assert result.returncode == 0, _output(result)
    assert "Rebuilding" not in _output(result)
    assert "venv created" not in sandbox.calls()


# ── install.sh on a stale venv (MCC-217) ──

def _install(sandbox, answers: str, **env: str) -> subprocess.CompletedProcess[str]:
    sandbox.extra_env.update(env)
    return subprocess.run(
        ["bash", str(sandbox.repo / "install.sh")],
        input=answers,
        env=sandbox.env(),
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_install_rebuilds_a_stale_venv_and_keeps_its_extras(sandbox):
    sandbox.install()
    sandbox.make_stale(built="3.1.5", dangling=True, extras=("vosk",))
    before = sandbox.user_data()

    # Enter at both menus: the extras default is what was installed.
    result = _install(sandbox, "\n\n")

    out = _output(result)
    assert result.returncode == 0, out
    assert (
        "The existing install's Python 3.1 is gone"
    ) in out and f"Rebuilding it for Python {SYSTEM_MINOR}." in out
    assert f"pip install --quiet -e {sandbox.repo}[vosk]" in sandbox.calls()
    assert not (sandbox.venv / "old-venv-marker").exists()
    assert not (sandbox.venv.parent / "venv.previous").exists()
    assert sandbox.user_data() == before


def test_failed_install_puts_the_stale_venv_back(sandbox):
    sandbox.install()
    sandbox.make_stale(built="3.1.5", dangling=True)
    result = _install(sandbox, "\n\n", FAKE_FAIL="build")
    out = _output(result)
    assert result.returncode != 0
    assert "the previous venv is back" in out
    assert (sandbox.venv / "old-venv-marker").exists()
    assert not (sandbox.venv.parent / "venv.previous").exists()


def test_working_venv_is_healthy_whatever_python3_is_on_path(tmp_path):
    """A pyenv or conda python3 first on PATH must not make check_venv
    rebuild a venv whose interpreter runs the Python it was built for."""
    home = tmp_path / "home"
    venv = home / ".local/share/verbal-code/venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").symlink_to(REAL_PYTHON3)
    (venv / "pyvenv.cfg").write_text(f"home = /usr/bin\nversion = {SYSTEM_MINOR}.1\n")
    other = tmp_path / "pyenv/bin"
    _write_exe(other / "python3", '#!/usr/bin/env bash\necho 3.99\n')
    script = (f'source "{REPO}/scripts/install-lib.sh"; check_venv; '
              'echo "state=$VENV_STATE"')
    out = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=True,
        env={**os.environ, "HOME": str(home),
             "PATH": f"{other}:{os.environ['PATH']}",
             "VC_SYSTEM_PYTHON3": str(other / "python3")},
    ).stdout
    assert "state=healthy" in out


# ── The one supported release (MCC-259) ──

def _check_release(tmp_path, os_release: str, answer: str = "", **env):
    path = tmp_path / "os-release"
    path.write_text(os_release)
    script = f'source "{REPO}/scripts/install-lib.sh"; check_release; echo went-on'
    return subprocess.run(["bash", "-c", script], input=answer, text=True,
                          capture_output=True,
                          env={**os.environ, "OS_RELEASE": str(path), **env})


@pytest.mark.parametrize("version", ["27", "27.1"])
def test_mint_27_is_not_asked_about(tmp_path, version):
    result = _check_release(tmp_path, f'NAME="Linux Mint"\nVERSION_ID="{version}"\n')
    assert result.returncode == 0 and _output(result).strip() == "went-on"


@pytest.mark.parametrize("answer,goes_on", [("y\n", True), ("n\n", False),
                                            ("\n", False), ("", False)])
def test_another_release_asks_before_continuing(tmp_path, answer, goes_on):
    result = _check_release(tmp_path, 'NAME="Ubuntu"\nVERSION_ID="26.04"\n', answer)
    out = _output(result)
    assert "Ubuntu 26.04 is not supported" in out and "Linux Mint 27 only" in out
    assert (result.returncode == 0) is goes_on
    assert ("went-on" in out) is goes_on


def test_another_release_can_be_allowed_without_a_question(tmp_path):
    result = _check_release(tmp_path, 'NAME="Linux Mint"\nVERSION_ID="270"\n',
                            VERBAL_CODE_ANY_RELEASE="1")
    assert result.returncode == 0
    assert "Linux Mint 270 is not supported" in _output(result)


def test_update_on_an_older_python_stops_and_changes_nothing(sandbox):
    sandbox.install()
    old = sandbox.stamp.read_text()
    _write_exe(sandbox.fakebin / "python3.13", "#!/usr/bin/env bash\necho 3.13\n")
    result = sandbox.run(VC_SYSTEM_PYTHON3=str(sandbox.fakebin / "python3.13"))
    assert result.returncode != 0
    assert "needs Python 3.14" in _output(result)
    assert sandbox.stamp.read_text() == old


# ── System packages (MCC-258) ──

def _sudo_calls(log: Path) -> list[str]:
    return log.read_text().splitlines() if log.exists() else []


def test_update_asks_for_sudo_once_and_only_for_what_is_missing(sandbox, tmp_path):
    sandbox.install()
    log = tmp_path / "sudo.log"
    result = sandbox.run(FAKE_MISSING_APT="xclip python3-venv", FAKE_SUDO_LOG=log)
    assert result.returncode == 0, _output(result)
    calls = _sudo_calls(log)
    assert len(calls) == 1
    assert calls[0].endswith('exec apt-get install -y "$@" sh xclip python3-venv')
    out = _output(result)
    assert "pastes long dictations through the clipboard" in out
    assert "creates the app's own Python environment" in out
    assert "xdotool" not in out


def test_nothing_missing_never_runs_sudo(sandbox, tmp_path):
    sandbox.install()
    log = tmp_path / "sudo.log"
    result = sandbox.run(FAKE_SUDO_LOG=log)
    assert result.returncode == 0, _output(result)
    assert _sudo_calls(log) == []


def test_a_removed_package_counts_as_missing(sandbox):
    sandbox.install()
    out = _output(sandbox.run("--dry-run", FAKE_REMOVED_APT="xclip"))
    assert "System packages to install: xclip" in out


def test_a_refused_sudo_stops_with_the_command(sandbox, tmp_path):
    sandbox.install()
    before = sandbox.user_data()
    result = sandbox.run(FAKE_MISSING_APT="xclip", FAKE_SUDO_RC="1",
                         FAKE_SUDO_LOG=tmp_path / "sudo.log")
    assert result.returncode != 0
    assert "sudo apt install xclip" in _output(result)
    assert sandbox.user_data() == before


def test_every_system_package_has_a_reason_and_none_is_for_the_gpu():
    script = (f'source "{REPO}/scripts/install-lib.sh"; '
              'for p in "${APT_PACKAGES[@]}" ydotool; do '
              'echo "$p=${PACKAGE_REASONS[$p]:-}"; done')
    lines = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                           check=True).stdout.splitlines()
    assert all(line.partition("=")[2] for line in lines)
    readme = (REPO / "README.md").read_text()
    assert all(f"`{line.partition('=')[0]}`" in readme for line in lines)
    gpu = ("vulkan", "mesa", "rocm", "nvidia", "amdgpu", "cuda", "hip")
    assert not [line for line in lines
                if any(word in line.partition("=")[0] for word in gpu)]


# ── Wayland (MCC-219) ──

def test_wayland_session_adds_ydotool(sandbox):
    sandbox.install()
    out = _output(sandbox.run("--dry-run", XDG_SESSION_TYPE="wayland",
                              FAKE_MISSING_APT="ydotool"))
    assert "System packages to install: ydotool" in out


def test_x11_session_does_not_add_ydotool(sandbox):
    sandbox.install()
    out = _output(sandbox.run("--dry-run", FAKE_MISSING_APT="ydotool"))
    assert "System packages to install: none" in out


def test_wayland_hints_name_the_group_and_the_daemon(sandbox):
    sandbox.install()
    result = sandbox.run(XDG_SESSION_TYPE="wayland", FAKE_GROUPS="users render",
                         FAKE_SYSTEMCTL_RC="3")
    assert result.returncode == 0, _output(result)
    out = _output(result)
    assert "sudo usermod -aG input $USER" in out
    assert "systemctl --user enable --now ydotool" in out


def test_wayland_ready_prints_no_hints(sandbox):
    sandbox.install()
    result = sandbox.run(XDG_SESSION_TYPE="wayland")
    assert result.returncode == 0, _output(result)
    out = _output(result)
    assert "usermod" not in out and "enable --now ydotool" not in out


# ── transcribe.cpp wheels (MCC-231) ──

def _tcpp_calls(sandbox) -> list[str]:
    return [c for c in sandbox.calls() if c.startswith("tcpp ")]


def test_update_installs_the_transcribe_cpp_wheels_after_deploying(sandbox):
    sandbox.install()
    result = sandbox.run(FAKE_TCPP="install")
    out = _output(result)
    assert result.returncode == 0, out
    assert "transcribe.cpp 0.6.0 installed (SHA-256 verified)" in out
    assert _tcpp_calls(sandbox) == ["tcpp ensure"]
    assert out.index("Deployed") < out.index("transcribe.cpp 0.6.0 installed")


def test_a_refused_transcribe_cpp_wheel_never_rolls_the_update_back(sandbox):
    sandbox.install()
    result = sandbox.run(FAKE_TCPP="fail")
    out = _output(result)
    assert result.returncode == 0, out
    assert "did not match its pinned SHA-256" in out.replace("\n", " ")
    assert "rolling back" not in out
    assert (sandbox.venv / "deployed-marker").exists()


def test_dry_run_reports_the_transcribe_cpp_plan(sandbox):
    sandbox.install()
    result = sandbox.run("--dry-run", FAKE_TCPP="install")
    assert result.returncode == 0, _output(result)
    assert "transcribe.cpp: install the pinned wheels" in _output(result)
    assert _tcpp_calls(sandbox) == ["tcpp status"]


def test_install_sets_up_the_transcribe_cpp_wheels(sandbox):
    sandbox.install()
    result = _install(sandbox, "\n\n", FAKE_TCPP="install")
    out = _output(result)
    assert result.returncode == 0, out
    assert "transcribe.cpp 0.6.0 installed (SHA-256 verified)" in out


def test_install_keeps_going_when_a_transcribe_cpp_wheel_is_refused(sandbox):
    sandbox.install()
    result = _install(sandbox, "\n\n", FAKE_TCPP="fail")
    out = _output(result)
    assert result.returncode == 0, out
    assert "did not match its pinned SHA-256" in out
    assert "installed successfully" in out


# ── The Vulkan device (MCC-232) ──

RX_UUID = "00000000-1200-0000-0000-000000000000"


def _stamp(sandbox) -> str:
    return (sandbox.home / ".local/share/verbal-code/installed-version").read_text()


def test_install_records_the_vulkan_device_and_offers_parakeet_on_it(sandbox):
    sandbox.install()
    result = _install(sandbox, "\n\n", FAKE_TCPP="install",
                      FAKE_VULKAN_LINE=f"vulkan_device={RX_UUID} missing=none")
    out = _output(result)
    assert result.returncode == 0, out
    assert f"vulkan_device={RX_UUID}" in _stamp(sandbox)
    assert "7) Parakeet TDT 0.6B v2 on your GPU (Vulkan)" in out


def test_install_without_vulkan_packages_offers_the_cpu_fallback_only(sandbox):
    sandbox.install()
    result = _install(sandbox, "\n\n", FAKE_TCPP="install",
                      FAKE_VULKAN_LINE="vulkan_device=none "
                                       "missing=mesa-vulkan-drivers")
    out = _output(result)
    assert result.returncode == 0, out
    assert "sudo apt install mesa-vulkan-drivers" in out
    assert ("7) Parakeet TDT 0.6B v2 on the GPU (Vulkan) - runs on the CPU "
            "until you install mesa-vulkan-drivers") in out
    assert "on your GPU (Vulkan)" not in out


def test_install_without_a_vulkan_gpu_records_none(sandbox):
    sandbox.install()
    result = _install(sandbox, "\n\n", FAKE_TCPP="install")
    assert result.returncode == 0, _output(result)
    assert "vulkan_device=" not in _stamp(sandbox)
    assert "7) Parakeet" not in _output(result)


# ── The model menu's default (MCC-252) ──

VULKAN_OK = f"vulkan_device={RX_UUID} missing=none"
SET_VULKAN = "app --set-model transcribe_cpp parakeet-tdt-0.6b-v2"


def _app_calls(sandbox) -> list[str]:
    return [c for c in sandbox.calls() if c.startswith("app ")]


def _fresh(sandbox, answers: str = "\n\n", **env: str) -> str:
    result = _install(sandbox, answers, FAKE_TCPP="install", **env)
    assert result.returncode == 0, _output(result)
    return _output(result)


def _recommended(out: str) -> list[str]:
    return [ln.strip()[:2] for ln in out.splitlines()
            if "recommended" in ln and "~" in ln]


@pytest.mark.parametrize("answers", ["\n\n", ""], ids=["enter", "no terminal"])
def test_fresh_install_with_a_vulkan_gpu_defaults_to_parakeet_on_it(sandbox, answers):
    out = _fresh(sandbox, answers, FAKE_VULKAN_LINE=VULKAN_OK)
    assert _app_calls(sandbox) == [f"{SET_VULKAN} --download-model"]
    assert _recommended(out) == ["7)"]
    assert "~730 MB" in out and "~180 MB RAM, ~0.7 GB VRAM" in out
    assert "ROCm" not in out and "Whisper" not in out
    assert "[WARN]" not in out.replace("is not in your PATH", "").split("Choose the")[0]


def test_fresh_install_without_a_vulkan_gpu_defaults_to_the_cpu(sandbox):
    out = _fresh(sandbox)
    assert _app_calls(sandbox) == [
        "app --set-model parakeet nemo-parakeet-tdt-0.6b-v2 --download-model"]
    assert _recommended(out) == ["1)"]


def test_fresh_install_missing_vulkan_packages_defaults_to_the_cpu(sandbox):
    out = _fresh(sandbox, FAKE_VULKAN_LINE="vulkan_device=none "
                                           "missing=mesa-vulkan-drivers")
    assert "--set-model parakeet " in _app_calls(sandbox)[0]
    assert _recommended(out) == ["1)"]


def test_existing_install_keeps_its_selection(sandbox):
    sandbox.install()
    _fresh(sandbox, FAKE_VULKAN_LINE=VULKAN_OK)
    assert _app_calls(sandbox) == ["app --download-model"]


def test_skipping_the_download_still_selects_the_default(sandbox):
    _fresh(sandbox, "\n6\n", FAKE_VULKAN_LINE=VULKAN_OK)
    assert _app_calls(sandbox) == [SET_VULKAN]


def test_update_keeps_the_recorded_device_when_none_is_found(sandbox):
    sandbox.install()
    stamp = sandbox.home / ".local/share/verbal-code/installed-version"
    stamp.write_text(stamp.read_text() + f"vulkan_device={RX_UUID}\n")
    result = sandbox.run()
    assert result.returncode == 0, _output(result)
    assert f"vulkan_device={RX_UUID}" in _stamp(sandbox)


def test_update_records_a_newly_found_device(sandbox):
    sandbox.install()
    result = sandbox.run(FAKE_VULKAN_LINE=f"vulkan_device={RX_UUID} missing=none")
    assert result.returncode == 0, _output(result)
    assert _stamp(sandbox).count(f"vulkan_device={RX_UUID}") == 1
    assert "Vulkan device recorded" in _output(result)


# ── Shader warm-up (MCC-238) ──


def test_install_warms_the_shaders_and_records_mesa(sandbox):
    sandbox.install()
    result = _install(sandbox, "\n\n", FAKE_TCPP="install", FAKE_WARMUP="warm",
                      FAKE_VULKAN_LINE=f"vulkan_device={RX_UUID} missing=none")
    out = _output(result)
    assert result.returncode == 0, out
    assert "Shaders warmed in 0.5 s (Mesa 26.2.4-1ubuntu1)" in out
    assert "mesa_version=26.2.4-1ubuntu1" in _stamp(sandbox)


def test_install_without_a_gpu_skips_the_warm_up_with_a_note(sandbox):
    sandbox.install()
    result = _install(sandbox, "\n\n", FAKE_TCPP="install")
    out = _output(result)
    assert result.returncode == 0, out
    assert "Shader warm-up skipped: no Vulkan GPU found" in out


def test_a_failed_warm_up_never_fails_the_update(sandbox):
    sandbox.install()
    result = sandbox.run(FAKE_WARMUP="fail")
    out = _output(result)
    assert result.returncode == 0, out
    assert "Shader warm-up failed" in out


def test_update_warms_after_the_deploy_and_keeps_the_recorded_mesa(sandbox):
    sandbox.install()
    stamp = sandbox.home / ".local/share/verbal-code/installed-version"
    stamp.write_text(stamp.read_text() + "mesa_version=26.1.0\n")
    result = sandbox.run()  # warm-up skipped: the old record stays
    assert result.returncode == 0, _output(result)
    assert "mesa_version=26.1.0" in _stamp(sandbox)
    calls = sandbox.log.read_text()
    assert calls.rindex("vulkan") < calls.rindex("warmup --record")
    result = sandbox.run(FAKE_WARMUP="warm")
    assert "mesa_version=26.2.4-1ubuntu1" in _stamp(sandbox)
    assert "mesa_version=26.1.0" not in _stamp(sandbox)


def test_update_removes_the_packages_of_retired_engines(sandbox):
    """MCC-260: inside the transaction, so a failure rolls back."""
    sandbox.install()
    result = sandbox.run(FAKE_RETIRED="useful-moonshine-onnx numba")
    out = _output(result)
    assert result.returncode == 0, out
    assert "pip uninstall --quiet -y useful-moonshine-onnx numba" in sandbox.calls()
    assert "no longer used, removed: useful-moonshine-onnx numba" in out
    # Its models are offered for deletion once the update is complete.
    calls = [c.split(" --")[0] for c in sandbox.calls()]
    assert calls.index("retired caches") > calls.index("warmup")


def test_failing_to_check_for_retired_engines_rolls_back(sandbox):
    sandbox.install()
    before = sandbox.user_data()
    result = sandbox.run(FAKE_FAIL="retired")
    assert result.returncode != 0 and "Rolled back" in _output(result)
    assert sandbox.user_data() == before


def test_the_replacement_of_a_retired_engine_is_downloaded(sandbox):
    sandbox.install()
    sandbox.run()
    assert not [c for c in sandbox.calls() if "--download-model" in c]
    result = sandbox.run(FAKE_RETIRED_NOTE="Verbal Code no longer has X")
    assert "Verbal Code no longer has X" in _output(result)
    assert [c for c in sandbox.calls() if "--download-model" in c]


class TestEngineMove:
    """The offer to move to Parakeet on the GPU (MCC-255); the offer itself
    is tested in tests/test_engine_move.py."""

    def test_runs_after_the_deploy_and_before_the_restart(self, sandbox):
        sandbox.install()
        _write_exe(sandbox.launcher, LIVE_LAUNCHER)
        old = sandbox.start_app()
        result = sandbox.run(FAKE_MOVE="yes")
        assert result.returncode == 0, _output(result)
        assert sandbox.wait_for_new_app(old) is not None
        assert "User data unchanged" in _output(result)
        assert "engine: transcribe_cpp" in (
            sandbox.config_dir / "config.yaml").read_text()
        calls = sandbox.calls()
        move = calls.index(
            f"move --update --config {sandbox.config_dir}/config.yaml")
        assert move > calls.index(sandbox.real_installs()[0])

    def test_a_failed_move_does_not_fail_the_update(self, sandbox):
        sandbox.install()
        result = sandbox.run(FAKE_MOVE="fail")
        assert result.returncode == 0, _output(result)
        assert "The move failed" in _output(result)
        assert "version=0.1.0" in sandbox.stamp.read_text()

    def test_ctrl_c_at_the_offer_still_restarts_the_app(self, sandbox):
        sandbox.install()
        _write_exe(sandbox.launcher, LIVE_LAUNCHER)
        old = sandbox.start_app()
        sandbox.extra_env["FAKE_MOVE"] = "wait"
        proc = subprocess.Popen(
            ["bash", str(sandbox.repo / "update.sh")], env=sandbox.env(),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            start_new_session=True)
        waiting = Path(f"{sandbox.log}.move-pid")
        for _ in range(400):
            if waiting.exists():
                break
            time.sleep(0.05)
        os.killpg(proc.pid, signal.SIGINT)
        out, _ = proc.communicate(timeout=30)
        assert proc.returncode == 0, out
        assert "version=0.1.0" in sandbox.stamp.read_text()
        assert sandbox.wait_for_new_app(old) is not None

    def test_the_answer_survives_later_updates(self, sandbox):
        sandbox.install()
        with sandbox.stamp.open("a") as f:
            f.write("engine_move=declined\n")
        assert sandbox.run().returncode == 0
        assert sandbox.stamp.read_text().count("engine_move=declined") == 1

    def test_a_dry_run_does_not_ask(self, sandbox):
        sandbox.install()
        assert sandbox.run("--dry-run").returncode == 0
        assert not [c for c in sandbox.calls() if c.startswith("move")]
