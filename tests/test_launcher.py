"""The launcher install-lib.sh renders (MCC-220), run against a scratch HOME.

A venv an OS upgrade left on a removed Python must produce one message
naming the problem and the repair command, on stderr and, without a
terminal, as a desktop notification. A healthy venv starts exactly as
before.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _write_exe(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


class Launcher:
    def __init__(self, tmp: Path, repo: Path | None = None) -> None:
        self.tmp = tmp
        self.home = tmp / "home"
        self.venv = self.home / ".local/share/verbal-code/venv"
        self.repo = repo or (tmp / "checkout")
        self.repo.mkdir(parents=True, exist_ok=True)
        self.path = tmp / "verbal-code"
        self.fakebin = tmp / "fakebin"
        self.notify_log = tmp / "notify.log"
        _write_exe(self.fakebin / "notify-send",
                   f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> {self.notify_log}\n')
        self.render()

    def render(self, **env: str) -> None:
        result = subprocess.run(
            ["bash", "-c", 'source scripts/install-lib.sh && render_launcher "$1"',
             "render", str(self.repo)],
            cwd=REPO, env={**os.environ, "HOME": str(self.home), **env},
            capture_output=True, text=True, check=True,
        )
        _write_exe(self.path, result.stdout)

    def python(self, version: str, *, venv_lib: str | None = None) -> None:
        """A venv whose python resolves to a fake system python<version>
        that reports how it was started; ``venv_lib`` is the version its
        lib/pythonX.Y directory is for (default: the same)."""
        system = self.tmp / "usr/bin" / f"python{version}"
        _write_exe(system, '#!/usr/bin/env bash\necho "started $*"\n')
        (self.venv / "bin").mkdir(parents=True, exist_ok=True)
        (self.venv / "bin/python").symlink_to(system)
        built = venv_lib or version
        (self.venv / f"lib/python{built}/site-packages").mkdir(parents=True)
        (self.venv / "pyvenv.cfg").write_text(f"home = /usr/bin\nversion = {built}.3\n")

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(self.path), *args],
            env={**os.environ, "HOME": str(self.home),
                 "PATH": f"{self.fakebin}:{os.environ['PATH']}"},
            capture_output=True, text=True, timeout=10,
        )

    def notifications(self) -> list[str]:
        if not self.notify_log.exists():
            return []
        return self.notify_log.read_text().splitlines()


@pytest.fixture
def launcher(tmp_path):
    return Launcher(tmp_path)


def test_healthy_venv_starts_the_app_with_the_arguments(launcher):
    launcher.python("3.14")
    result = launcher.run("--doctor", "--fix")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "started -m verbal_code --doctor --fix\n"
    assert result.stderr == ""
    assert launcher.notifications() == []


def test_dangling_interpreter_names_the_repair(launcher):
    launcher.python("3.12")
    (launcher.tmp / "usr/bin/python3.12").unlink()  # the OS upgrade removed it

    result = launcher.run()

    assert result.returncode == 1
    assert result.stdout == ""
    assert "the Python 3.12 it was installed with is gone" in result.stderr
    assert f"cd {launcher.repo} && ./update.sh" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1


def test_interpreter_now_a_newer_python_names_both_versions(launcher):
    # Mint 22 -> 27: venv/bin/python -> /usr/bin/python3 now starts 3.14,
    # but the venv's packages are under lib/python3.12.
    launcher.python("3.14", venv_lib="3.12")
    result = launcher.run()
    assert result.returncode == 1
    assert "installed for Python 3.12" in result.stderr
    assert "now runs Python 3.14" in result.stderr
    assert "./update.sh" in result.stderr


def test_missing_venv_points_to_the_installer(launcher):
    result = launcher.run()
    assert result.returncode == 1
    assert "Verbal Code is not installed" in result.stderr
    assert f"cd {launcher.repo} && ./install.sh" in result.stderr


def test_without_a_terminal_the_message_is_also_a_notification(launcher):
    result = launcher.run()  # stderr is a pipe here, as from the menu
    assert result.returncode == 1
    lines = launcher.notifications()
    assert "Verbal Code can't start" in lines
    assert any("./install.sh" in line for line in lines)


def test_moved_checkout_says_how_to_find_it(tmp_path):
    launcher = Launcher(tmp_path, repo=tmp_path / "gone")
    (tmp_path / "gone").rmdir()
    result = launcher.run()
    assert result.returncode == 1
    assert f"checkout it was installed from ({tmp_path / 'gone'}) is gone" \
        in result.stderr
    assert "clone the repository again" in result.stderr


def test_repo_path_with_spaces_is_quoted(tmp_path):
    launcher = Launcher(tmp_path, repo=tmp_path / "my code")
    result = launcher.run()
    assert "cd " + str(tmp_path / "my code").replace(" ", "\\ ") in result.stderr


def test_rocm_lib_path_line_comes_before_the_exec(launcher):
    launcher.render(ROCM_LD_PATH="1")
    text = launcher.path.read_text()
    assert text.index("LD_LIBRARY_PATH") < text.index('exec "$VENV/bin/python"')
