"""The offer to move an existing install to Parakeet on the GPU (MCC-255)."""

from __future__ import annotations

import datetime

import pytest
import yaml

from verbal_code import engine_move, gguf_models, transcriber, vulkan
from verbal_code.config_store import update_config
from verbal_code.vulkan import VulkanDevice, VulkanReport

GPU = VulkanDevice(kind="vulkan", device_type="gpu", description="Fake GPU",
                   device_uuid="u-1", memory_total=8 << 30)

CONFIG = """\
# My config
hotkey:
  combo: ["ctrl", "alt"]  # both hands

stt:
  # Which engine to use
  engine: "whisper"  # my favourite
  release_after_idle_seconds: 600  # mine
  parakeet:
    model: nemo-parakeet-tdt-0.6b-v3
  whisper:
    model: large-v3-turbo  # big
    beam_size: 5
    # language: de

# ── Audio ──
audio:
  sample_rate: 16000  # do not change
"""


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A machine that can run the engine, and an install stamp."""
    stamp = tmp_path / "installed-version"
    stamp.write_text("version=0.1.0\n")
    monkeypatch.setattr(vulkan, "STAMP_FILE", str(stamp))
    monkeypatch.setattr(vulkan, "detect", lambda: VulkanReport(devices=[GPU]))
    monkeypatch.setattr(transcriber, "installed_engines",
                        lambda: ["parakeet", "transcribe_cpp"])
    monkeypatch.setattr(gguf_models, "is_downloaded", lambda model: False)
    downloads: list[str] = []
    monkeypatch.setattr(gguf_models, "ensure_downloaded", downloads.append)
    return downloads


class Move:
    def __init__(self, tmp_path, text=CONFIG):
        self.path = tmp_path / "config.yaml"
        self.path.write_text(text)
        self.prompts: list[str] = []

    def run(self, answer="", update=True, interactive=True):
        def ask(prompt):
            self.prompts.append(prompt)
            if isinstance(answer, BaseException):
                raise answer
            return answer

        return engine_move.offer(
            yaml.safe_load(self.path.read_text()), str(self.path),
            update=update, interactive=interactive, ask=ask)


@pytest.fixture
def move(tmp_path, machine):
    return Move(tmp_path)


def test_yes_changes_only_the_engine_and_keeps_every_comment(
        move, machine, capsys):
    assert move.run("") == 0  # Enter is yes
    today = datetime.date.today().isoformat()
    expected = CONFIG.replace(
        '  engine: "whisper"  # my favourite\n',
        f"  # was: whisper, model large-v3-turbo (moved to Parakeet on the GPU "
        f'on {today})\n  engine: "transcribe_cpp" # my favourite\n'
    ).replace(
        "    # language: de\n",
        "    # language: de\n  transcribe_cpp:\n    model: parakeet-tdt-0.6b-v2\n")
    # ruamel may move an end-of-line comment by a space or two.
    assert ([" ".join(line.split()) for line in move.path.read_text().splitlines()]
            == [" ".join(line.split()) for line in expected.splitlines()])
    before, after = yaml.safe_load(CONFIG), yaml.safe_load(move.path.read_text())
    assert after["stt"].pop("transcribe_cpp") == {"model": "parakeet-tdt-0.6b-v2"}
    assert after["stt"].pop("engine") == "transcribe_cpp"
    del before["stt"]["engine"]
    assert after == before
    assert machine == ["parakeet-tdt-0.6b-v2"]
    out = capsys.readouterr().out
    assert "54 / 113 ms" in out and "more accurately" in out
    # Asked once, also after a switch back in the tray.
    move.path.write_text(CONFIG)
    move.run()
    assert len(move.prompts) == 1


@pytest.mark.parametrize("engine", ["whisper", "parakeet", "sherpa"])
def test_offered_for_the_old_engines(move, engine):
    move.path.write_text(f"stt:\n  engine: {engine}\n")
    move.run("y")
    assert yaml.safe_load(move.path.read_text())["stt"]["engine"] == "transcribe_cpp"


@pytest.mark.parametrize("engine", ["transcribe_cpp", "moonshine", "vosk"])
def test_other_engines_are_left_alone(move, engine, capsys):
    text = f"stt:\n  engine: {engine}\n"
    move.path.write_text(text)
    move.run()
    assert (move.path.read_text(), move.prompts) == (text, [])
    assert capsys.readouterr().out == ""


def test_no_is_remembered_until_asked_on_demand(move, capsys):
    move.run("n")
    move.run("y")
    assert len(move.prompts) == 1 and move.path.read_text() == CONFIG
    assert vulkan.stamp_field("engine_move") == "declined"
    move.run("y", update=False)
    assert len(move.prompts) == 2
    assert 'engine: "transcribe_cpp"' in move.path.read_text()
    assert "restart it" in capsys.readouterr().out


def test_no_terminal_changes_nothing_and_prints_one_line(move, machine, capsys):
    move.run(interactive=False)
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "--migrate-engine" in out
    assert (move.path.read_text(), move.prompts, machine) == (CONFIG, [], [])
    assert vulkan.stamp_field("engine_move") is None  # still asked later


def test_live_typing_moves_to_the_model_that_streams(move, capsys):
    """MCC-256: only the engine changes; live typing picks its own model."""
    text = CONFIG.replace("  whisper:\n", "  streaming_enabled: true\n  whisper:\n")
    move.path.write_text(text)
    move.run("y")
    out = capsys.readouterr().out
    assert "live typing" in out and "NVIDIA Open Model License" in out
    config = yaml.safe_load(move.path.read_text())
    assert config["stt"]["engine"] == "transcribe_cpp"
    assert config["stt"]["streaming_enabled"] is True
    assert transcriber.current_selection(config) == (
        "transcribe_cpp", "parakeet-unified-en-0.6b")


@pytest.mark.parametrize("problem", ["no gpu", "no package", "cpu", "rate"])
def test_not_offered_where_it_cannot_run(move, monkeypatch, capsys, problem):
    text = "stt:\n  engine: whisper\n"
    if problem == "no gpu":
        monkeypatch.setattr(vulkan, "detect", VulkanReport)
    elif problem == "no package":
        monkeypatch.setattr(transcriber, "installed_engines", lambda: ["parakeet"])
    elif problem == "cpu":
        text += "  transcribe_cpp:\n    device: cpu\n"
    else:
        text += "audio:\n  sample_rate: 44100\n"
    move.path.write_text(text)
    move.run("y")
    assert capsys.readouterr().out == ""  # an update doesn't mention it
    move.run("y", update=False)
    assert "can't be used here" in capsys.readouterr().out
    assert (move.path.read_text(), move.prompts) == (text, [])


def test_a_failed_download_changes_nothing_and_is_offered_again(
        move, monkeypatch, capsys):
    def fail(model):
        raise gguf_models.GgufVerificationError("SHA-256 mismatch")

    monkeypatch.setattr(gguf_models, "ensure_downloaded", fail)
    assert move.run("y") == 1
    assert move.path.read_text() == CONFIG
    err = capsys.readouterr().err
    assert "SHA-256 mismatch" in err and "still selects whisper" in err
    move.run("n")
    assert len(move.prompts) == 2


@pytest.mark.parametrize("gone", [EOFError(), KeyboardInterrupt()])
def test_no_answer_changes_nothing_and_is_asked_again(move, gone):
    assert move.run(gone) == 0
    assert move.path.read_text() == CONFIG
    assert vulkan.stamp_field("engine_move") is None


@pytest.mark.parametrize("tail, moved", [
    ("  b: 1\n\n# next\nz: 1\n", "\n# next\nz: 1\n"),
    ("  b: 1  # own\n# next\nz: 1\n", "# next\nz: 1\n"),
    ("  b:\n  - x  # own\n\n# next\nz: 1\n", "\n# next\nz: 1\n"),
    ("  b: 1\n  # c: 2\n\nz: 1\n", "\nz: 1\n"),
    ("  b: 1\n", ""),
])
def test_a_new_section_leaves_the_next_ones_comments_in_place(
        tmp_path, tail, moved):
    # The tray's model switch adds sections through the same code.
    path = tmp_path / "c.yaml"
    path.write_text("stt:\n" + tail)
    update_config(str(path), lambda cfg: transcriber.apply_selection(
        cfg, "transcribe_cpp", "m"))
    kept = tail[:len(tail) - len(moved)]
    assert path.read_text() == (
        f"stt:\n{kept}  engine: transcribe_cpp\n"
        f"  transcribe_cpp:\n    model: m\n{moved}")
