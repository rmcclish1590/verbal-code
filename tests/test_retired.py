"""Engines Verbal Code no longer has (MCC-260): configs that select one, their
packages in the venv, and their models on disk."""

import copy
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from verbal_code import app as app_module
from verbal_code import hf_cache, retired, transcriber

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG = """\
stt:
  # Pick an engine
  engine: "{engine}"  # mine
  {engine}:
    model: x
audio:
  sample_rate: 44100
"""


@pytest.mark.parametrize("engine", sorted(retired.RETIRED))
class TestConfig:
    def test_moves_to_the_default_once_and_says_so(
            self, engine, tmp_path, monkeypatch):
        monkeypatch.setattr(transcriber, "default_engine", lambda: "transcribe_cpp")
        path = tmp_path / "config.yaml"
        path.write_text(CONFIG.format(engine=engine))
        config = yaml.safe_load(path.read_text())
        notice = retired.replace_engine(config, str(path))
        assert retired.RETIRED[engine].name in notice and "Parakeet" in notice
        saved = path.read_text()
        assert yaml.safe_load(saved) == config
        assert transcriber.selected_engine(config) == "transcribe_cpp"
        assert config["audio"]["sample_rate"] == 16000
        assert f"# was: {engine}, which" in saved and "# Pick an engine" in saved
        assert "# mine" in saved
        assert retired.replace_engine(config, str(path)) is None

    def test_an_unwritable_config_still_starts(self, engine):
        config = {"stt": {"engine": engine}}
        assert retired.replace_engine(config, "/proc/nope/config.yaml")
        assert config["stt"]["engine"] not in retired.RETIRED

    def test_nothing_is_left_of_it(self, engine):
        assert engine not in app_module._KNOWN_STT_ENGINES
        assert engine not in transcriber.AVAILABLE_MODELS
        with open(os.path.join(REPO, "config.yaml")) as f:
            assert engine not in yaml.safe_load(f)["stt"]
        with open(os.path.join(REPO, "pyproject.toml")) as f:
            assert retired.RETIRED[engine].package not in f.read()


@pytest.mark.parametrize("config", [
    {}, {"stt": None}, {"stt": {}}, {"stt": {"engine": "transcribe_cpp"}},
    {"stt": {"engine": "nonsense"}},
])
def test_other_configs_are_left_alone(config):
    before = copy.deepcopy(config)
    assert retired.replace_engine(config) is None
    assert config == before


class TestPackages:
    """Only what the retired engines alone needed goes."""

    def _venv(self, monkeypatch, requires):
        from importlib import metadata

        def requirements(name):
            if name not in requires:
                raise metadata.PackageNotFoundError(name)
            return requires[name]

        from verbal_code import depcheck

        real = depcheck.dependency_tree
        monkeypatch.setattr(depcheck, "dependency_tree",
                            lambda root: real(root, requirements))
        monkeypatch.setattr(retired, "_installed",
                            lambda: dict.fromkeys(requires, SimpleNamespace()))

    def test_the_engine_and_its_orphans(self, monkeypatch):
        self._venv(monkeypatch, {
            "verbal-code": ["numpy", "transcribe-cpp"],
            "transcribe-cpp": ["numpy"],
            "numpy": [],
            "useful-moonshine-onnx": ["numpy", "librosa", "shared"],
            "librosa": ["numba"],
            "numba": [],
            "shared": [],
            "mytool": ["shared"],  # the user's own
        })
        assert retired.unused_packages() == [
            "librosa", "numba", "useful-moonshine-onnx"]

    def test_nothing_without_a_retired_engine(self, monkeypatch):
        self._venv(monkeypatch, {"verbal-code": ["numpy"], "numpy": [],
                                 "stray": []})
        assert retired.unused_packages() == []

    def test_the_systems_packages_are_not_ours(self):
        """The venv sees them too; pip must not be told to remove them."""
        assert "python-debian" not in retired._installed()
        assert "pytest" in retired._installed()


def _hf_model(hub, name, shared, own=100):
    """A model as huggingface_hub 2 stores it: links into hub/blobs."""
    model = hub / name
    (model / "blobs").mkdir(parents=True)
    (model / "snapshots" / "rev").mkdir(parents=True)
    (model / "blobs" / "small").write_bytes(b"s" * own)
    for i, blob in enumerate(shared):
        store = hub / "blobs" / blob[:2]
        store.mkdir(parents=True, exist_ok=True)
        (store / blob).write_bytes(b"x" * 1000)
        (model / "blobs" / f"b{i}").symlink_to(f"../../blobs/{blob[:2]}/{blob}")
        (model / "snapshots" / "rev" / f"f{i}").symlink_to(f"../../blobs/b{i}")
    return str(model)


class TestHfCache:
    def test_frees_the_shared_data_but_not_another_models(self, tmp_path):
        hub = tmp_path / "hub"
        gone = _hf_model(hub, "models--a--old", ["aa1", "bb2"])
        kept = _hf_model(hub, "models--b--other", ["bb2"])
        assert hf_cache.size([gone]) == 1100
        assert hf_cache.remove([gone]) == 1100
        assert not os.path.exists(gone) and os.path.isdir(kept)
        assert not (hub / "blobs/aa/aa1").exists()
        assert (hub / "blobs/bb/bb2").exists()

    def test_a_link_out_of_the_cache_is_not_followed(self, tmp_path):
        model = _hf_model(tmp_path / "hub", "models--a--old", [])
        mine = tmp_path / "mine"
        mine.write_text("keep")
        (tmp_path / "hub/models--a--old/blobs/out").symlink_to(mine)
        hf_cache.remove([model])
        assert mine.read_text() == "keep"

    def test_runs_without_the_venv(self, tmp_path):
        """uninstall.sh calls it after the venv is gone."""
        model = _hf_model(tmp_path / "hub", "models--a--old", ["aa1"])
        out = subprocess.run(
            [sys.executable, "-I", os.path.join(REPO, "verbal_code/hf_cache.py"),
             "remove", model], capture_output=True, text=True, check=True)
        assert out.stdout == "0 MB\n" and not os.path.exists(model)


class TestCacheOffer:
    @pytest.fixture
    def models(self, tmp_path, monkeypatch):
        monkeypatch.setattr(retired, "HF_HUB", str(tmp_path / "hub"))
        monkeypatch.setattr(retired, "CACHE", str(tmp_path / "vc"))
        monkeypatch.setattr(retired, "RETIRED", {"old": retired.Retired(
            "Old", "old-onnx", hf_models=("models--old--*",),
            cache_dirs=("old",))})
        (tmp_path / "vc/old/m").mkdir(parents=True)
        (tmp_path / "vc/old/m/model").write_bytes(b"x" * 3_000_000)
        (tmp_path / "vc/gguf").mkdir()
        return (_hf_model(tmp_path / "hub", "models--old--v1", ["aa1"]),
                _hf_model(tmp_path / "hub", "models--other--v1", ["bb1"]),
                tmp_path / "vc")

    def test_a_yes_deletes_only_what_was_listed(self, models, capsys):
        old, other, cache = models
        prompts = []
        retired.offer_caches(True, lambda p: prompts.append(p) or "y")
        out = capsys.readouterr().out
        assert old in out and str(cache / "old") in out and other not in out
        assert prompts == ["Delete them and free 3 MB? [y/N] "]
        assert not os.path.exists(old) and not (cache / "old").exists()
        assert os.path.isdir(other) and (cache / "gguf").is_dir()
        retired.offer_caches(True, lambda p: pytest.fail("asked again"))

    @pytest.mark.parametrize("answer", ["", "n", "yes please", EOFError()])
    def test_anything_else_keeps_them(self, models, answer, capsys):
        def ask(prompt):
            if isinstance(answer, BaseException):
                raise answer
            return answer

        retired.offer_caches(True, ask)
        assert os.path.isdir(models[0]) and (models[2] / "old").is_dir()
        assert "Kept" in capsys.readouterr().out

    def test_without_a_terminal_it_only_says_so(self, models, capsys):
        retired.offer_caches(False, lambda p: pytest.fail("asked"))
        assert "3 MB" in capsys.readouterr().out and os.path.isdir(models[0])
