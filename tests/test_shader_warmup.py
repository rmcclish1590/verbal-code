"""Shader warm-up at install, update and after a Mesa update (MCC-238)."""

import numpy as np
import pytest

from verbal_code import shader_warmup, vulkan


@pytest.fixture
def stamp(tmp_path, monkeypatch):
    path = tmp_path / "installed-version"
    path.write_text("version=1.0\ncommit=abc\n")
    monkeypatch.setattr(vulkan, "STAMP_FILE", str(path))
    return path


@pytest.fixture
def downloaded(monkeypatch):
    from verbal_code import gguf_models

    monkeypatch.setattr(gguf_models, "is_downloaded", lambda name: True)


class _Transcriber:
    def __init__(self, fail=None):
        self.fail = fail
        self.events = []

    def load_model(self):
        self.events.append("load")
        if self.fail:
            raise self.fail

    def warm_shaders(self):
        self.events.append("warm")
        return True

    def unload_model(self):
        self.events.append("unload")


class TestStampFields:
    def test_set_replaces_or_adds_and_keeps_the_rest(self, stamp):
        assert vulkan.set_stamp_field("mesa_version", "26.1")
        assert vulkan.set_stamp_field("mesa_version", "26.2")
        assert stamp.read_text() == "version=1.0\ncommit=abc\nmesa_version=26.2\n"
        assert vulkan.stamp_field("mesa_version") == "26.2"
        assert vulkan.stamp_field("nothing") is None

    def test_no_stamp_is_not_created(self, tmp_path):
        missing = tmp_path / "none"
        assert not vulkan.set_stamp_field("mesa_version", "1", str(missing))
        assert not missing.exists()


class TestWarm:
    def test_signals_cover_every_length_up_to_the_chunk(self):
        lengths = [len(s) / 16000 for s in shader_warmup.warm_signals()]
        assert lengths == [1, 2, 4, 8, 15, 25]
        signals = shader_warmup.warm_signals()
        assert all(s.dtype == np.float32 and s.any() for s in signals)

    def test_warms_and_unloads(self, downloaded):
        made = _Transcriber()
        result = shader_warmup.warm(create=lambda: made, mesa=lambda: "26.2")
        assert result.status == "warmed" and result.mesa == "26.2"
        assert made.events == ["load", "warm", "unload"]
        assert result.describe().startswith("warmed in ")

    def test_skipped_without_the_model_and_never_downloads(self, monkeypatch):
        from verbal_code import gguf_models

        monkeypatch.setattr(gguf_models, "is_downloaded", lambda name: False)
        monkeypatch.setattr(gguf_models, "ensure_downloaded",
                            lambda *a: pytest.fail("must not download"))
        result = shader_warmup.warm(create=_Transcriber, mesa=lambda: None)
        assert result.describe() == "skipped: the transcribe_cpp model isn't downloaded"

    def test_a_recorded_none_never_starts_a_worker(self, downloaded, stamp):
        stamp.write_text("vulkan_device=none\n")
        result = shader_warmup.warm(create=lambda: pytest.fail("started"),
                                    mesa=lambda: "1")
        assert result.describe() == "skipped: no Vulkan GPU"

    def test_no_vulkan_gpu_is_skipped_other_failures_fail(self, downloaded):
        from verbal_code.transcriber import GpuRequiredError

        none = _Transcriber(GpuRequiredError("no Vulkan GPU found"))
        assert shader_warmup.warm(create=lambda: none, mesa=lambda: "1").describe() \
            == "skipped: no Vulkan GPU found"
        assert none.events == ["load", "unload"]
        lost = _Transcriber(RuntimeError("device lost"))
        result = shader_warmup.warm(create=lambda: lost, mesa=lambda: "1")
        assert result.describe() == "failed: RuntimeError: device lost"

    def test_main_records_mesa_only_after_a_warm_up(self, stamp, monkeypatch, capsys):
        monkeypatch.setattr(shader_warmup, "warm",
                            lambda: shader_warmup.WarmResult("skipped", "x", mesa="26"))
        assert shader_warmup.main(["--record"]) == 0
        assert "mesa_version" not in stamp.read_text()
        monkeypatch.setattr(shader_warmup, "warm",
                            lambda: shader_warmup.WarmResult("warmed", mesa="26.2"))
        assert shader_warmup.main(["--record"]) == 0
        assert "mesa_version=26.2" in stamp.read_text()
        assert capsys.readouterr().out.splitlines()[-1] == "warmed in 0.0 s (Mesa 26.2)"


class TestTranscriberWarm:
    def test_runs_every_length_on_the_loaded_model(self):
        engine_runs = []

        class Engine:
            def transcribe(self, pcm):
                engine_runs.append(len(pcm))
                return ""

        from verbal_code.transcriber import TranscribeCppTranscriber

        t = TranscribeCppTranscriber()
        assert not t.warm_shaders()  # nothing loaded
        t._engine = Engine()
        assert t.warm_shaders()
        assert engine_runs == [16000 * s for s in shader_warmup.WARM_SECONDS]


class TestAppWarmsAfterAMesaChange:
    def _run(self, monkeypatch, stamp, running, recorded):
        from verbal_code.app import VerbalCode

        if recorded:
            vulkan.set_stamp_field("mesa_version", recorded)
        monkeypatch.setattr(vulkan, "mesa_version", lambda run=None: running)
        app = object.__new__(VerbalCode)
        t = _Transcriber()
        app._warm_shaders_if_mesa_changed(t)
        return t

    def test_a_new_mesa_warms_and_records(self, monkeypatch, stamp):
        t = self._run(monkeypatch, stamp, "26.3", "26.2")
        assert t.events == ["warm"]
        assert vulkan.stamp_field("mesa_version") == "26.3"

    def test_no_record_yet_warms(self, monkeypatch, stamp):
        t = self._run(monkeypatch, stamp, "26.2", None)
        assert t.events == ["warm"]

    def test_same_or_unknown_mesa_does_nothing(self, monkeypatch, stamp):
        assert self._run(monkeypatch, stamp, "26.2", "26.2").events == []
        assert self._run(monkeypatch, stamp, None, "26.2").events == []

    def test_a_failure_never_raises(self, monkeypatch, stamp):
        from verbal_code.app import VerbalCode

        monkeypatch.setattr(vulkan, "mesa_version", lambda run=None: "27")

        class Broken:
            def warm_shaders(self):
                raise RuntimeError("worker gone")

        object.__new__(VerbalCode)._warm_shaders_if_mesa_changed(Broken())
        assert vulkan.stamp_field("mesa_version") is None
