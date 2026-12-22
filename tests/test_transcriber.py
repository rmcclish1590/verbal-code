import os
import sys

import numpy as np
import pytest

from verbal_code import vulkan
from verbal_code.transcriber import (
    AVAILABLE_MODELS,
    DEFAULT_ENGINE,
    TranscriberBase,
    apply_selection,
    create_transcriber,
    current_selection,
    installed_engines,
    physical_core_count,
)


class TestTranscriberBaseStreamingDefaults:
    class _Minimal(TranscriberBase):
        def load_model(self):
            pass

        def transcribe_batch(self, audio):
            return ""

        def reset(self):
            pass

    def test_default_stream_yields_nothing(self):
        t = self._Minimal()
        assert list(t.transcribe_stream(np.zeros(10, dtype=np.float32))) == []

    def test_default_finalize_is_empty(self):
        t = self._Minimal()
        assert t.stream_finalize() == ""
        assert TranscriberBase.supports_live_streaming is False

    def test_default_unload_is_a_no_op(self):
        self._Minimal().unload_model()


class TestModelSelectionHelpers:
    MODEL = "parakeet-tdt-0.6b-v2"

    @pytest.mark.parametrize("config", [
        {}, {"stt": None}, {"stt": {}}, {"stt": {"transcribe_cpp": None}}])
    def test_current_selection_defaults(self, config):
        assert current_selection(config) == ("transcribe_cpp", self.MODEL)

    def test_the_default_engine_is_in_the_catalogue(self):
        assert list(AVAILABLE_MODELS) == [DEFAULT_ENGINE] == installed_engines()

    def test_not_installed_means_no_engine(self, monkeypatch):
        monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
        assert installed_engines() == []

    def test_apply_selection_round_trips(self):
        cfg: dict = {}
        apply_selection(cfg, "transcribe_cpp", "m")
        assert current_selection(cfg) == ("transcribe_cpp", "m")

    def test_apply_selection_preserves_other_settings(self):
        cfg = {"stt": {"transcribe_cpp": {"n_threads": 3}}}
        apply_selection(cfg, "transcribe_cpp", "m")
        assert cfg["stt"]["transcribe_cpp"] == {"n_threads": 3, "model": "m"}


class TestCreateTranscriber:
    def test_cpu_threads_reaches_the_engine(self):
        t = create_transcriber({"stt": {"cpu_threads": 3}})
        assert t.cpu_threads == 3

    def test_cpu_threads_unset_uses_physical_cores(self, monkeypatch):
        monkeypatch.setattr(
            "verbal_code.transcriber.physical_core_count", lambda: 6
        )
        assert create_transcriber({}).cpu_threads == 6

    def test_an_unknown_engine_is_an_error(self):
        with pytest.raises(ValueError, match="nonsense"):
            create_transcriber({"stt": {"engine": "nonsense"}})


class TestMachineWithoutAGpu:
    """The installer recorded that there is none: the CPU from the start, not
    as a fallback the user is told about at every load (MCC-260)."""

    @pytest.fixture(autouse=True)
    def _recorded(self):
        with open(vulkan.STAMP_FILE, "w") as f:
            f.write("vulkan_device=none\n")

    def test_runs_on_the_cpu_by_design(self):
        t = create_transcriber({})
        assert t.requested_device == t.device == "cpu"
        assert t.fallback_reason is None

    def test_live_typing_stays_off(self):
        config = {"stt": {"streaming_enabled": True}}
        assert current_selection(config)[1] == "parakeet-tdt-0.6b-v2"
        assert not create_transcriber(config).supports_live_streaming

    def test_gpu_required_still_tries_the_gpu(self):
        t = create_transcriber({"stt": {"transcribe_cpp": {"gpu_required": True}}})
        assert t.requested_device == "auto"

    @pytest.mark.parametrize("stamp", ["", "vulkan_device=u-1\n"])
    def test_anything_else_tries_the_gpu(self, stamp):
        with open(vulkan.STAMP_FILE, "w") as f:
            f.write(stamp)
        assert create_transcriber({}).requested_device == "auto"


def _write_topology(root, cpu: int, package: int, core: int) -> None:
    topo = root / f"cpu{cpu}" / "topology"
    topo.mkdir(parents=True)
    (topo / "physical_package_id").write_text(f"{package}\n")
    (topo / "core_id").write_text(f"{core}\n")


class TestPhysicalCoreCount:
    def test_counts_smt_siblings_once(self, tmp_path):
        # 6 cores x 2 threads, like the Ryzen 5 5600G.
        for cpu in range(12):
            _write_topology(tmp_path, cpu, package=0, core=cpu % 6)
        assert physical_core_count(str(tmp_path)) == 6

    def test_falls_back_to_cpu_count_without_topology(self, tmp_path, monkeypatch):
        monkeypatch.setattr("os.cpu_count", lambda: 3)
        assert physical_core_count(str(tmp_path)) == 3


class TestDefaultDownload:
    def test_loads_then_releases_the_model(self):
        events = []

        class Engine(TranscriberBase):
            def load_model(self):
                events.append("load")

            def unload_model(self):
                events.append("unload")

            def transcribe_batch(self, audio):
                return ""

            def reset(self):
                pass

        engine = Engine()
        assert engine.is_model_downloaded() is False
        engine.download_model()
        assert events == ["load", "unload"]


# The MCC-42 contract in one table: only engines whose streamed text is final
# may claim live streaming, since the app injects that text as it arrives.
_LIVE_STREAMING_CONTRACT = {
    "transcribe_cpp": False,
}


class TestEngineContract:
    def test_every_engine_has_a_declared_contract(self):
        assert set(_LIVE_STREAMING_CONTRACT) == set(AVAILABLE_MODELS)

    @pytest.mark.parametrize("engine", list(_LIVE_STREAMING_CONTRACT))
    def test_live_streaming_flag(self, engine):
        t = create_transcriber({"stt": {"engine": engine}})
        assert isinstance(t, TranscriberBase)
        assert t.supports_live_streaming is _LIVE_STREAMING_CONTRACT[engine]

    @pytest.mark.parametrize("engine", list(_LIVE_STREAMING_CONTRACT))
    def test_every_engine_can_unload(self, engine):
        # Constructed but never loaded: unloading must still be safe, since
        # a model switch may unload a transcriber whatever its state.
        create_transcriber({"stt": {"engine": engine}}).unload_model()


class TestImportIsolation:
    def test_no_engine_library_is_imported(self, tmp_path):
        """MCC-231: validation, construction and the tray's model list only
        find the package. Importing it starts the native runtime (checked in
        a fresh interpreter), and it is never imported in the daemon."""
        import json
        import subprocess

        code = (
            "import json, sys\n"
            "from verbal_code.app import validate_config, _uses_gpu\n"
            "from verbal_code.transcriber import create_transcriber, "
            "installed_engines, current_selection\n"
            "cfg = {'stt': {}, "
            "'audio': {'sample_rate': 16000}}\n"
            "validate_config(cfg); create_transcriber(cfg); installed_engines()\n"
            "current_selection(cfg); _uses_gpu(cfg)\n"
            "print(json.dumps([m for m in ('transcribe_cpp',) if m in sys.modules]))\n"
        )
        # validate_config only find_spec()s transcribe_cpp, so an empty stand-in
        # package lets this run where the real wheels aren't installed (CI).
        fake_lib = tmp_path / "fake_lib"
        (fake_lib / "transcribe_cpp").mkdir(parents=True)
        (fake_lib / "transcribe_cpp" / "__init__.py").write_text("")
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                                text=True, timeout=120, cwd=str(tmp_path),
                                env={**os.environ, "HOME": str(tmp_path),
                                     "PYTHONPATH": os.pathsep.join(
                                         [str(fake_lib), repo])})
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout.strip().splitlines()[-1]) == []
