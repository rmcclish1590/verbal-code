"""GPU-first defaults (MCC-210): per-engine
GPU/CPU labels and the once-per-install tray suggestion."""

from __future__ import annotations

from verbal_code import app, gpu


class TestGpuEngines:
    def test_per_engine_device_setting(self, monkeypatch):
        monkeypatch.setattr(gpu, "detect",
                            lambda: gpu.GpuReport(recommended_backend="cuda"))
        monkeypatch.setattr(gpu, "GPU_CAPABLE_ENGINES",
                            frozenset({"whisper"}))
        assert app._gpu_engines({}) == {"whisper"}
        cfg = {"stt": {"whisper": {"device": "cpu"}}}
        assert app._gpu_engines(cfg) == frozenset()

    def test_no_nvidia_gpu_no_gpu_engines(self):
        assert app._gpu_engines({}) == frozenset()

    def test_vulkan_driver_makes_transcribe_cpp_a_gpu_engine(
            self, monkeypatch, tmp_path):
        # MCC-231: a Vulkan driver decides it.
        icd = tmp_path / "icd.d"
        icd.mkdir()
        monkeypatch.setattr(gpu, "VULKAN_ICD_DIRS", (str(icd),))
        (icd / "lvp_icd.x86_64.json").write_text("{}")  # software: the CPU
        assert app._gpu_engines({}) == frozenset()
        (icd / "radeon_icd.x86_64.json").write_text("{}")
        assert app._gpu_engines({}) == {"transcribe_cpp"}
        cfg = {"stt": {"transcribe_cpp": {"device": "cpu"}}}
        assert app._gpu_engines(cfg) == frozenset()


class _Tray:
    def __init__(self):
        self.notes = []

    def notify(self, title, msg):
        self.notes.append(msg)


class TestSuggestGpuEngine:
    def test_cpu_engine_on_gpu_machine_notifies_once(self, tmp_path):
        marker = str(tmp_path / "share" / "gpu-suggestion-shown")
        cfg = {"stt": {"engine": "parakeet"}}
        tray = _Tray()
        assert app.suggest_gpu_engine(cfg, tray, frozenset({"whisper"}), marker)
        assert len(tray.notes) == 1 and "(GPU)" in tray.notes[0]
        # Later starts stay quiet: the marker persists across restarts.
        assert not app.suggest_gpu_engine(cfg, tray, frozenset({"whisper"}), marker)
        assert len(tray.notes) == 1
        assert cfg == {"stt": {"engine": "parakeet"}}  # never changed silently

    def test_gpu_engine_selected_or_no_gpu_is_quiet(self, tmp_path):
        marker = str(tmp_path / "m")
        tray = _Tray()
        assert not app.suggest_gpu_engine({"stt": {"engine": "whisper"}}, tray,
                                          frozenset({"whisper"}), marker)
        assert not app.suggest_gpu_engine({"stt": {"engine": "parakeet"}}, tray,
                                          frozenset(), marker)
        assert tray.notes == []
        assert not (tmp_path / "m").exists()

    def test_unwritable_marker_still_notifies(self, tmp_path):
        blocker = tmp_path / "file"
        blocker.write_text("")
        tray = _Tray()
        assert app.suggest_gpu_engine({"stt": {"engine": "parakeet"}}, tray,
                                      frozenset({"whisper"}), str(blocker / "m"))
        assert len(tray.notes) == 1
