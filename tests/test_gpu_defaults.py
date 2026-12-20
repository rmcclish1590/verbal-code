"""GPU-first defaults (MCC-210): the recommended GPU model, per-engine
GPU/CPU labels and the once-per-install tray suggestion."""

from __future__ import annotations

import pytest

from verbal_code import app, gpu

GiB = 1024 ** 3


def _report(backend="rocm", total=16 * GiB, used=1 * GiB):
    device = gpu.GpuDevice(vendor="amd", name="RX 9060 XT", pci_id="1002:7590",
                           target="gfx1200", vram_total=total, vram_used=used,
                           index=0, supported=True)
    return gpu.GpuReport("amd", [device], True, "ok", backend, chosen=device)


class TestGpuWhisperModel:
    def test_no_usable_gpu_recommends_nothing(self):
        assert gpu.gpu_whisper_model(_report("cpu")) is None
        assert gpu.gpu_whisper_model(gpu.GpuReport()) is None

    @pytest.mark.parametrize(("free_gib", "model"), [
        (15, "large-v3-turbo"),
        (4, "large-v3-turbo"),
        (3.9, "distil-small.en"),
        (1, "distil-small.en"),
    ])
    def test_free_vram_picks_the_model(self, free_gib, model):
        report = _report(total=16 * GiB, used=int((16 - free_gib) * GiB))
        assert gpu.gpu_whisper_model(report) == model

    def test_unknown_used_vram_falls_back_to_the_total(self):
        assert gpu.gpu_whisper_model(_report(used=None)) == "large-v3-turbo"
        assert gpu.gpu_whisper_model(_report(total=2 * GiB, used=None)) == \
            "distil-small.en"
        assert gpu.gpu_whisper_model(_report(total=None, used=None)) == \
            "distil-small.en"

    def test_machine_line_carries_it_only_with_a_gpu(self):
        assert _report().machine_line("cp312").endswith(" whisper_model=large-v3-turbo")
        assert "whisper_model" not in gpu.GpuReport().machine_line("cp312")


class TestInstalledGpuBackend:
    def test_marker_and_build_agree(self, monkeypatch):
        monkeypatch.setattr(gpu, "read_marker", lambda: "rocm")
        monkeypatch.setattr(gpu, "installed_ct2_flavor", lambda: ("rocm", "4.9.1"))
        assert gpu.installed_gpu_backend() == "rocm"

    def test_replaced_rocm_build_or_cpu_marker_is_none(self, monkeypatch):
        monkeypatch.setattr(gpu, "installed_ct2_flavor", lambda: ("pypi", "4.9.1"))
        monkeypatch.setattr(gpu, "read_marker", lambda: "rocm")
        assert gpu.installed_gpu_backend() is None
        monkeypatch.setattr(gpu, "read_marker", lambda: "cpu")
        assert gpu.installed_gpu_backend() is None
        monkeypatch.setattr(gpu, "read_marker", lambda: "cuda")
        assert gpu.installed_gpu_backend() == "cuda"


class TestGpuEngines:
    def test_per_engine_device_setting(self, monkeypatch):
        monkeypatch.setattr(gpu, "installed_gpu_backend", lambda: "rocm")
        monkeypatch.setattr(gpu, "GPU_CAPABLE_ENGINES",
                            frozenset({"whisper", "parakeet"}))
        cfg = {"stt": {"whisper": {"device": "cpu"}, "parakeet": {}}}
        assert app._gpu_engines(cfg) == {"parakeet"}
        assert app._gpu_engines({}) == {"whisper", "parakeet"}

    def test_no_backend_no_gpu_engines(self, monkeypatch):
        monkeypatch.setattr(gpu, "installed_gpu_backend", lambda: None)
        assert app._gpu_engines({}) == frozenset()

    def test_vulkan_driver_makes_transcribe_cpp_a_gpu_engine(
            self, monkeypatch, tmp_path):
        # MCC-231: a Vulkan driver, not the CTranslate2 build, decides it.
        monkeypatch.setattr(gpu, "installed_gpu_backend", lambda: None)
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
        assert app.suggest_gpu_engine({"stt": {"engine": "sherpa"}}, tray,
                                      frozenset({"whisper"}), str(blocker / "m"))
        assert len(tray.notes) == 1
