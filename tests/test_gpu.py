"""GPU detection (MCC-194, MCC-257) against a fake sysfs tree and fake commands."""

from __future__ import annotations

import subprocess
import sys

import pytest

from verbal_code import gpu

LD_CUDA = (
    "\tlibcublas.so.12 (libc6,x86-64) => /usr/lib/libcublas.so.12\n"
    "\tlibcudnn.so.9 (libc6,x86-64) => /usr/lib/libcudnn.so.9\n"
)
SMI = "0, NVIDIA GeForce RTX 4070, 12282, 300, 8.9\n"


def _card(root, n: int, vendor: str, device: str, address: str,
          vram_total: int | None = None, vram_used: int | None = None) -> None:
    pci = root / "devices" / "pci0000:00" / f"0000:{address}"
    pci.mkdir(parents=True)
    (pci / "vendor").write_text(vendor + "\n")
    (pci / "device").write_text(device + "\n")
    if vram_total is not None:
        (pci / "mem_info_vram_total").write_text(f"{vram_total}\n")
        (pci / "mem_info_vram_used").write_text(f"{vram_used}\n")
    card = root / "class" / "drm" / f"card{n}"
    card.mkdir(parents=True)
    (card / "device").symlink_to(pci)
    # A connector entry next to the card must be ignored.
    (root / "class" / "drm" / f"card{n}-DP-1").mkdir()


class FakeRun:
    """Answers commands by program name; records every call."""

    def __init__(self, outputs: dict[str, object]):
        self.outputs = outputs
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kwargs):
        assert kwargs.get("timeout", 99) <= gpu.PROBE_TIMEOUT_SECONDS
        self.calls.append(cmd)
        name = cmd[0].rsplit("/", 1)[-1]
        out = self.outputs.get(name)
        if out is None:
            raise FileNotFoundError(name)
        if isinstance(out, BaseException):
            raise out
        if isinstance(out, tuple):
            code, stdout = out
            return subprocess.CompletedProcess(cmd, code, stdout, "")
        return subprocess.CompletedProcess(cmd, 0, out, "")


def _detect(tmp_path, outputs, *, files=(), pip_dirs=()):
    run = FakeRun(outputs)
    report = gpu.detect(
        sysfs_root=str(tmp_path),
        run=run,
        which=lambda name: f"/usr/bin/{name}" if name in outputs else None,
        exists=lambda path: path in files,
        nvidia_pip_lib_dirs=lambda: list(pip_dirs),
    )
    return report, run


@pytest.fixture
def nvidia(tmp_path):
    _card(tmp_path, 0, "0x10de", "0x2786", "01:00.0")
    return tmp_path


class TestNvidia:
    def test_driver_and_libs_recommend_cuda(self, nvidia):
        report, _ = _detect(nvidia, {"nvidia-smi": SMI, "ldconfig": LD_CUDA})
        assert report.recommended_backend == "cuda"
        assert report.chosen.name == "NVIDIA GeForce RTX 4070"
        assert report.chosen.target == "8.9"
        assert report.chosen.vram_total == 12282 * 1024**2

    def test_pip_installed_cuda_libs_count(self, nvidia):
        report, _ = _detect(
            nvidia, {"nvidia-smi": SMI, "ldconfig": ""},
            files={"/site/nvidia/cublas/lib/libcublas.so.12",
                   "/site/nvidia/cudnn/lib/libcudnn.so.9"},
            pip_dirs=["/site/nvidia/cublas/lib", "/site/nvidia/cudnn/lib"],
        )
        assert report.recommended_backend == "cuda"

    def test_no_driver_means_cpu(self, nvidia):
        report, _ = _detect(nvidia, {"ldconfig": LD_CUDA})
        assert report.recommended_backend == "cpu"
        assert "nvidia-smi" in report.runtime_detail

    def test_missing_cuda_libs_means_cpu(self, nvidia):
        report, _ = _detect(nvidia, {"nvidia-smi": SMI, "ldconfig": ""})
        assert report.recommended_backend == "cpu"
        assert "libcudnn.so.9" in report.runtime_detail


def test_an_amd_gpu_is_present_but_nothing_whisper_can_use(tmp_path):
    _card(tmp_path, 1, "0x1002", "0x7590", "12:00.0")
    report, run = _detect(tmp_path, {"nvidia-smi": SMI, "ldconfig": LD_CUDA})
    assert (report.vendor, report.recommended_backend) == ("none", "cpu")
    assert run.calls == []  # no command runs without an NVIDIA card
    assert gpu.amd_gpu_present(str(tmp_path))


def test_no_gpu_means_cpu(tmp_path):
    report, run = _detect(tmp_path, {})
    assert report.recommended_backend == "cpu"
    assert "no NVIDIA GPU found" in report.runtime_detail
    assert run.calls == []
    assert not gpu.amd_gpu_present(str(tmp_path))


def test_detection_never_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "_pci_cards", lambda root: 1 / 0)
    report = gpu.detect(sysfs_root=str(tmp_path))
    assert report.recommended_backend == "cpu"
    assert "detection failed" in report.runtime_detail


def test_import_pulls_in_no_gpu_library():
    code = ("import sys, verbal_code.gpu; "
            "print(any(m.split('.')[0] in ('ctranslate2', 'faster_whisper') "
            "for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True).stdout.strip()
    assert out == "False"


class TestFreeVram:
    """gpu.free_vram: the cheap re-read behind the Whisper GPU retry (MCC-206)."""

    def test_amd_reads_two_sysfs_files(self, tmp_path):
        base = tmp_path / "bus/pci/devices/0000:12:00.0"
        base.mkdir(parents=True)
        (base / "mem_info_vram_total").write_text(str(16 * 1024**3))
        (base / "mem_info_vram_used").write_text(str(3 * 1024**3))
        device = gpu.GpuDevice("amd", "RX", "1002:7590", pci_address="0000:12:00.0")
        assert gpu.free_vram(device, sysfs_root=str(tmp_path)) == 13 * 1024**3

    def test_amd_unreadable_is_none(self, tmp_path):
        device = gpu.GpuDevice("amd", "RX", "1002:7590", pci_address="0000:99:00.0")
        assert gpu.free_vram(device, sysfs_root=str(tmp_path)) is None

    def test_nvidia_queries_one_device(self):
        calls = []

        def run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            return subprocess.CompletedProcess(cmd, 0, stdout="8192, 2048\n", stderr="")

        device = gpu.GpuDevice("nvidia", "RTX", "10de:2684", index=1)
        free = gpu.free_vram(device, run=run, which=lambda n: "/usr/bin/" + n)
        assert free == 6144 * 1024**2
        assert calls[0][0][-2:] == ["-i", "1"]
        assert calls[0][1]["timeout"] <= 5

    def test_nvidia_failure_or_missing_tool_is_none(self):
        device = gpu.GpuDevice("nvidia", "RTX", "10de:2684", index=0)

        def bad(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout="garbage\n", stderr="")

        assert gpu.free_vram(device, run=bad, which=lambda n: n) is None
        assert gpu.free_vram(device, which=lambda n: None) is None
