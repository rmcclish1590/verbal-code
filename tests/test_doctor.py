"""verbal-code --doctor (MCC-194): report, verdict and exit code."""

from __future__ import annotations

import io
import subprocess
import sys

import pytest

from verbal_code import doctor, gpu, memstats, vulkan

NVIDIA = gpu.GpuReport(
    "nvidia", [gpu.GpuDevice("nvidia", "RTX 4070", "10de:2786", target="8.9",
                             index=0, supported=True)],
    True, "NVIDIA driver and CUDA 12 libraries found", "cuda")
RX = vulkan.VulkanDevice("vulkan", "gpu", "AMD Radeon RX 9060 XT", None, "u-1")
WITH_RX = vulkan.VulkanReport([RX])


def _run(config=None, **kwargs) -> tuple[int, str]:
    out = io.StringIO()
    kwargs.setdefault("find_app", lambda: [])
    kwargs.setdefault("find_workers", lambda pid: [])
    kwargs.setdefault("report", gpu.GpuReport())
    kwargs.setdefault("vulkan_report", vulkan.VulkanReport([]))
    config = config or {"stt": {"engine": "transcribe_cpp"}}
    code = doctor.run_doctor(config, out=out, env={}, **kwargs)
    return code, out.getvalue()


class TestWhisperVerdict:
    """Whisper uses an NVIDIA GPU or the CPU (MCC-257)."""

    def _doctor(self, report=None, **whisper):
        return _run({"stt": {"engine": "whisper", "whisper": whisper}},
                    report=report or gpu.GpuReport())

    def test_nvidia_is_gpu_ok(self):
        code, out = self._doctor(NVIDIA)
        assert code == 0
        assert out.rstrip().endswith("Verdict: GPU OK")
        assert "device=cuda compute_type=float16" in out

    def test_auto_without_one_is_the_cpu_and_exits_0(self):
        code, out = self._doctor()
        assert code == 0
        assert "Verdict: CPU (no NVIDIA GPU found" in out
        assert "device=cpu compute_type=int8" in out

    @pytest.mark.parametrize("whisper", [{"device": "cuda"}, {"gpu_required": True}])
    def test_insisting_on_the_gpu_exits_1(self, whisper):
        code, out = self._doctor(**whisper)
        assert code == 1
        assert "CPU (GPU problem: no NVIDIA GPU found" in out

    def test_device_cpu_is_no_problem(self):
        code, out = self._doctor(NVIDIA, device="cpu")
        assert code == 0 and "Verdict: CPU (stt.whisper.device is cpu)" in out


def test_the_gpu_section_is_the_vulkan_device_only():
    _, out = _run({"stt": {"engine": "whisper"}}, report=NVIDIA,
                  vulkan_report=WITH_RX)
    assert "GPU (Vulkan, transcribe_cpp)" in out
    assert "AMD Radeon RX 9060 XT" in out
    assert "RTX 4070" not in out and "CTranslate2" not in out


class TestVulkanVerdict:
    """With Parakeet on Vulkan as the engine, the Vulkan device decides
    (MCC-252)."""

    CONFIG = {"stt": {"engine": "transcribe_cpp"}}

    def _doctor(self, devices):
        return _run(self.CONFIG, vulkan_report=vulkan.VulkanReport(devices))

    def test_working_device_is_gpu_ok(self):
        code, out = self._doctor([RX])
        assert code == 0
        assert out.rstrip().endswith("Verdict: GPU OK")
        assert "transcribe_cpp (parakeet-tdt-0.6b-v2)" in out

    def test_no_device_is_a_problem(self):
        code, out = self._doctor([])
        assert code == 1
        assert "CPU (GPU problem: no Vulkan GPU found" in out

    def test_recorded_device_missing_is_a_problem(self, monkeypatch):
        monkeypatch.setattr(vulkan, "stamp_device", lambda: "gone")
        code, out = self._doctor([RX])
        assert code == 1
        assert "Vulkan device gone not found" in out


@pytest.mark.parametrize(("env", "last"), [
    ({}, "default, 8 arenas per core)"), ({"MALLOC_ARENA_MAX": "2"}, "2")])
def test_allocator_variables_are_listed(env, last):
    # MCC-211: the effective allocator settings, with what applies when unset.
    out = io.StringIO()
    doctor.run_doctor({}, out=out, env=env, report=gpu.GpuReport(),
                      vulkan_report=vulkan.VulkanReport([]), find_app=lambda: [])
    text = out.getvalue()
    line = next(ln for ln in text.splitlines() if "MALLOC_ARENA_MAX" in ln)
    assert line.endswith(last)
    assert "MALLOC_MMAP_THRESHOLD_" in text and "pins 128 KiB" in text


class TestGpuSuggestion:
    """An engine on the CPU beside a Vulkan GPU gets a switch suggestion
    (MCC-210, MCC-257)."""

    @pytest.mark.parametrize("engine", ["parakeet", "sherpa", "whisper"])
    def test_an_engine_on_the_cpu_gets_the_command(self, engine):
        code, out = _run({"stt": {"engine": engine}}, vulkan_report=WITH_RX)
        assert code == 0
        line = next(ln for ln in out.splitlines() if ln.startswith("Suggestion:"))
        assert f"{engine} engine runs on the CPU" in line
        assert ("verbal-code --set-model transcribe_cpp parakeet-tdt-0.6b-v2 "
                "--download-model") in line

    @pytest.mark.parametrize("kwargs", [
        {"config": {"stt": {"engine": "transcribe_cpp"}}, "vulkan_report": WITH_RX},
        {"config": {"stt": {"engine": "whisper"}}, "vulkan_report": WITH_RX,
         "report": NVIDIA},
        {"config": {"stt": {"engine": "parakeet"}}},
    ], ids=["on the GPU", "whisper on NVIDIA", "no GPU"])
    def test_no_suggestion(self, kwargs):
        assert "Suggestion:" not in _run(**kwargs)[1]


class TestRunningApp:
    """The running app's own memory (MCC-205)."""

    def test_not_running(self):
        code, out = _run(vulkan_report=WITH_RX)
        assert "not running" in out
        assert code == 0

    def test_prints_rss_pss_and_vram(self):
        snap = memstats.MemorySnapshot(rss=300 * 2**20, pss=275 * 2**20,
                                       vram=2287 * 2**20)
        code, out = _run(vulkan_report=WITH_RX,
                         find_app=lambda: [4242], measure=lambda pid: snap)
        assert "pid 4242" in out
        assert "Host RSS" in out and "300 MiB" in out
        assert "Host PSS" in out and "275 MiB" in out
        assert "Process VRAM" in out and "2287 MiB" in out
        assert code == 0

    def test_the_speech_worker_is_reported_apart(self):
        # MCC-240: the daemon, then its worker, each with its own numbers.
        snaps = {4242: memstats.MemorySnapshot(rss=100 * 2**20, pss=90 * 2**20,
                                               vram=0),
                 5151: memstats.MemorySnapshot(rss=150 * 2**20, pss=131 * 2**20,
                                               vram=707 * 2**20)}
        _, out = _run(vulkan_report=WITH_RX, find_app=lambda: [4242],
                      measure=snaps.__getitem__,
                      find_workers=lambda pid: [5151] if pid == 4242 else [])
        daemon, worker = out.split("Speech worker")
        assert "pid 4242" in daemon and "90 MiB" in daemon
        assert "pid 5151" in worker and "131 MiB" in worker and "707 MiB" in worker

    def test_no_worker_says_so(self):
        snap = memstats.MemorySnapshot(rss=1, pss=1, vram=0)
        _, out = _run(vulkan_report=WITH_RX, find_app=lambda: [7],
                      measure=lambda pid: snap)
        assert "Speech worker" in out and "not running" in out

    def test_unreadable_values_print_unknown(self):
        code, out = _run(vulkan_report=WITH_RX,
                         find_app=lambda: [7],
                         measure=lambda pid: memstats.MemorySnapshot())
        assert out.count("unknown") >= 3
        assert code == 0

    def test_failures_never_change_the_exit_code(self):
        def boom(*args):
            raise RuntimeError("no /proc")

        for kwargs in ({"find_app": boom}, {"find_app": lambda: [7], "measure": boom}):
            code, out = _run(vulkan_report=WITH_RX, **kwargs)
            assert code == 0 and "Verdict: GPU OK" in out
            assert "unknown" in out

    def test_no_gpu_shows_host_memory_only(self):
        snap = memstats.MemorySnapshot(rss=1, pss=1, vram=0)
        _, out = _run(find_app=lambda: [7], measure=lambda pid: snap)
        assert "Host PSS" in out
        assert "Process VRAM" not in out


@pytest.mark.parametrize(
    ("device", "compute", "nvidia_ok", "expected"),
    [
        ("auto", "auto", True, ("cuda", "float16")),
        ("auto", "auto", False, ("cpu", "int8")),
        ("cuda", "int8", True, ("cuda", "int8")),  # explicit compute respected
        ("cpu", "auto", True, ("cpu", "int8")),
    ],
)
def test_effective_whisper_device(device, compute, nvidia_ok, expected):
    assert doctor.effective_whisper_device(device, compute, nvidia_ok) == expected


def test_cli_doctor_skips_validation_and_needs_no_config(tmp_path):
    """--doctor runs with a config validate_config would reject."""
    bad = tmp_path / "config.yaml"
    bad.write_text("stt:\n  engine: nonsense\n")
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    result = subprocess.run(
        [sys.executable, "-m", "verbal_code", "--doctor", "-c", str(bad)],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert "Verdict:" in result.stdout, result.stderr
    # An unknown engine runs on the CPU: nothing GPU is expected, so exit 0.
    assert result.returncode == 0
