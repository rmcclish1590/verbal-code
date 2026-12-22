"""verbal-code --doctor (MCC-194): report, verdict and exit code."""

from __future__ import annotations

import io
import subprocess
import sys

import pytest

from verbal_code import doctor, gpu, memstats, vulkan


def _report(backend: str, vendor: str = "amd") -> gpu.GpuReport:
    device = gpu.GpuDevice(
        vendor=vendor, name="AMD Radeon RX 9060 XT", pci_id="1002:7590",
        target="gfx1200", vram_total=16 * 1024**3, vram_used=1024**3,
        index=0, supported=True, official=True,
    )
    if backend == "cpu" and vendor == "none":
        return gpu.GpuReport()
    if backend == "cpu":
        return gpu.GpuReport(
            vendor, [device], False, "ROCm 6.x found; ROCm 7 required", "cpu",
            hint="AMD GPU found but ROCm 6.x found; ROCm 7 required.",
        )
    return gpu.GpuReport(vendor, [device], True, "ROCm 7 runtime found",
                         backend, chosen=device)


def _run(config=None, **kwargs) -> tuple[int, str]:
    out = io.StringIO()
    kwargs.setdefault("find_app", lambda: [])
    kwargs.setdefault("find_workers", lambda pid: [])
    # The verdict on Whisper's backend, unless a test selects another engine.
    config = config or {"stt": {"engine": "whisper"}}
    code = doctor.run_doctor(config, out=out, env={}, **kwargs)
    return code, out.getvalue()


OK = doctor.Ct2Probe(True, 1)
NO_DEVICE = doctor.Ct2Probe(True, 0)


class TestVerdict:
    def test_working_rocm_is_gpu_ok(self):
        code, out = _run(report=_report("rocm"), probe=OK,
                         flavor=("rocm", "4.9.1"), marker="rocm")
        assert code == 0
        assert out.rstrip().endswith("Verdict: GPU OK")
        assert "gfx1200" in out and "officially supported by ROCm 7.2" in out
        assert "1.0 GiB / 16.0 GiB" in out
        assert "device=cuda compute_type=float16" in out

    def test_no_gpu_is_cpu_and_exits_0(self):
        code, out = _run(report=_report("cpu", "none"), probe=NO_DEVICE,
                         flavor=("pypi", "4.9.1"), marker="cpu")
        assert code == 0
        assert "Verdict: CPU (no GPU)" in out

    def test_pip_replaced_rocm_wheel_exits_1(self):
        code, out = _run(report=_report("rocm"), probe=NO_DEVICE,
                         flavor=("pypi", "4.9.1"), marker="rocm")
        assert code == 1
        assert "replaced by a pip upgrade" in out

    def test_gpu_problem_with_cpu_marker_exits_0(self):
        code, out = _run(report=_report("cpu"), probe=NO_DEVICE,
                         flavor=("pypi", "4.9.1"), marker="cpu")
        assert code == 0
        assert "CPU (GPU problem: ROCm 6.x found" in out

    def test_broken_import_exits_1_when_gpu_expected(self):
        probe = doctor.Ct2Probe(False, error="OSError: libhipblas.so.3")
        code, out = _run(report=_report("rocm"), probe=probe,
                         flavor=("rocm", "4.9.1"), marker="rocm")
        assert code == 1
        assert "does not import (OSError: libhipblas.so.3)" in out

    def test_old_install_without_marker_is_cpu_expected(self):
        code, out = _run(report=_report("rocm"), probe=NO_DEVICE,
                         flavor=("pypi", "4.8.4"), marker=None)
        assert code == 0
        assert "installed before GPU support" in out
        assert "ROCm build of CTranslate2 is not installed" in out


class TestVulkanVerdict:
    """With Parakeet on Vulkan as the engine, the Vulkan device decides
    (MCC-252): an absent ROCm build is not a problem."""

    CONFIG = {"stt": {"engine": "transcribe_cpp"}}
    RX = vulkan.VulkanDevice("vulkan", "gpu", "AMD Radeon RX 9060 XT", None, "u-1")

    def _doctor(self, devices):
        return _run(self.CONFIG, report=_report("rocm"), probe=NO_DEVICE,
                    flavor=("pypi", "4.9.1"), marker="cpu",
                    vulkan_report=vulkan.VulkanReport(devices))

    def test_working_device_is_gpu_ok_without_rocm(self):
        code, out = self._doctor([self.RX])
        assert code == 0
        assert out.rstrip().endswith("Verdict: GPU OK")
        assert "transcribe_cpp (parakeet-tdt-0.6b-v2)" in out

    def test_no_device_is_a_problem(self):
        code, out = self._doctor([])
        assert code == 1
        assert "CPU (GPU problem: no Vulkan GPU found" in out

    def test_recorded_device_missing_is_a_problem(self, monkeypatch):
        monkeypatch.setattr(vulkan, "stamp_device", lambda: "gone")
        code, out = self._doctor([self.RX])
        assert code == 1
        assert "Vulkan device gone not found" in out


class TestLibraries:
    """The per-library table and fix commands (MCC-201)."""

    def _report(self):
        report = _report("cpu")
        report.runtime_detail = ("ROCm libraries missing: librocrand.so.1 "
                                 "(rocrand); installed but not in the loader "
                                 "cache: libhipblas.so.3")
        report.fix = "sudo apt install rocrand && sudo ldconfig"
        report.libraries = [
            gpu.LibraryStatus("libamdhip64.so.7", gpu.LIB_OK, "hip-runtime-amd",
                              "/opt/rocm/lib/libamdhip64.so.7"),
            gpu.LibraryStatus("libhipblas.so.3", gpu.LIB_STALE, "hipblas",
                              "/opt/rocm/lib/libhipblas.so.3"),
            gpu.LibraryStatus("librocrand.so.1", gpu.LIB_MISSING, "rocrand",
                              needed_by="libhiprand.so.1"),
        ]
        return report

    def test_table_lists_every_library_and_the_fix(self):
        code, out = _run(report=self._report(), probe=NO_DEVICE,
                         flavor=("pypi", "4.9.1"), marker="cpu")
        assert code == 0
        assert "libamdhip64.so.7" in out and "ok (package hip-runtime-amd)" in out
        assert "libhipblas.so.3" in out and "run sudo ldconfig" in out
        assert ("missing, needed by libhiprand.so.1: sudo apt install rocrand"
                in out)
        assert "Fix                       sudo apt install rocrand && sudo ldconfig" \
            in out
        assert "fix: sudo apt install rocrand && sudo ldconfig" in out

    def test_import_error_on_a_library_names_its_package(self):
        probe = doctor.Ct2Probe(
            False, error="ImportError: librocrand.so.1: cannot open shared "
            "object file: No such file or directory")
        code, out = _run(report=_report("rocm"), probe=probe,
                         flavor=("rocm", "4.9.1"), marker="rocm")
        assert code == 1
        assert "fix: librocrand.so.1 is in the rocrand package" in out


def test_env_vars_are_listed():
    out = io.StringIO()
    doctor.run_doctor({}, out=out, env={"HIP_VISIBLE_DEVICES": "1"},
                      report=_report("cpu", "none"), probe=NO_DEVICE,
                      flavor=("pypi", "4.9.1"), marker="cpu",
                      find_app=lambda: [])
    text = out.getvalue()
    assert "HIP_VISIBLE_DEVICES" in text and "1" in text
    for name in doctor.GPU_ENV_VARS:
        assert name in text
    # MCC-211: the effective allocator settings, with what applies when unset.
    assert "MALLOC_ARENA_MAX" in text and "glibc default" in text
    assert "MALLOC_MMAP_THRESHOLD_" in text and "pins 128 KiB" in text


def test_exported_malloc_arena_max_is_shown():
    out = io.StringIO()
    doctor.run_doctor({}, out=out, env={"MALLOC_ARENA_MAX": "2"},
                      report=_report("cpu", "none"), probe=NO_DEVICE,
                      flavor=("pypi", "4.9.1"), marker="cpu", find_app=lambda: [])
    line = next(ln for ln in out.getvalue().splitlines() if "MALLOC_ARENA_MAX" in ln)
    assert line.split()[-1] == "2"


class TestGpuSuggestion:
    """A CPU-only engine on a working GPU gets a switch suggestion (MCC-210)."""

    def _doctor(self, config, report=None, probe=OK, flavor=("rocm", "4.9.1")):
        return _run(config, report=report or _report("rocm"), probe=probe,
                    flavor=flavor, marker="rocm")

    def test_parakeet_on_a_working_gpu_gets_the_command(self):
        code, out = self._doctor({"stt": {"engine": "parakeet"}})
        assert code == 0
        line = next(ln for ln in out.splitlines() if ln.startswith("Suggestion:"))
        assert "parakeet engine runs on the CPU only" in line
        assert "verbal-code --set-model whisper large-v3-turbo --whisper-gpu" in line

    def test_small_free_vram_suggests_the_small_model(self):
        report = _report("rocm")
        report.chosen.vram_used = report.chosen.vram_total - 2 * 1024**3
        _, out = self._doctor({"stt": {"engine": "sherpa"}}, report=report)
        assert "--set-model whisper distil-small.en --whisper-gpu" in out

    def test_whisper_selected_gets_no_suggestion(self):
        _, out = self._doctor({"stt": {"engine": "whisper"}})
        assert "Suggestion:" not in out

    def test_no_working_gpu_gets_no_suggestion(self):
        _, out = self._doctor({"stt": {"engine": "parakeet"}}, probe=NO_DEVICE)
        assert "Suggestion:" not in out
        _, out = _run({"stt": {"engine": "parakeet"}}, report=_report("cpu", "none"),
                      probe=NO_DEVICE, flavor=("pypi", "4.9.1"), marker="cpu")
        assert "Suggestion:" not in out


class TestRunningApp:
    """The running app's own memory (MCC-205)."""

    def test_not_running(self):
        code, out = _run(report=_report("rocm"), probe=OK,
                         flavor=("rocm", "4.9.1"), marker="rocm")
        assert "not running" in out
        assert code == 0

    def test_prints_rss_pss_and_vram(self):
        snap = memstats.MemorySnapshot(rss=300 * 2**20, pss=275 * 2**20,
                                       vram=2287 * 2**20)
        code, out = _run(report=_report("rocm"), probe=OK,
                         flavor=("rocm", "4.9.1"), marker="rocm",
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
        _, out = _run(report=_report("rocm"), probe=OK, flavor=("rocm", "4.9.1"),
                      marker="rocm", find_app=lambda: [4242],
                      measure=snaps.__getitem__,
                      find_workers=lambda pid: [5151] if pid == 4242 else [])
        daemon, worker = out.split("Speech worker")
        assert "pid 4242" in daemon and "90 MiB" in daemon
        assert "pid 5151" in worker and "131 MiB" in worker and "707 MiB" in worker

    def test_no_worker_says_so(self):
        snap = memstats.MemorySnapshot(rss=1, pss=1, vram=0)
        _, out = _run(report=_report("rocm"), probe=OK, flavor=("rocm", "4.9.1"),
                      marker="rocm", find_app=lambda: [7], measure=lambda pid: snap)
        assert "Speech worker" in out and "not running" in out

    def test_unreadable_values_print_unknown(self):
        code, out = _run(report=_report("rocm"), probe=OK,
                         flavor=("rocm", "4.9.1"), marker="rocm",
                         find_app=lambda: [7],
                         measure=lambda pid: memstats.MemorySnapshot())
        assert out.count("unknown") >= 3
        assert code == 0

    def test_failures_never_change_the_exit_code(self):
        def boom(*args):
            raise RuntimeError("no /proc")

        for kwargs in ({"find_app": boom}, {"find_app": lambda: [7], "measure": boom}):
            code, out = _run(report=_report("rocm"), probe=OK,
                             flavor=("rocm", "4.9.1"), marker="rocm", **kwargs)
            assert code == 0 and "Verdict: GPU OK" in out
            assert "unknown" in out

    def test_no_gpu_shows_host_memory_only(self):
        snap = memstats.MemorySnapshot(rss=1, pss=1, vram=0)
        _, out = _run(report=_report("cpu", "none"), probe=NO_DEVICE,
                      flavor=("pypi", "4.9.1"), marker="cpu",
                      find_app=lambda: [7], measure=lambda pid: snap)
        assert "Host PSS" in out
        assert "Process VRAM" not in out


@pytest.mark.parametrize(
    ("device", "compute", "count", "expected"),
    [
        ("auto", "auto", 1, ("cuda", "float16")),
        ("auto", "auto", 0, ("cpu", "int8")),
        ("cuda", "int8", 1, ("cuda", "int8")),  # explicit compute respected
        ("cpu", "auto", 1, ("cpu", "int8")),
    ],
)
def test_effective_whisper_device(device, compute, count, expected):
    assert doctor.effective_whisper_device(device, compute, count) == expected


class TestProbe:
    def test_reads_device_count(self):
        def run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, "4.9.1\n1\n", "")
        assert doctor.probe_ctranslate2(run=run) == doctor.Ct2Probe(True, 1)

    def test_import_failure_keeps_last_error_line(self):
        def run(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, 1, "", "Traceback ...\nImportError: libamdhip64.so.7\n")
        probe = doctor.probe_ctranslate2(run=run)
        assert not probe.imported
        assert probe.error == "ImportError: libamdhip64.so.7"

    def test_timeout(self):
        def run(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, 60)
        assert not doctor.probe_ctranslate2(run=run).imported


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
    # No marker in the scratch HOME: CPU is expected, so exit 0.
    assert result.returncode == 0


def test_cli_gpu_detect_prints_one_line(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "verbal_code", "--gpu-detect"],
        capture_output=True, text=True, timeout=60,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0
    lines = result.stdout.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("backend=")


class TestAmdRocmLibraries:
    """Which ROCm libraries Whisper loads (MCC-223)."""

    def test_rocm_shows_the_system_libraries_by_default(self):
        _, out = _run(report=_report("rocm"), probe=OK, flavor=("rocm", "4.9.1"),
                      marker="rocm")
        assert "AMD ROCm libraries" in out
        assert "not installed (the system's ROCm is used)" in out

    def test_cpu_without_an_install_says_nothing(self):
        _, out = _run(report=_report("cpu", vendor="none"), probe=OK,
                      flavor=("pypi", "4.9.1"), marker=None)
        assert "AMD ROCm libraries" not in out
