"""Host RAM and per-process VRAM probes (MCC-205), driven by a fake /proc."""

from __future__ import annotations

import os
import subprocess

from verbal_code import memstats

PID = 4242
MiB = 1024 ** 2

ROLLUP = """\
00400000-7ffdb1c56000 ---p 00000000 00:00 0                              [rollup]
Rss:              288768 kB
Pss:              275211 kB
Pss_Anon:         169192 kB
"""

AMD_FDINFO = """\
pos:	0
flags:	02100002
drm-driver:	amdgpu
drm-client-id:	{client}
drm-pdev:	0000:12:00.0
drm-total-vram:	{vram} KiB
drm-resident-vram:	{vram} KiB
drm-memory-vram:	{vram} KiB
"""


def _proc(tmp_path, pid=PID, rollup=ROLLUP, status=None, fdinfo=None, cmdline=None):
    root = tmp_path / "proc"
    d = root / str(pid)
    d.mkdir(parents=True)
    if rollup is not None:
        (d / "smaps_rollup").write_text(rollup)
    if status is not None:
        (d / "status").write_text(status)
    if fdinfo is not None:
        (d / "fdinfo").mkdir()
        for name, text in fdinfo.items():
            (d / "fdinfo" / name).write_text(text)
    if cmdline is not None:
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in cmdline) + b"\0")
    return str(root)


def _no_nvidia(_name):
    return None


def _must_not_run(*args, **kwargs):
    raise AssertionError("nvidia-smi must not run")


class TestHostMemory:
    def test_reads_rss_and_pss_from_smaps_rollup(self, tmp_path):
        root = _proc(tmp_path)
        assert memstats.host_memory(PID, root) == (288768 * 1024, 275211 * 1024)

    def test_missing_rollup_falls_back_to_status_rss(self, tmp_path):
        root = _proc(tmp_path, rollup=None, status="Name:\tpython\nVmRSS:\t  1000 kB\n")
        assert memstats.host_memory(PID, root) == (1000 * 1024, None)

    def test_nothing_readable(self, tmp_path):
        root = _proc(tmp_path, rollup=None)
        assert memstats.host_memory(PID, root) == (None, None)


class TestProcessVram:
    def test_amd_duplicate_client_ids_count_once(self, tmp_path):
        root = _proc(tmp_path, fdinfo={
            "10": AMD_FDINFO.format(client=33, vram=1024),
            "11": AMD_FDINFO.format(client=33, vram=1024),  # dup'd fd
            "12": AMD_FDINFO.format(client=34, vram=2048),
            "3": "pos:\t0\nflags:\t02\n",  # not a DRM fd
        })
        vram = memstats.process_vram(PID, root, run=_must_not_run, which=_no_nvidia)
        assert vram == 3 * MiB

    def test_legacy_memory_key_only(self, tmp_path):
        text = ("drm-driver:\tamdgpu\ndrm-client-id:\t5\ndrm-pdev:\tx\n"
                "drm-memory-vram:\t8 MiB\n")
        root = _proc(tmp_path, fdinfo={"9": text})
        assert memstats.process_vram(PID, root, which=_no_nvidia) == 8 * MiB

    def test_no_gpu_clients_is_zero(self, tmp_path):
        root = _proc(tmp_path, fdinfo={"0": "pos:\t0\nflags:\t02\n"})
        assert memstats.process_vram(PID, root, which=_no_nvidia) == 0

    def test_missing_fdinfo_is_unknown(self, tmp_path):
        root = _proc(tmp_path)  # no fdinfo directory
        assert memstats.process_vram(PID, root, which=_no_nvidia) is None

    def test_nvidia_smi_output(self, tmp_path):
        root = _proc(tmp_path, fdinfo={})
        calls = []

        def run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"{PID}, 512\n999, 4000\n{PID}, 100\n", stderr="")

        vram = memstats.process_vram(PID, root, run=run,
                                     which=lambda n: "/usr/bin/" + n)
        assert vram == 612 * MiB
        assert calls[0][1]["timeout"] <= 5

    def test_nvidia_smi_not_listing_the_process_is_zero(self, tmp_path):
        root = _proc(tmp_path, fdinfo={})

        def run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout="999, 4000\n", stderr="")

        assert memstats.process_vram(PID, root, run=run, which=lambda n: n) == 0

    def test_nvidia_tool_missing_with_unmeasurable_drm_client(self, tmp_path):
        text = "drm-driver:\tnvidia-drm\ndrm-client-id:\t1\n"
        root = _proc(tmp_path, fdinfo={"5": text})
        assert memstats.process_vram(PID, root, which=_no_nvidia) is None

    def test_nvidia_smi_failing_or_timing_out_is_unknown(self, tmp_path):
        root = _proc(tmp_path)  # no fdinfo either

        def fail(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 9, stdout="", stderr="NVML")

        def hang(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, 5)

        for run in (fail, hang):
            assert memstats.process_vram(PID, root, run=run, which=lambda n: n) is None


class TestSnapshot:
    def test_combines_host_and_vram(self, tmp_path):
        root = _proc(tmp_path, fdinfo={"10": AMD_FDINFO.format(client=1, vram=2048)})
        snap = memstats.snapshot(PID, root, which=_no_nvidia)
        assert snap.pss == 275211 * 1024 and snap.vram == 2 * MiB
        assert snap.describe() == "pss=269 MiB rss=282 MiB vram=2 MiB"

    def test_unknown_process_is_all_unknown(self, tmp_path):
        snap = memstats.snapshot(1, str(tmp_path), which=_no_nvidia)
        assert snap == memstats.MemorySnapshot()
        assert snap.describe() == "pss=unknown rss=unknown vram=unknown"

    def test_own_process_has_host_memory(self):
        snap = memstats.snapshot(which=_no_nvidia)
        assert snap.rss and snap.rss > 0


class TestFindApp:
    def test_cmdline_rules(self):
        py = "/home/u/.local/share/verbal-code/venv/bin/python"
        assert memstats.is_app_cmdline([py, "-m", "verbal_code"])
        assert memstats.is_app_cmdline([py, "-m", "verbal_code", "-c", "x.yaml"])
        assert memstats.is_app_cmdline([py, "-m", "verbal_code", "--config=x"])
        assert memstats.is_app_cmdline([py, "/venv/bin/verbal-code"])
        assert not memstats.is_app_cmdline([py, "-m", "verbal_code", "--doctor"])
        assert not memstats.is_app_cmdline([py, "-m", "verbal_code", "--test-audio"])
        assert not memstats.is_app_cmdline([py, "-m", "pytest"])
        assert not memstats.is_app_cmdline(["bash", "verbal-code"])
        assert not memstats.is_app_cmdline([])

    def test_finds_own_users_app_and_skips_diagnostics(self, tmp_path):
        py = "/venv/bin/python3"
        root = _proc(tmp_path, pid=10, cmdline=[py, "-m", "verbal_code"])
        _proc(tmp_path, pid=11, cmdline=[py, "-m", "verbal_code", "--doctor"])
        _proc(tmp_path, pid=12, cmdline=["bash"])
        (tmp_path / "proc" / "self").mkdir()
        uid = os.getuid()
        assert memstats.find_app_pids(root, uid=uid, exclude=11) == [10]
        assert memstats.find_app_pids(root, uid=uid, exclude=10) == []
        assert memstats.find_app_pids(root, uid=uid + 1, exclude=0) == []

    def test_missing_proc_is_empty(self, tmp_path):
        assert memstats.find_app_pids(str(tmp_path / "nope")) == []


class TestTrimHeap:
    def test_returns_a_bool_and_never_raises(self):
        assert isinstance(memstats.trim_heap(), bool)

    def test_missing_libc_is_false(self, monkeypatch):
        import ctypes

        def no_libc(name):
            raise OSError(name)

        monkeypatch.setattr(ctypes, "CDLL", no_libc)
        assert memstats.trim_heap() is False


class TestPinMmapThreshold:
    def test_runs_without_error(self):
        assert isinstance(memstats.pin_mmap_threshold(env={}), bool)

    def test_exported_value_wins(self):
        assert memstats.pin_mmap_threshold(env={"MALLOC_MMAP_THRESHOLD_": "1"}) is False

    def test_missing_libc_is_false(self, monkeypatch):
        import ctypes

        def no_libc(name):
            raise OSError(name)

        monkeypatch.setattr(ctypes, "CDLL", no_libc)
        assert memstats.pin_mmap_threshold(env={}) is False
