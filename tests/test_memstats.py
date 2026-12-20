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


# --- CPU and GPU time (MCC-224) ---------------------------------------------

# /proc/<pid>/stat with a command name that holds a space and a ')':
# utime = 250 ticks, stime = 50 ticks.
STAT = ("4242 (python3 (x) y) S 1 4242 4242 0 -1 4194304 1000 0 0 0 "
        "250 50 0 0 20 0 12 0 100 1000000 5000 18446744073709551615\n")

ENGINE_FDINFO = """\
drm-driver:	amdgpu
drm-client-id:	{client}
drm-pdev:	0000:12:00.0
drm-resident-vram:	1024 KiB
drm-engine-gfx:	{gfx} ns
drm-engine-compute:	{compute} ns
"""


def _sys(tmp_path, kfd_pids=(), busy=None, pdev="0000:12:00.0"):
    root = tmp_path / "sys"
    for pid in kfd_pids:
        (root / "class" / "kfd" / "kfd" / "proc" / str(pid)).mkdir(parents=True,
                                                                exist_ok=True)
    dev = root / "bus" / "pci" / "devices" / pdev
    dev.mkdir(parents=True, exist_ok=True)
    if busy is not None:
        (dev / "gpu_busy_percent").write_text(busy)
    return str(root)


class TestCpuSeconds:
    def test_user_plus_system_ticks(self, tmp_path):
        root = _proc(tmp_path)
        (tmp_path / "proc" / str(PID) / "stat").write_text(STAT)
        assert memstats.cpu_seconds(PID, root, clock_ticks=100) == 3.0

    def test_unreadable_or_short_stat_is_unknown(self, tmp_path):
        root = _proc(tmp_path)
        assert memstats.cpu_seconds(PID, root) is None
        (tmp_path / "proc" / str(PID) / "stat").write_text("4242 (py) S 1 2\n")
        assert memstats.cpu_seconds(PID, root) is None

    def test_own_process_is_readable(self):
        assert memstats.cpu_seconds() >= 0


class TestGpuEngineTime:
    def test_cpu_only_process_is_zero(self, tmp_path):
        root = _proc(tmp_path, fdinfo={"0": "pos:\t0\nflags:\t02\n"})
        assert memstats.gpu_engine_ns(PID, root, _sys(tmp_path)) == 0

    def test_gfx_and_compute_summed_once_per_client(self, tmp_path):
        root = _proc(tmp_path, fdinfo={
            "10": ENGINE_FDINFO.format(client=7, gfx=1000, compute=500),
            "11": ENGINE_FDINFO.format(client=7, gfx=1000, compute=500),  # dup
            "12": ENGINE_FDINFO.format(client=8, gfx=20, compute=0),
        })
        assert memstats.gpu_engine_ns(PID, root, _sys(tmp_path)) == 1520

    def test_client_that_never_submitted_is_zero(self, tmp_path):
        # amdgpu prints an engine line only once that engine has been used.
        root = _proc(tmp_path, fdinfo={"9": AMD_FDINFO.format(client=3, vram=64)})
        assert memstats.gpu_engine_ns(PID, root, _sys(tmp_path)) == 0

    def test_rocm_process_is_unknown(self, tmp_path):
        # HIP's work goes through /dev/kfd, which fdinfo doesn't count.
        root = _proc(tmp_path, fdinfo={"9": AMD_FDINFO.format(client=3, vram=64)})
        sys_root = _sys(tmp_path, kfd_pids=[PID])
        assert memstats.uses_kfd(PID, sys_root)
        assert memstats.gpu_engine_ns(PID, root, sys_root) is None

    def test_unreadable_fdinfo_or_bad_counter_is_unknown(self, tmp_path):
        assert memstats.gpu_engine_ns(PID, _proc(tmp_path), _sys(tmp_path)) is None
        bad = ENGINE_FDINFO.format(client=1, gfx="lots", compute=0)
        root = _proc(tmp_path / "b", fdinfo={"9": bad})
        assert memstats.gpu_engine_ns(PID, root, _sys(tmp_path)) is None

    def test_gpu_devices(self, tmp_path):
        other = AMD_FDINFO.format(client=4, vram=1).replace("0000:12:00.0",
                                                           "0000:05:00.0")
        root = _proc(tmp_path, fdinfo={
            "9": AMD_FDINFO.format(client=3, vram=1),
            "10": AMD_FDINFO.format(client=3, vram=1),
            "11": other,
        })
        assert sorted(memstats.gpu_devices(PID, root)) == ["0000:05:00.0",
                                                           "0000:12:00.0"]
        assert memstats.gpu_devices(PID, str(tmp_path / "none")) == []


class TestDeviceBusy:
    def test_reads_gpu_busy_percent(self, tmp_path):
        assert memstats.device_busy_percent("0000:12:00.0",
                                            _sys(tmp_path, busy="37\n")) == 37

    def test_missing_or_garbage_is_unknown(self, tmp_path):
        assert memstats.device_busy_percent("0000:12:00.0", _sys(tmp_path)) is None
        sys_root = _sys(tmp_path / "g", busy="n/a")
        assert memstats.device_busy_percent("0000:12:00.0", sys_root) is None
        sys_root = _sys(tmp_path / "h", busy="250")
        assert memstats.device_busy_percent("0000:12:00.0", sys_root) is None


class TestProcessTree:
    """The benchmark counts a row's worker process with it (MCC-235)."""

    def test_finds_children_and_grandchildren(self):
        import subprocess
        import sys

        from verbal_code import memstats

        child = subprocess.Popen(
            [sys.executable, "-c",
             "import subprocess, sys, time; "
             "p = subprocess.Popen(['sleep', '30']); print(p.pid, flush=True); "
             "time.sleep(30)"],
            stdout=subprocess.PIPE, text=True)
        try:
            grandchild = int(child.stdout.readline())
            found = memstats.descendants()
            assert child.pid in found and grandchild in found
            assert memstats.tree_cpu_seconds() >= memstats.cpu_seconds()
        finally:
            child.kill()
            child.wait()
            child.stdout.close()
            subprocess.run(["kill", str(grandchild)], check=False)

    def test_tree_snapshot_sums_known_values(self, monkeypatch):
        from verbal_code import memstats

        snaps = {1: memstats.MemorySnapshot(rss=10, pss=8, vram=None),
                 2: memstats.MemorySnapshot(rss=5, pss=4, vram=700)}
        monkeypatch.setattr(memstats, "descendants", lambda pid, root: [2])
        monkeypatch.setattr(memstats, "snapshot",
                            lambda pid, root, **kw: snaps[pid])
        tree = memstats.tree_snapshot(1)
        assert (tree.rss, tree.pss, tree.vram) == (15, 12, 700)


class TestWorkers:
    """The speech worker (MCC-235) is found and reported apart (MCC-240)."""

    WORKER = ["/venv/bin/python", "-m", "verbal_code.tcpp_worker",
              "--parent", str(PID), "--log-level", "20"]

    def _tree(self, tmp_path):
        from verbal_code import memstats  # noqa: F401

        root = _proc(tmp_path, cmdline=["/venv/bin/python", "-m", "verbal_code"])
        worker = tmp_path / "proc" / "5151"
        worker.mkdir()
        (worker / "cmdline").write_bytes(
            b"\0".join(a.encode() for a in self.WORKER) + b"\0")
        (worker / "smaps_rollup").write_text(ROLLUP)
        other = tmp_path / "proc" / "6161"  # another app's worker
        other.mkdir()
        (other / "cmdline").write_bytes(b"\0".join(
            a.encode() for a in [*self.WORKER[:4], "999"]) + b"\0")
        return root

    def test_worker_parent(self):
        from verbal_code import memstats

        assert memstats.worker_parent(self.WORKER) == PID
        assert memstats.worker_parent(["/venv/bin/python", "-m", "verbal_code"]) is None
        assert memstats.worker_parent(self.WORKER[:4]) is None
        assert not memstats.is_app_cmdline(self.WORKER)

    def test_finds_only_this_apps_workers(self, tmp_path):
        from verbal_code import memstats

        root = self._tree(tmp_path)
        assert memstats.find_worker_pids(PID, root, uid=os.getuid()) == [5151]
        assert memstats.find_app_pids(root, uid=os.getuid(), exclude=1) == [PID]

    def test_describe(self, tmp_path):
        from verbal_code import memstats

        root = self._tree(tmp_path)
        assert memstats.describe_workers([], root) == "worker none"
        text = memstats.describe_workers([5151], root)
        assert text.startswith("worker pid 5151 pss=") and "vram=" in text
