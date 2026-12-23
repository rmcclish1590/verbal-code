"""Choosing and detecting the Vulkan device (MCC-232). All fakes: no child
process, no dpkg, no stamp of the host's."""

from __future__ import annotations

import io
import json
import subprocess
import types

from verbal_code import doctor, vulkan
from verbal_code.vulkan import VulkanDevice, VulkanReport

RX = VulkanDevice("vulkan", "gpu", "AMD Radeon RX 9060 XT (RADV GFX1200)",
                  "0000:12:00.0", "00000000-1200-0000-0000-000000000000",
                  17 << 30, 13 << 30)
IGPU = VulkanDevice("vulkan", "igpu", "AMD Radeon Graphics (RADV RENOIR)",
                    "0000:30:00.0", "00000000-3000-0000-0000-000000000000",
                    2 << 30, 1 << 30)
LLVMPIPE = VulkanDevice("vulkan", "cpu", "llvmpipe (LLVM 20.1.2, 256 bits)",
                        None, "6c6c766d-7069-7065-5555-494400000000", 16 << 30)
LLVMPIPE_AS_GPU = VulkanDevice("vulkan", "gpu", "llvmpipe (LLVM 20.1.2)", None,
                               "6c6c766d", 64 << 30)
CPU = VulkanDevice("cpu", "cpu", "AMD Ryzen 5 5600G", None, None, 16 << 30)


def _proc(stdout="", returncode=0, stderr=""):
    return types.SimpleNamespace(stdout=stdout, stderr=stderr,
                                 returncode=returncode)


class TestChoose:
    def test_discrete_before_integrated_whatever_the_order(self):
        assert vulkan.choose([IGPU, RX]) is RX
        assert vulkan.choose([RX, IGPU]) is RX

    def test_never_a_cpu_device_or_a_software_renderer(self):
        assert vulkan.choose([LLVMPIPE, CPU]) is None
        assert vulkan.choose([LLVMPIPE_AS_GPU, IGPU]) is IGPU
        assert vulkan.choose([LLVMPIPE_AS_GPU]) is None

    def test_integrated_when_it_is_the_only_gpu(self):
        assert vulkan.choose([CPU, LLVMPIPE, IGPU]) is IGPU

    def test_the_recorded_uuid_wins(self):
        assert vulkan.choose([RX, IGPU], IGPU.device_uuid) is IGPU
        assert vulkan.choose([RX], IGPU.device_uuid) is None


class TestDetect:
    def test_parses_the_child_listing(self):
        seen = {}

        def run(cmd, **kwargs):
            seen.update(cmd=cmd, **kwargs)
            items = [vars(d) for d in (RX, CPU)]
            return _proc(json.dumps(items))

        report = vulkan.detect(run=run, python="/venv/python")
        assert seen["cmd"] == ["/venv/python", "-m", "verbal_code.tcpp_engine",
                               "--list-devices"]
        assert seen["timeout"] == vulkan.DETECT_TIMEOUT_S
        assert report.devices == [RX, CPU] and report.chosen == RX
        assert vulkan.machine_field(report, []) == (
            "vulkan_device=00000000-1200-0000-0000-000000000000")

    def test_never_raises(self):
        def timeout(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, 15)

        def missing(cmd, **kwargs):
            raise FileNotFoundError("python")

        for run, why in ((timeout, "timed out"), (missing, "failed"),
                         (lambda c, **k: _proc("not json"), "unreadable"),
                         (lambda c, **k: _proc(returncode=1,
                                               stderr="ImportError: x"),
                          "ImportError: x")):
            report = vulkan.detect(run=run)
            assert report.devices == [] and why in report.error
            assert vulkan.machine_field(report, []) == "vulkan_device=unknown"


    def test_none_only_when_there_is_no_gpu(self):
        """The app then runs on the CPU for good, so doubt isn't "none"."""
        nothing = VulkanReport([LLVMPIPE])
        assert vulkan.machine_field(nothing, []) == "vulkan_device=none"
        assert vulkan.machine_field(nothing, ["libvulkan1"]) == \
            "vulkan_device=unknown"


class TestPackagesAndMesa:
    def _dpkg(self, installed):
        def run(cmd, **kwargs):
            if cmd[1] == "--version":
                return _proc("Debian dpkg-query 1.22")
            package, fmt = cmd[-1], cmd[-2]
            if package not in installed:
                return _proc(returncode=1)
            return _proc("install ok installed\n" if fmt == "${Status}\n"
                         else installed[package])
        return run

    def test_mesa_version(self):
        run = self._dpkg({"mesa-vulkan-drivers": "26.2.4-1ubuntu1"})
        assert vulkan.mesa_version(run) == "26.2.4-1ubuntu1"
        assert vulkan.mesa_version(self._dpkg({})) is None

    def test_missing_packages_and_hint(self):
        run = self._dpkg({"libvulkan1": "1.4"})
        assert vulkan.missing_packages(run) == ["mesa-vulkan-drivers"]
        assert vulkan.install_hint(["mesa-vulkan-drivers"]).endswith(
            "sudo apt install mesa-vulkan-drivers")

    def test_multiarch_lists_each_architecture_on_its_own_line(self):
        # libvulkan1 and mesa-vulkan-drivers installed for amd64 and i386.
        def run(cmd, **kwargs):
            if cmd[1] == "--version":
                return _proc("Debian dpkg-query 1.22")
            assert cmd[-2].endswith("\n")
            if cmd[-2].startswith("${Status}"):
                return _proc("install ok installed\ninstall ok installed\n")
            return _proc("26.2.4-1ubuntu1\n26.2.4-1ubuntu1\n")

        assert vulkan.missing_packages(run) == []
        assert vulkan.mesa_version(run) == "26.2.4-1ubuntu1"

    def test_no_dpkg_means_nothing_known_missing(self):
        def run(cmd, **kwargs):
            raise FileNotFoundError("dpkg-query")

        assert vulkan.missing_packages(run) == []


class TestStamp:
    def test_reads_the_recorded_uuid(self, tmp_path):
        stamp = tmp_path / "installed-version"
        stamp.write_text("version=0.1.0\nrepo=/x\n"
                         "vulkan_device=00000000-1200-0000-0000-000000000000\n")
        assert vulkan.stamp_device(str(stamp)) == RX.device_uuid
        stamp.write_text("version=0.1.0\nvulkan_device=none\n")
        assert vulkan.stamp_device(str(stamp)) is None
        assert vulkan.stamp_device(str(tmp_path / "missing")) is None


class TestDoctor:
    def _section(self, report, run=None) -> str:
        out = io.StringIO()
        doctor._print_vulkan(
            lambda label, value: print(f"  {label:<26}{value}", file=out),
            out, report, run)
        return out.getvalue()

    def test_names_the_device_in_use_and_mesa(self):
        def run(cmd, **kwargs):
            if cmd[1] == "--version":
                return _proc("dpkg")
            fmt = cmd[-2]
            return _proc("install ok installed\n" if fmt == "${Status}\n"
                         else "26.2.4-1ubuntu1")

        with open(vulkan.STAMP_FILE, "w") as f:
            f.write(f"vulkan_device={RX.device_uuid}\n")
        text = self._section(VulkanReport([RX, LLVMPIPE, CPU]), run)
        in_use = next(ln for ln in text.splitlines() if "Device in use" in ln)
        assert ("AMD Radeon RX 9060 XT (RADV GFX1200), UUID 00000000-1200-0000-"
                "0000-000000000000, PCI 0000:12:00.0") in in_use
        assert "26.2.4-1ubuntu1" in text
        assert "llvmpipe" in text and "never used" in text
        assert "Fix" not in text

    def test_recorded_device_gone(self):
        with open(vulkan.STAMP_FILE, "w") as f:
            f.write("vulkan_device=00000000-0300-0000-0000-000000000000\n")
        text = self._section(VulkanReport([IGPU]))
        assert ("Vulkan device 00000000-0300-0000-0000-000000000000 not found"
                in text)

    def test_detection_error_and_missing_packages(self):
        def run(cmd, **kwargs):
            if cmd[1] == "--version":
                return _proc("dpkg")
            return _proc(returncode=1)

        text = self._section(VulkanReport(error="device listing timed out "
                                                "after 15 s"), run)
        assert "timed out" in text and "none: no Vulkan GPU" in text
        assert "sudo apt install libvulkan1 mesa-vulkan-drivers" in text
