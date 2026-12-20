"""Vulkan driver workarounds (MCC-234): a fake table, fake sysfs, fake Mesa."""

from __future__ import annotations

import io

from verbal_code import doctor, vulkan_workarounds
from verbal_code.vulkan import VulkanDevice, VulkanReport
from verbal_code.vulkan_workarounds import Workaround

RX_9060_XT = ("0x1002", "0x7590")  # the reference card, gfx1200
RX_9070_XT = ("0x1002", "0x7550")

COOPMAT = Workaround(
    vendor="0x1002", devices=frozenset({"0x7550"}),
    mesa_min=(25, 0), mesa_max=(26, 0),
    env={"GGML_VK_DISABLE_COOPMAT": "1"},
    reason="RX 9070 XT on Mesa 25.x returns empty text")


def _matching(gpus, mesa, table=(COOPMAT,)):
    return vulkan_workarounds.matching(table, gpus=lambda: gpus,
                                       mesa=lambda: mesa)


class TestTable:
    def test_empty_for_the_reference_card(self):
        assert vulkan_workarounds.WORKAROUNDS == ()
        assert vulkan_workarounds.matching(
            gpus=lambda: [RX_9060_XT], mesa=lambda: "26.2.4-1ubuntu1") == []

    def test_an_empty_table_probes_nothing(self):
        def boom():
            raise AssertionError("probed")

        assert vulkan_workarounds.matching((), gpus=boom, mesa=boom) == []

    def test_matching_entry(self):
        assert _matching([RX_9070_XT], "25.2.8-0ubuntu1") == [COOPMAT]

    def test_other_card_or_mesa_outside_the_range(self):
        assert _matching([RX_9060_XT], "25.2.8") == []
        assert _matching([RX_9070_XT], "26.2.4") == []  # max is exclusive
        assert _matching([RX_9070_XT], "24.3.0") == []
        assert _matching([RX_9070_XT], None) == []  # range needs a version

    def test_vendor_wide_entry_without_a_range(self):
        anything_amd = Workaround(vendor="0x1002", env={"GGML_X": "1"},
                                  reason="test")
        assert _matching([RX_9060_XT], None, (anything_amd,)) == [anything_amd]

    def test_parse_mesa(self):
        assert vulkan_workarounds.parse_mesa("26.2.4-1ubuntu1~26.04.1") == (26, 2, 4)
        assert vulkan_workarounds.parse_mesa("1:25.0.7-0ubuntu0.24.04.2") == (25, 0, 7)
        assert vulkan_workarounds.parse_mesa(None) is None
        assert vulkan_workarounds.parse_mesa("unknown") is None


class TestApply:
    def test_sets_the_matching_variables(self):
        env: dict[str, str] = {}
        applied = vulkan_workarounds.apply(env, [COOPMAT])
        assert env == applied == {"GGML_VK_DISABLE_COOPMAT": "1"}

    def test_the_users_value_wins(self):
        env = {"GGML_VK_DISABLE_COOPMAT": "0"}
        assert vulkan_workarounds.apply(env, [COOPMAT]) == {}
        assert env == {"GGML_VK_DISABLE_COOPMAT": "0"}

    def test_plan_says_where_each_value_comes_from(self):
        plan = vulkan_workarounds.plan(
            {"GGML_VK_VISIBLE_DEVICES": "0", "HOME": "/h"}, [COOPMAT])
        assert plan == {
            "GGML_VK_VISIBLE_DEVICES": ("0", "your environment"),
            "GGML_VK_DISABLE_COOPMAT": ("1", "workaround table: RX 9070 XT on "
                                             "Mesa 25.x returns empty text"),
        }
        plan = vulkan_workarounds.plan({"GGML_VK_DISABLE_COOPMAT": "0"}, [COOPMAT])
        assert plan == {"GGML_VK_DISABLE_COOPMAT": ("0", "your environment")}

    def test_applied_before_the_library_is_imported(self, monkeypatch):
        """tcpp_engine applies the table before `import transcribe_cpp`:
        the fake library reads the variable while it is being imported."""
        import importlib.machinery
        import os
        import sys
        import types

        import verbal_code

        seen = {}

        class Loader:
            def create_module(self, spec):
                seen["at_import"] = os.environ.get("GGML_VK_DISABLE_COOPMAT")
                module = types.ModuleType("transcribe_cpp")
                module.set_log_callback = lambda handler: None
                return module

            def exec_module(self, module):
                pass

        class Finder:
            def find_spec(self, name, path=None, target=None):
                if name == "transcribe_cpp":
                    return importlib.machinery.ModuleSpec(name, Loader())
                return None

        monkeypatch.setattr(vulkan_workarounds, "WORKAROUNDS", (COOPMAT,))
        monkeypatch.setattr(vulkan_workarounds, "pci_gpus", lambda: [RX_9070_XT])
        monkeypatch.setattr(vulkan_workarounds.vulkan, "mesa_version",
                            lambda run=None: "25.1.0")
        monkeypatch.setenv("GGML_VK_DISABLE_COOPMAT", "placeholder")
        monkeypatch.delenv("GGML_VK_DISABLE_COOPMAT")  # restored after the test
        monkeypatch.delitem(sys.modules, "transcribe_cpp", raising=False)
        monkeypatch.delitem(sys.modules, "verbal_code.tcpp_engine", raising=False)
        monkeypatch.delattr(verbal_code, "tcpp_engine", raising=False)
        monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
        import verbal_code.tcpp_engine  # noqa: F401

        assert seen["at_import"] == "1"


class TestSysfs:
    def test_lists_display_controllers_only(self, tmp_path):
        for slot, cls, vendor, device in (
                ("0000:12:00.0", "0x030000", "0x1002", "0x7590"),
                ("0000:12:00.1", "0x040300", "0x1002", "0xab40"),  # HDMI audio
                ("0000:30:00.0", "0x038000", "0x1002", "0x1638")):
            d = tmp_path / slot
            d.mkdir()
            (d / "class").write_text(cls + "\n")
            (d / "vendor").write_text(vendor + "\n")
            (d / "device").write_text(device + "\n")
        assert vulkan_workarounds.pci_gpus(str(tmp_path)) == [
            ("0x1002", "0x7590"), ("0x1002", "0x1638")]


class TestDoctor:
    def _section(self, env, workarounds) -> str:
        out = io.StringIO()
        rx = VulkanDevice("vulkan", "gpu", "AMD Radeon RX 9060 XT (RADV GFX1200)",
                          "0000:12:00.0", "u")
        doctor._print_vulkan(
            lambda label, value: print(f"  {label:<26}{value}", file=out),
            out, VulkanReport([rx]), None, env, workarounds)
        return out.getvalue()

    def test_every_ggml_variable_with_its_source(self):
        text = self._section({"GGML_VK_VISIBLE_DEVICES": "0"}, [COOPMAT])
        assert "GGML_VK_VISIBLE_DEVICES   0 (from your environment)" in text
        assert ("GGML_VK_DISABLE_COOPMAT   1 (from workaround table: RX 9070 XT"
                in text)
        assert "not a conformant" in text

    def test_no_mmap_is_warned_about(self):
        text = self._section({"TRANSCRIBE_NO_MMAP": "1"}, [])
        assert "Warning" in text and "TRANSCRIBE_NO_MMAP=1 is set" in text
        assert "Warning" not in self._section({"TRANSCRIBE_NO_MMAP": "0"}, [])

    def test_none_needed(self):
        text = self._section({}, [])
        assert "none (no workaround needed" in text
