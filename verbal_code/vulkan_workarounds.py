"""Known Vulkan driver workarounds for transcribe_cpp (MCC-234).

Some GPU and Mesa combinations need a ggml setting to transcribe correctly.
One published RX 9070 XT report got empty transcripts until
``GGML_VK_DISABLE_COOPMAT=1`` was set. :data:`WORKAROUNDS` lists such
fixes by GPU (PCI vendor and device ID) and Mesa version range.
:func:`apply` sets the matching variables before ``transcribe_cpp`` is
first imported (``tcpp_engine`` calls it right before its import, the only
import site). A variable the user already exported always wins.

The table is empty on purpose. On the reference machine (RX 9060 XT, PCI
1002:7590, gfx1200, Mesa 26.2.4) the MCC-227 spike found no workaround
needed: output was identical with and without GGML_VK_DISABLE_COOPMAT=1,
and cooperative matrices were 15% faster (docs/transcribe-cpp-vulkan-
spike.md, Parakeet answer 2 and "Settings needed on this card"). Add an
entry only with a reproduced failure, and re-run that spike's ``samples``
and ``bench`` after any Mesa upgrade, with and without the setting.

With the table empty, :func:`apply` reads nothing and runs nothing. GPU
identity comes from sysfs and the Mesa version from dpkg-query, both
injectable, and neither raises.
"""

from __future__ import annotations

import glob
import os
import re
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass, field

from verbal_code import vulkan

_PCI_ROOT = "/sys/bus/pci/devices"
_DISPLAY_CLASS = "0x03"  # PCI base class: display controller

Version = tuple[int, ...]


@dataclass(frozen=True)
class Workaround:
    """ggml settings for one GPU and Mesa range.

    ``vendor`` and ``devices`` are lower-case PCI IDs ("0x1002",
    {"0x7550"}); an empty ``devices`` matches every card of the vendor.
    ``mesa_min`` is inclusive, ``mesa_max`` exclusive; None leaves that end
    open.
    """

    vendor: str
    env: Mapping[str, str]
    reason: str
    devices: frozenset[str] = field(default_factory=frozenset)
    mesa_min: Version | None = None
    mesa_max: Version | None = None

    def matches(self, gpus: list[tuple[str, str]], mesa: Version | None) -> bool:
        if not any(vendor == self.vendor
                   and (not self.devices or device in self.devices)
                   for vendor, device in gpus):
            return False
        if self.mesa_min is None and self.mesa_max is None:
            return True
        if mesa is None:  # a range needs a known version
            return False
        if self.mesa_min is not None and mesa < self.mesa_min:
            return False
        return self.mesa_max is None or mesa < self.mesa_max


#: Empty: no supported card needs one (see the module docstring).
WORKAROUNDS: tuple[Workaround, ...] = ()


def parse_mesa(version: str | None) -> Version | None:
    """``26.2.4-1ubuntu1~26.04.1`` -> (26, 2, 4)."""
    if not version:
        return None
    match = re.match(r"(?:\d+:)?(\d+(?:\.\d+)*)", version)
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def pci_gpus(root: str = _PCI_ROOT) -> list[tuple[str, str]]:
    """(vendor, device) IDs of every display controller in sysfs."""
    gpus = []
    for path in sorted(glob.glob(os.path.join(root, "*"))):
        try:
            with open(os.path.join(path, "class")) as f:
                if not f.read().strip().startswith(_DISPLAY_CLASS):
                    continue
            with open(os.path.join(path, "vendor")) as f:
                vendor = f.read().strip().lower()
            with open(os.path.join(path, "device")) as f:
                device = f.read().strip().lower()
        except OSError:
            continue
        gpus.append((vendor, device))
    return gpus


def matching(table: tuple[Workaround, ...] | None = None,
             gpus: Callable[[], list[tuple[str, str]]] | None = None,
             mesa: Callable[[], str | None] | None = None,
             ) -> list[Workaround]:
    """The table entries for this machine. Probes nothing when the table
    is empty."""
    table = WORKAROUNDS if table is None else table
    if not table:
        return []
    found = (gpus or pci_gpus)()
    version = parse_mesa((mesa or vulkan.mesa_version)())
    return [w for w in table if w.matches(found, version)]


def plan(env: Mapping[str, str] | None = None,
         entries: list[Workaround] | None = None,
         ) -> dict[str, tuple[str, str]]:
    """Every ``GGML_*`` variable in effect once :func:`apply` has run, as
    name -> (value, where it comes from). The user's environment wins."""
    env = os.environ if env is None else env
    result = {name: (value, "your environment") for name, value in env.items()
              if name.startswith("GGML_")}
    for workaround in matching() if entries is None else entries:
        for name, value in workaround.env.items():
            if name not in result:
                result[name] = (value, f"workaround table: {workaround.reason}")
    return result


def apply(env: MutableMapping[str, str] | None = None,
          entries: list[Workaround] | None = None) -> dict[str, str]:
    """Set the matching table entries in ``env`` (os.environ), never over
    a variable already set. Returns what it set."""
    env = os.environ if env is None else env
    applied: dict[str, str] = {}
    for workaround in matching() if entries is None else entries:
        for name, value in workaround.env.items():
            if name not in env and name not in applied:
                env[name] = value
                applied[name] = value
    return applied
