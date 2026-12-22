"""Which keys are really held down on X11 (MCC-256).

Live typing types while the hotkey is held. xdotool's simulated keys reach
the hotkey listener like real ones, so typing a space or releasing Super for
a moment looked like letting go of the hotkey and ended the dictation. The X
server keeps each keyboard's own state, and simulated keys belong to a
keyboard of their own ("Virtual core XTEST keyboard"), so asking the others
tells what the user's fingers do.

python-xlib has no QueryDeviceState request (XInput 1), so it is defined
here. libXi isn't used: Xlib ends the whole program on an X error, such as a
keyboard unplugged at the wrong moment.
"""

from __future__ import annotations

import logging

from Xlib import XK, X, display
from Xlib.ext import xinput, xtest
from Xlib.protocol import rq

logger = logging.getLogger("verbal_code")

_XTEST_KEYBOARD = "XTEST"
_KEY_CLASS = 0

_MODIFIER_KEYSYMS = {
    "ctrl": ("Control_L", "Control_R"),
    "alt": ("Alt_L", "Alt_R"),
    "shift": ("Shift_L", "Shift_R"),
    "super": ("Super_L", "Super_R"),
    "meta": ("Super_L", "Super_R"),
}
_KEY_KEYSYMS = {
    "space": "space", "tab": "Tab", "enter": "Return",
    "backspace": "BackSpace", "esc": "Escape", "escape": "Escape",
}


class _QueryDeviceState(rq.ReplyRequest):
    _request = rq.Struct(
        rq.Card8("opcode"), rq.Opcode(30), rq.RequestLength(),
        rq.Card8("deviceid"), rq.Pad(3),
    )
    _reply = rq.Struct(
        rq.ReplyCode(), rq.Pad(1), rq.Card16("sequence_number"),
        rq.ReplyLength(), rq.Card8("num_classes"), rq.Pad(23),
        rq.List("data", rq.Card8Obj),
    )


def parse_keys(data: list[int], num_classes: int) -> set[int]:
    """The keycodes marked down in a QueryDeviceState reply."""
    held: set[int] = set()
    at = 0
    for _ in range(num_classes):
        if at + 2 > len(data) or data[at + 1] == 0:
            break
        kind, length = data[at], data[at + 1]
        if kind == _KEY_CLASS:
            for i, byte in enumerate(data[at + 4:at + min(length, 36)]):
                held.update(8 * i + bit for bit in range(8) if byte >> bit & 1)
        at += length
    return held


class PhysicalKeyboard:
    """The user's own keyboards. Raises on creation when the X server can't
    tell them apart from simulated keys."""

    def __init__(self, combo: list[str]):
        self._display = display.Display()
        try:
            self._opcode = self._display.display.get_extension_major(
                xinput.extname)
            #: For each key of the combo, the keycodes that count as it.
            self._combo = [self._keycodes(name) for name in combo]
            if not all(self._combo):
                raise RuntimeError("a hotkey key isn't on this keyboard layout")
            self._devices = self._find_devices()
            if not self._devices:
                raise RuntimeError("no keyboard found")
            self._watched = list(self._devices)
            self.combo_held()  # raises now rather than while dictating
        except BaseException:
            self._display.close()
            raise

    def _keycodes(self, name: str) -> set[int]:
        names = _MODIFIER_KEYSYMS.get(name) or (_KEY_KEYSYMS.get(name, name),)
        codes: set[int] = set()
        for keysym_name in names:
            keysym = XK.string_to_keysym(keysym_name)
            if keysym == X.NoSymbol and len(name) == 1:
                keysym = ord(name)
            codes.update(code for code, _ in
                         self._display.keysym_to_keycodes(keysym))
        return codes

    def _find_devices(self) -> list[int]:
        reply = self._display.xinput_query_device(xinput.AllDevices)
        return [d.deviceid for d in reply.devices
                if d.use in (xinput.SlaveKeyboard, xinput.FloatingSlave)
                and _XTEST_KEYBOARD not in str(d.name)]

    def held(self, devices: list[int] | None = None) -> set[int]:
        """The keycodes held on any real keyboard (or on ``devices``)."""
        keys: set[int] = set()
        for device in list(self._devices if devices is None else devices):
            try:
                reply = _QueryDeviceState(display=self._display.display,
                                          opcode=self._opcode, deviceid=device)
            except Exception:  # noqa: BLE001 — unplugged: its keys are up
                self._devices.remove(device)
                continue
            down = parse_keys(reply.data, reply.num_classes)
            if down and device not in self._watched:
                self._watched.append(device)
            keys |= down
        if not self._devices:
            raise RuntimeError("every keyboard is gone")
        return keys

    def combo_held(self) -> bool:
        """The whole hotkey is down. While it is, only the keyboards it is
        held on are asked, which keeps polling cheap."""
        watched = [d for d in self._watched if d in self._devices]
        if watched and self._covers(self.held(watched)):
            return True
        self._watched = []
        return self._covers(self.held())

    def _covers(self, held: set[int]) -> bool:
        return all(codes & held for codes in self._combo)

    def release_for_typing(self) -> None:
        """Release, for the applications only, every key the user holds, so
        typed letters aren't shortcuts. xdotool's --clearmodifiers would do
        it too, but it presses the keys again afterwards, and they stay
        stuck when the user lets go meanwhile. Super goes last: released
        alone it would open the desktop's menu."""
        held = self.held()
        supers = set().union(*(self._keycodes(n) for n in ("super",)))
        for code in sorted(held, key=lambda c: c in supers):
            xtest.fake_input(self._display, X.KeyRelease, code)
        self._display.sync()

    def close(self) -> None:
        self._display.close()
