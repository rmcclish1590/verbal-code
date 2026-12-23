import threading
import time

from pynput.keyboard import Key, KeyCode

from verbal_code.hotkeys import _SPECIAL_KEY_MAP, HotkeyListener, _normalize_key


class TestNormalizeKey:
    def test_key_enum_returns_itself(self):
        assert _normalize_key(Key.space) is Key.space

    def test_keycode_with_char(self):
        assert _normalize_key(KeyCode.from_char("A")) == "a"

    def test_keycode_lowercase(self):
        assert _normalize_key(KeyCode.from_char("d")) == "d"

    def test_none_returns_none(self):
        assert _normalize_key(None) is None

    def test_modifier_key_returns_itself(self):
        assert _normalize_key(Key.ctrl_l) is Key.ctrl_l

    def test_control_char_falls_back_to_vk(self):
        # With Ctrl held, pynput reports 'd' as '\x04'; vk must win.
        assert _normalize_key(KeyCode(char="\x04", vk=100)) == "d"


class TestSpecialKeyMap:
    def test_space_maps_to_key_space(self):
        assert _SPECIAL_KEY_MAP["space"] is Key.space

    def test_tab_maps_to_key_tab(self):
        assert _SPECIAL_KEY_MAP["tab"] is Key.tab

    def test_escape_and_esc_both_map(self):
        assert _SPECIAL_KEY_MAP["esc"] is Key.esc
        assert _SPECIAL_KEY_MAP["escape"] is Key.esc


class _Callback:
    """Records invocations; hotkey callbacks run on daemon threads."""

    def __init__(self):
        self.event = threading.Event()

    def __call__(self):
        self.event.set()

    def fired(self) -> bool:
        return self.event.wait(timeout=2.0)


def _make_listener(modifiers, key):
    activate, deactivate = _Callback(), _Callback()
    listener = HotkeyListener(
        modifiers=modifiers,
        key=key,
        on_activate=activate,
        on_deactivate=deactivate,
    )
    return listener, activate, deactivate


class TestModifierOnlyCombo:
    def test_activates_on_all_modifiers_held(self):
        listener, activate, _ = _make_listener(["alt", "ctrl"], "super")
        listener._on_press(Key.alt_l)
        listener._on_press(Key.ctrl_l)
        assert not listener.is_active
        listener._on_press(Key.cmd_l)
        assert activate.fired()
        assert listener.is_active

    def test_deactivates_on_any_release(self):
        listener, activate, deactivate = _make_listener(["alt", "ctrl"], "super")
        listener._on_press(Key.alt_l)
        listener._on_press(Key.ctrl_l)
        listener._on_press(Key.cmd_l)
        assert activate.fired()
        listener._on_release(Key.ctrl_l)
        assert deactivate.fired()
        assert not listener.is_active

    def test_trigger_modifier_release_deactivates(self):
        listener, activate, deactivate = _make_listener(["alt", "ctrl"], "super")
        listener._on_press(Key.ctrl_l)
        listener._on_press(Key.alt_l)
        listener._on_press(Key.cmd_r)  # right-hand variant works too
        assert activate.fired()
        listener._on_release(Key.cmd_r)
        assert deactivate.fired()

    def test_normal_key_trigger_still_works(self):
        listener, activate, _ = _make_listener(["super", "alt"], "space")
        listener._on_press(Key.cmd_l)
        listener._on_press(Key.alt_l)
        listener._on_press(Key.space)
        assert activate.fired()


class _FakeKeyboard:
    """The user's real keyboard, as x11_keyboard reads it."""

    made: list = []

    def __init__(self, combo):
        self.combo, self.down = combo, True
        self.released = 0
        self.closed = False
        _FakeKeyboard.made.append(self)

    def combo_held(self):
        return self.down

    def release_for_typing(self):
        self.released += 1

    def close(self):
        self.closed = True


class TestTypingWhileTheHotkeyIsHeld:
    """MCC-256: xdotool's simulated keys reach the listener like real ones,
    so live typing ended the recording at its first word."""

    def _held(self, monkeypatch):
        from verbal_code import x11_keyboard

        monkeypatch.setattr(_FakeKeyboard, "made", [])
        monkeypatch.setattr(x11_keyboard, "PhysicalKeyboard", _FakeKeyboard)
        listener, activate, deactivate = _make_listener(["super", "alt"], "space")
        for key in (Key.cmd_l, Key.alt_l, Key.space):
            listener._on_press(key)
        assert activate.fired()
        return listener, activate, deactivate

    @staticmethod
    def _wait(condition):
        deadline = time.monotonic() + 3
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert condition()

    def test_simulated_keys_neither_end_nor_start_a_dictation(self, monkeypatch):
        listener, activate, deactivate = self._held(monkeypatch)
        assert listener.before_typing()
        [keyboard] = _FakeKeyboard.made
        assert keyboard.combo == ["super", "alt", "space"]
        assert keyboard.released == 1
        activate.event.clear()
        for key in (Key.cmd_l, Key.alt_l, Key.space):  # typed text, xdotool
            listener._on_release(key)
        for key in (Key.space, Key.cmd_l, Key.alt_l):
            listener._on_press(key)
        time.sleep(0.1)
        assert listener.is_active
        assert not deactivate.event.is_set() and not activate.event.is_set()
        keyboard.down = False  # the user lets go
        assert deactivate.fired() and not listener.is_active
        for key in (Key.space, Key.cmd_l, Key.alt_l):  # xdotool's last keys
            listener._on_press(key)
        assert not activate.event.is_set()
        listener.after_typing()
        self._wait(lambda: keyboard.closed)
        # Back to key events, with nothing left over.
        listener._on_press(Key.space)
        assert not activate.event.is_set()
        listener._on_press(Key.cmd_l)
        listener._on_press(Key.alt_l)
        assert activate.fired()

    def test_a_new_press_before_the_typing_ends_is_seen(self, monkeypatch):
        listener, activate, deactivate = self._held(monkeypatch)
        listener.before_typing()
        [keyboard] = _FakeKeyboard.made
        activate.event.clear()
        keyboard.down = False
        assert deactivate.fired()
        keyboard.down = True
        assert activate.fired()
        listener.after_typing()  # the first dictation's
        assert listener.before_typing()  # the second one types already
        time.sleep(0.3)
        assert not keyboard.closed and len(_FakeKeyboard.made) == 1
        listener.after_typing()
        self._wait(lambda: keyboard.closed)
        # Still held: its release is an ordinary event again.
        deactivate.event.clear()
        listener._on_release(Key.space)
        assert deactivate.fired()

    def test_no_way_to_tell_the_keys_apart(self, monkeypatch, caplog):
        from verbal_code import x11_keyboard

        listener, _, deactivate = self._held(monkeypatch)
        monkeypatch.setattr(x11_keyboard, "PhysicalKeyboard",
                            lambda combo: (_ for _ in ()).throw(RuntimeError("no")))
        assert listener.before_typing() is False
        listener._on_release(Key.space)  # events still count
        assert deactivate.fired()


def test_parse_keys_reads_the_key_class_only():
    from verbal_code.x11_keyboard import parse_keys

    keys = [0] * 32
    keys[8], keys[16] = 0b10, 0b100000  # space (65), Super_L (133)
    reply = [1, 4, 5, 0, 0, 36, 248, 0, *keys]  # buttons first
    assert parse_keys(reply, 2) == {65, 133}
    assert parse_keys([], 1) == set()
