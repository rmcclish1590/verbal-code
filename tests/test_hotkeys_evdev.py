"""Tests for the Wayland/evdev hotkey path — no evdev package required."""

from verbal_code.hotkeys import create_hotkey_listener, is_wayland_session
from verbal_code.hotkeys_evdev import ComboState, evdev_key_name


class TestEvdevKeyName:
    def test_modifiers(self):
        assert evdev_key_name("KEY_LEFTCTRL") == "ctrl"
        assert evdev_key_name("KEY_RIGHTCTRL") == "ctrl"
        assert evdev_key_name("KEY_LEFTMETA") == "super"
        assert evdev_key_name("KEY_RIGHTALT") == "alt"

    def test_letters_and_digits(self):
        assert evdev_key_name("KEY_D") == "d"
        assert evdev_key_name("KEY_5") == "5"

    def test_special_keys(self):
        assert evdev_key_name("KEY_SPACE") == "space"
        assert evdev_key_name("KEY_ENTER") == "enter"
        assert evdev_key_name("KEY_ESC") == "esc"

    def test_alias_list_uses_first(self):
        assert evdev_key_name(["KEY_ENTER", "KEY_KPENTER"]) == "enter"

    def test_unknown_codes_return_none(self):
        assert evdev_key_name("KEY_F13") is None
        assert evdev_key_name("BTN_LEFT") is None
        assert evdev_key_name("") is None


class TestComboState:
    def test_activates_when_full_combo_held(self):
        combo = ComboState(["super", "alt"], "space")
        assert not combo.press("super")
        assert not combo.press("alt")
        assert combo.press("space")
        assert combo.active

    def test_deactivates_on_any_release(self):
        combo = ComboState(["super", "alt"], "space")
        combo.press("super")
        combo.press("alt")
        combo.press("space")
        assert combo.release("alt")
        assert not combo.active

    def test_modifier_only_combo(self):
        combo = ComboState(["alt", "ctrl"], "super")
        combo.press("alt")
        combo.press("ctrl")
        assert combo.press("super")
        assert combo.release("super")

    def test_none_keys_ignored(self):
        combo = ComboState(["super"], "space")
        assert not combo.press(None)
        combo.press("super")
        combo.press("space")
        assert not combo.release(None)
        assert combo.active

    def test_no_double_activation_while_held(self):
        combo = ComboState(["super"], "space")
        combo.press("super")
        assert combo.press("space")
        assert not combo.press("space")  # key repeat


class TestListenerFactory:
    def _noop(self):
        pass

    def test_x11_uses_pynput_listener(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        assert not is_wayland_session()
        listener = create_hotkey_listener(["super"], "space", self._noop, self._noop)
        assert type(listener).__name__ == "HotkeyListener"

    def test_wayland_uses_evdev_listener(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        assert is_wayland_session()
        try:
            import evdev  # noqa: F401

            expected = "EvdevHotkeyListener"
        except ImportError:
            expected = "HotkeyListener"  # graceful fallback without evdev
        listener = create_hotkey_listener(["super"], "space", self._noop, self._noop)
        assert type(listener).__name__ == expected

    def test_wayland_display_alone_counts(self, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "")
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        assert is_wayland_session()


class TestInputGroupNotice:
    """Without the 'input' group the Wayland hotkey can't work; the user
    must be told, not just the log (MCC-219)."""

    def _listener(self, monkeypatch, keyboards):
        from verbal_code.hotkeys_evdev import EvdevHotkeyListener

        errors = []
        listener = EvdevHotkeyListener(["super"], "space", lambda: None,
                                       lambda: None, on_error=errors.append)
        monkeypatch.setattr(listener, "_keyboards", keyboards)
        return listener, errors

    def test_permission_error_reports_the_group_command(self, monkeypatch):
        def denied():
            raise PermissionError("/dev/input/event0")

        listener, errors = self._listener(monkeypatch, denied)
        listener._loop()
        (message,) = errors
        assert "'input' group" in message
        assert "sudo usermod -aG input $USER" in message

    def test_no_readable_keyboard_reports_it_too(self, monkeypatch):
        listener, errors = self._listener(monkeypatch, lambda: [])
        listener._loop()
        assert len(errors) == 1

    def test_failing_callback_is_contained(self, monkeypatch):
        from verbal_code.hotkeys_evdev import EvdevHotkeyListener

        def boom(message):
            raise RuntimeError("tray gone")

        listener = EvdevHotkeyListener(["super"], "space", lambda: None,
                                       lambda: None, on_error=boom)
        monkeypatch.setattr(listener, "_keyboards", lambda: [])
        listener._loop()  # must not raise


def test_app_shows_the_notice_in_the_tray():
    from unittest.mock import MagicMock

    from verbal_code.app import VerbalCode
    from verbal_code.tray import TrayState

    app = object.__new__(VerbalCode)
    app._TrayState = TrayState
    app.tray = MagicMock()
    app._on_hotkey_unavailable("join the input group")
    app.tray.set_state.assert_called_once_with(TrayState.ERROR)
    title, message = app.tray.notify.call_args.args
    assert "hotkey" in title and message == "join the input group"


def test_stopped_ydotool_daemon_is_shown_with_its_fix():
    """MCC-219: a dictation without ydotoold says how to start it."""
    from unittest.mock import MagicMock

    from verbal_code.app import VerbalCode
    from verbal_code.injector import YDOTOOLD_HINT, InjectionError
    from verbal_code.tray import TrayState

    app = object.__new__(VerbalCode)
    app._TrayState = TrayState
    app.tray = MagicMock()
    app.injector = MagicMock()
    app.injector.inject.side_effect = InjectionError(YDOTOOLD_HINT)
    app._postprocess = lambda text: text
    app._inject_stream_text("hello")
    app.tray.set_state.assert_called_once_with(TrayState.ERROR)
    assert app.tray.notify.call_args.args[1] == YDOTOOLD_HINT


def test_batch_injection_without_ydotoold_shows_the_fix(monkeypatch):
    from unittest.mock import MagicMock

    from verbal_code import app as app_module
    from verbal_code.app import VerbalCode
    from verbal_code.injector import YDOTOOLD_HINT, InjectionError
    from verbal_code.tray import TrayState

    monkeypatch.setattr(app_module, "_PRE_INJECT_DELAY_SECONDS", 0)
    app = object.__new__(VerbalCode)
    app._TrayState = TrayState
    app.tray = MagicMock()
    app.injector = MagicMock()
    app.injector.inject.side_effect = InjectionError(YDOTOOLD_HINT)
    assert app._inject_text("hello") is False
    app.tray.set_state.assert_called_once_with(TrayState.ERROR)
    assert app.tray.notify.call_args.args[1] == YDOTOOLD_HINT
