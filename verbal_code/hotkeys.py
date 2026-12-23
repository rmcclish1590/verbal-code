import logging
import os
import threading
import time
from collections.abc import Callable
from typing import Any

from pynput.keyboard import Key, KeyCode, Listener

logger = logging.getLogger("verbal_code")


def is_wayland_session() -> bool:
    """True when running under a Wayland session (where X11 grabs can't work)."""
    return (
        os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
        or bool(os.environ.get("WAYLAND_DISPLAY"))
    )


def create_hotkey_listener(
    modifiers: list[str],
    key: str,
    on_activate: Callable[[], None],
    on_deactivate: Callable[[], None],
    on_error: Callable[[str], None] | None = None,
):
    """Return the hotkey listener implementation for the current session.

    ``on_error`` receives a one-line message when the Wayland listener can
    read no keyboard (the user isn't in the ``input`` group).

    X11 uses the pynput listener.  Wayland compositors do not expose global
    keyboard events to X11 clients, so there the evdev listener (which reads
    /dev/input directly) is used instead — falling back to pynput with a
    warning when the evdev package is missing.
    """
    if is_wayland_session():
        try:
            import evdev  # noqa: F401 — fail here, not in the reader thread

            from verbal_code.hotkeys_evdev import EvdevHotkeyListener
        except ImportError:
            logger.error(
                "Wayland session detected but the 'evdev' package is not "
                "installed (pip install evdev); global hotkeys will most "
                "likely not work. Falling back to the X11 listener."
            )
        else:
            return EvdevHotkeyListener(modifiers, key, on_activate,
                                       on_deactivate, on_error=on_error)
    return HotkeyListener(modifiers, key, on_activate, on_deactivate)

_MODIFIER_MAP: dict[str, set[Key]] = {
    "ctrl": {Key.ctrl_l, Key.ctrl_r},
    "alt": {Key.alt_l, Key.alt_r},
    "shift": {Key.shift_l, Key.shift_r},
    "super": {Key.cmd_l, Key.cmd_r},
    "meta": {Key.cmd_l, Key.cmd_r},
}

_SPECIAL_KEY_MAP: dict[str, Key] = {
    "space": Key.space,
    "tab": Key.tab,
    "enter": Key.enter,
    "backspace": Key.backspace,
    "esc": Key.esc,
    "escape": Key.esc,
}

_PynputKey = Key | KeyCode | None

#: How often the keyboard is read while text is typed with the hotkey held.
_POLL_S = 0.03
#: How long simulated keys may take to reach the listener after typing ends.
_SETTLE_S = 0.15


def _normalize_key(key: _PynputKey) -> Key | str | None:
    """Reduce a raw pynput key event to a canonical Key or lowercase string.

    With Ctrl held, pynput reports letter keys as control characters
    (e.g. ``'\\x04'`` for ``d``), so a non-printable char falls through to the
    virtual key code.  Returns None for key codes that cannot be represented
    (e.g. out-of-range virtual key values).
    """
    if isinstance(key, Key):
        return key
    if isinstance(key, KeyCode) and key.char and key.char.isprintable():
        return key.char.lower()
    if isinstance(key, KeyCode) and key.vk is not None:
        try:
            return chr(key.vk).lower()
        except (ValueError, OverflowError):
            return None
    return None


class HotkeyListener:
    """Listens for a configurable modifier+key combo and fires callbacks.

    Activates when all required modifiers and the trigger key are held down
    simultaneously.  Deactivates as soon as any part of the combo is released.
    Callbacks run on daemon threads so they do not block the listener loop.
    """

    def __init__(
        self,
        modifiers: list[str],
        key: str,
        on_activate: Callable[[], None],
        on_deactivate: Callable[[], None],
    ):
        self._required_modifiers = modifiers
        key_lower = key.lower()
        # Modifier-only combos (e.g. ctrl+alt+super) use a modifier as the
        # trigger; it is matched by modifier name rather than normalized key.
        self._trigger_name = key_lower
        self._trigger_is_modifier = key_lower in _MODIFIER_MAP
        self._trigger_key: Key | str = _SPECIAL_KEY_MAP.get(key_lower, key_lower)
        self._on_activate = on_activate
        self._on_deactivate = on_deactivate

        self._pressed_modifiers: set[str] = set()
        self._trigger_held = False
        self._active = False
        self._lock = threading.Lock()
        self._listener: Listener | None = None
        # Not None while the app types with the hotkey possibly held: the
        # combo then follows this keyboard, not the event stream.
        self._keyboard: Any = None
        self._follow_until: float | None = None  # None: until after_typing()

    @property
    def is_active(self) -> bool:
        """True while the hotkey combo is fully held down."""
        return self._active

    def _modifier_name(self, key: _PynputKey) -> str | None:
        if isinstance(key, Key):
            for name, variants in _MODIFIER_MAP.items():
                if key in variants:
                    return name
        return None

    def _check_combo(self) -> bool:
        return self._trigger_held and all(
            m in self._pressed_modifiers for m in self._required_modifiers
        )

    def _is_trigger(self, key: _PynputKey) -> bool:
        if self._trigger_is_modifier:
            return self._modifier_name(key) == self._trigger_key
        return _normalize_key(key) == self._trigger_key

    # ── Typing while the hotkey is held (live typing, MCC-256) ──

    def before_typing(self) -> bool:
        """Call before typing text while the hotkey may be held. The typed
        keys reach this listener like the user's own, so from now until
        :meth:`after_typing` the combo is read from the real keyboards.
        False when that isn't possible: then don't type until the release."""
        try:
            with self._lock:
                self._follow_until = None
                keyboard = self._keyboard
            if keyboard is None:
                from verbal_code.x11_keyboard import PhysicalKeyboard

                keyboard = PhysicalKeyboard(
                    [*self._required_modifiers, self._trigger_name])
                with self._lock:
                    self._keyboard = keyboard
                threading.Thread(target=self._follow, args=(keyboard,),
                                 daemon=True).start()
            keyboard.release_for_typing()
            return True
        except Exception as exc:  # noqa: BLE001 — no live typing, not a crash
            logger.warning("Can't type while the hotkey is held (%s: %s)",
                           type(exc).__name__, exc)
            self.after_typing()
            return False

    def after_typing(self) -> None:
        """The dictation's last text is typed: go back to key events, once
        the last simulated keys have come through."""
        with self._lock:
            self._follow_until = time.monotonic() + _SETTLE_S

    def _follow(self, keyboard: Any) -> None:
        """Report the combo's changes from ``keyboard`` instead of events."""
        while True:
            time.sleep(_POLL_S)
            try:
                held = keyboard.combo_held()
            except Exception:  # noqa: BLE001 — no keyboard left: nothing is held
                held = False
            self._set_active(held)
            with self._lock:
                until = self._follow_until
                if until is not None and time.monotonic() >= until:
                    self._keyboard = None
                    # Events count again. What is down now was seen above.
                    self._pressed_modifiers = (set(self._required_modifiers)
                                               if self._active else set())
                    self._trigger_held = self._active
                    break
        keyboard.close()

    def _set_active(self, held: bool) -> None:
        with self._lock:
            if held == self._active:
                return
            self._active = held
        callback = self._on_activate if held else self._on_deactivate
        threading.Thread(target=callback, daemon=True).start()

    def _on_press(self, key: _PynputKey) -> None:
        with self._lock:
            if self._keyboard is not None:
                return
            mod = self._modifier_name(key)
            if mod:
                self._pressed_modifiers.add(mod)

            if self._is_trigger(key):
                self._trigger_held = True

            if not self._active and self._check_combo():
                self._active = True
                threading.Thread(target=self._on_activate, daemon=True).start()

    def _on_release(self, key: _PynputKey) -> None:
        with self._lock:
            if self._keyboard is not None:
                return
            was_active = self._active

            mod = self._modifier_name(key)
            if mod:
                self._pressed_modifiers.discard(mod)

            if self._is_trigger(key):
                self._trigger_held = False

            if was_active and not self._check_combo():
                self._active = False
                threading.Thread(target=self._on_deactivate, daemon=True).start()

    def start(self) -> None:
        """Attach the pynput listener and begin monitoring keyboard events."""
        self._listener = Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.daemon = True
        self._listener.start()
        mods = "+".join(self._required_modifiers)
        trigger = self._trigger_key
        key_name = trigger if isinstance(trigger, str) else trigger.name
        logger.info("Hotkey listener started: %s+%s", mods, key_name)

    def stop(self) -> None:
        """Stop monitoring keyboard events and clean up the listener."""
        if self._listener:
            self._listener.stop()
            self._listener = None
            logger.info("Hotkey listener stopped")
