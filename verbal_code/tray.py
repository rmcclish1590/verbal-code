import logging
import os
import subprocess
import threading
from collections.abc import Callable
from enum import Enum
from typing import Any

from verbal_code import APP_ID, APP_NAME

logger = logging.getLogger("verbal_code")

_ICON_DIR = os.path.expanduser("~/.cache/verbal-code/icons")
_NOTIFY_TIMEOUT_SECONDS = 5

_SVG_TEMPLATE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"
     width="24" height="24">
  <rect x="9" y="2" width="6" height="12" rx="3" fill="{color}"/>
  <path d="M5 11a7 7 0 0 0 14 0" stroke="{color}" stroke-width="2" fill="none"/>
  <line x1="12" y1="18" x2="12" y2="22" stroke="{color}" stroke-width="2"/>
  <line x1="8" y1="22" x2="16" y2="22" stroke="{color}" stroke-width="2"/>{extra}
</svg>"""

_ERROR_X = """
  <line x1="16" y1="2" x2="22" y2="8" stroke="#e53935" stroke-width="2.5"/>
  <line x1="22" y1="2" x2="16" y2="8" stroke="#e53935" stroke-width="2.5"/>"""


class TrayState(Enum):
    """Visual states reflected in the system tray icon and menu label."""

    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    ERROR = "error"


_STATE_ICONS: dict[TrayState, tuple[str, str, str]] = {
    TrayState.IDLE: ("mic-idle", "#888888", ""),
    TrayState.LISTENING: ("mic-listening", "#e53935", ""),
    TrayState.PROCESSING: ("mic-processing", "#fbc02d", ""),
    TrayState.ERROR: ("mic-error", "#888888", _ERROR_X),
}

_STATE_LABELS: dict[TrayState, str] = {
    TrayState.IDLE: f"{APP_NAME} \u2014 Idle",
    TrayState.LISTENING: f"{APP_NAME} \u2014 Listening...",
    TrayState.PROCESSING: f"{APP_NAME} \u2014 Processing...",
    TrayState.ERROR: f"{APP_NAME} \u2014 Error",
}


_DEVICE_SUFFIX = {
    "GPU": " · on GPU",
    "CPU": " · on CPU",
    "none": " · not loaded",
    # Idle release (MCC-208): the first dictation reloads it.
    "released": " · released (reloads when you dictate)",
}


def _model_label(engine: str, model: str, device: str | None = None) -> str:
    """The status line under the menu's first item. ``device`` is where the
    loaded model actually runs (MCC-206): "GPU", "CPU", "none", or
    "released" after an idle release (MCC-208)."""
    return f"Engine: {engine} · {model}{_DEVICE_SUFFIX.get(device or '', '')}"


def _import_appindicator(gi: Any) -> Any:
    """Return an AppIndicator3-compatible module, preferring Ayatana.

    ``AppIndicator3 0.1`` is deprecated; Mint and modern Debian ship
    ``gir1.2-ayatanaappindicator3-0.1`` instead.  Both expose the same API,
    so whichever binds first is used.
    """
    try:
        gi.require_version("AyatanaAppIndicator3", "0.1")
        from gi.repository import AyatanaAppIndicator3

        logger.debug("Using AyatanaAppIndicator3")
        return AyatanaAppIndicator3
    except (ImportError, ValueError):
        gi.require_version("AppIndicator3", "0.1")
        from gi.repository import AppIndicator3

        logger.debug("Using legacy AppIndicator3")
        return AppIndicator3


def set_program_name(glib: Any) -> None:
    """Name the program before GTK starts (MCC-244). GTK otherwise takes
    the name from ``sys.argv[0]``, "__main__.py" under ``python -m``, and
    the panel shows it on the tray icon; windows get it as their WM_CLASS.
    GLib's documentation asks for this once, before ``gtk_init``."""
    glib.set_prgname(APP_ID)
    glib.set_application_name(APP_NAME)


def _import_glib() -> Any:
    from gi.repository import GLib

    return GLib


def _import_gtk() -> tuple[Any, Any, Any]:
    """``(Gtk, Gdk, AppIndicator3)``. Importing Gtk initialises it, so the
    program name must already be set."""
    import gi

    gi.require_version("Gtk", "3.0")
    app_indicator = _import_appindicator(gi)
    from gi.repository import Gdk, Gtk

    return Gtk, Gdk, app_indicator


def _write_icons() -> None:
    """Render per-state SVG icon files into the icon cache directory."""
    os.makedirs(_ICON_DIR, exist_ok=True)
    for _state, (name, color, extra) in _STATE_ICONS.items():
        path = os.path.join(_ICON_DIR, f"{name}.svg")
        if not os.path.exists(path):
            svg = _SVG_TEMPLATE.format(color=color, extra=extra)
            with open(path, "w") as f:
                f.write(svg)


class SystemTray:
    """Manages the AppIndicator3 system tray icon and desktop notifications.

    GTK is imported lazily so the application can start without it if the
    desktop environment does not support app indicators.
    """

    def __init__(
        self,
        on_quit: Callable[[], None] | None = None,
        on_hotkeys: Callable[[], None] | None = None,
        on_dictionary: Callable[[], None] | None = None,
        on_logging: Callable[[], None] | None = None,
        notifications: bool = True,
        on_model_selected: Callable[[str, str], None] | None = None,
        model_menu: list[tuple[str, list[str]]] | None = None,
        current_model: tuple[str, str] | None = None,
        gpu_engines: frozenset[str] = frozenset(),
    ):
        self._on_quit = on_quit
        self._on_hotkeys = on_hotkeys
        self._on_dictionary = on_dictionary
        self._on_logging = on_logging
        self._notifications = notifications
        self._on_model_selected = on_model_selected
        self._model_menu = model_menu or []
        self._current_model = current_model
        # Where the loaded model runs; set by the app after every load,
        # switch and fallback (MCC-206).
        self._device: str | None = None
        # Engines whose models run on the GPU here are labelled "(GPU)",
        # every other entry "(CPU)" (MCC-210).
        self._gpu_engines = gpu_engines
        self._indicator: Any = None
        self._status_item: Any = None
        self._model_item: Any = None
        self._model_items: dict[tuple[str, str], Any] = {}
        self._available = False
        self._gtk: Any = None
        self._gdk: Any = None
        self._glib: Any = None

    def start(self) -> None:
        """Initialise the GTK main loop and register the tray indicator."""
        try:
            GLib = _import_glib()
            set_program_name(GLib)
            Gtk, Gdk, AppIndicator3 = _import_gtk()

            self._gtk = Gtk
            self._gdk = Gdk
            self._glib = GLib
        except (ImportError, ValueError) as exc:
            logger.warning(
                "System tray unavailable (%s), continuing without it", exc
            )
            return

        _write_icons()

        self._indicator = AppIndicator3.Indicator.new(
            APP_ID,
            "mic-idle",
            AppIndicator3.IndicatorCategory.APPLICATION_STATUS,
        )
        # The panel's tooltip for the icon (Cinnamon's XApp applet reads the
        # StatusNotifierItem title), whatever the state (MCC-244).
        self._indicator.set_title(APP_NAME)
        self._indicator.set_icon_theme_path(_ICON_DIR)
        self._indicator.set_status(AppIndicator3.IndicatorStatus.ACTIVE)

        menu = self._gtk.Menu()

        self._status_item = self._gtk.MenuItem(label=_STATE_LABELS[TrayState.IDLE])
        self._status_item.set_sensitive(False)
        menu.append(self._status_item)

        if self._current_model:
            self._model_item = self._gtk.MenuItem(
                label=_model_label(*self._current_model, self._device)
            )
            self._model_item.set_sensitive(False)
            menu.append(self._model_item)

        menu.append(self._gtk.SeparatorMenuItem())

        if self._model_menu and self._on_model_selected:
            menu.append(self._build_model_submenu())
            menu.append(self._gtk.SeparatorMenuItem())

        hotkeys_item = self._gtk.MenuItem(label="Hotkeys...")
        hotkeys_item.connect("activate", self._on_hotkeys_clicked)
        menu.append(hotkeys_item)

        if self._on_dictionary:
            dictionary_item = self._gtk.MenuItem(label="Dictionary...")
            dictionary_item.connect("activate", self._on_dictionary_clicked)
            menu.append(dictionary_item)

        if self._on_logging:
            logging_item = self._gtk.MenuItem(label="Logging...")
            logging_item.connect("activate", self._on_logging_clicked)
            menu.append(logging_item)

        menu.append(self._gtk.SeparatorMenuItem())

        quit_item = self._gtk.MenuItem(label=f"Quit {APP_NAME}")
        quit_item.connect("activate", self._on_quit_clicked)
        menu.append(quit_item)

        menu.show_all()
        self._indicator.set_menu(menu)

        self._available = True
        threading.Thread(target=self._gtk.main, daemon=True).start()
        logger.info("System tray started")

    def stop(self) -> None:
        """Request GTK to quit on the next idle cycle."""
        if self._available and self._gtk:
            self._glib.idle_add(self._gtk.main_quit)
            logger.info("System tray stopped")

    def set_state(self, state: TrayState) -> None:
        """Update the tray icon and menu label to reflect ``state``."""
        if not self._available:
            return
        icon_name = _STATE_ICONS[state][0]
        label = _STATE_LABELS.get(state, APP_NAME)

        def _update() -> None:
            self._indicator.set_icon_full(icon_name, state.value)
            if self._status_item:
                self._status_item.set_label(label)

        self._glib.idle_add(_update)

    def notify(self, title: str, msg: str) -> None:
        """Send a desktop notification via notify-send if available."""
        if not self._notifications:
            return
        safe_title = str(title)[:128]
        safe_msg = str(msg)[:256]
        try:
            subprocess.run(
                ["notify-send", "-a", APP_NAME, "--", safe_title, safe_msg],
                capture_output=True,
                timeout=_NOTIFY_TIMEOUT_SECONDS,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            logger.debug("notify-send not available")

    def _build_model_submenu(self) -> Any:
        """Build the Model submenu; the active entry carries a check mark."""
        root = self._gtk.MenuItem(label="Model")
        submenu = self._gtk.Menu()
        for engine, models in self._model_menu:
            for model in models:
                item = self._gtk.MenuItem(
                    label=self._model_item_label(engine, model)
                )
                item.connect("activate", self._on_model_clicked, engine, model)
                self._model_items[(engine, model)] = item
                submenu.append(item)
        root.set_submenu(submenu)
        return root

    def _model_item_label(self, engine: str, model: str) -> str:
        from verbal_code.transcriber import footprint_label

        prefix = "✓ " if (engine, model) == self._current_model else "   "
        on_gpu = engine in self._gpu_engines
        suffix = " (GPU)" if on_gpu else " (CPU)"
        # What the model costs to run (MCC-241): RAM, and VRAM on the GPU.
        size = footprint_label(engine, model, on_gpu)
        return f"{prefix}{engine}: {model} · {size}{suffix}"

    def set_model(self, engine: str, model: str) -> None:
        """Update the current-model display and submenu check mark."""
        self._current_model = (engine, model)
        if not self._available:
            return

        def _update() -> None:
            if self._model_item:
                self._model_item.set_label(_model_label(engine, model, self._device))
            for (item_engine, item_model), item in self._model_items.items():
                item.set_label(self._model_item_label(item_engine, item_model))

        self._glib.idle_add(_update)

    def set_device(self, device: str) -> None:
        """Show where the loaded model runs: "GPU", "CPU" or "none" (MCC-206)."""
        self._device = device
        if not self._available:
            return

        def _update() -> None:
            if self._model_item and self._current_model:
                self._model_item.set_label(
                    _model_label(*self._current_model, self._device))

        self._glib.idle_add(_update)

    def _on_model_clicked(self, _widget: Any, engine: str, model: str) -> None:
        if (engine, model) == self._current_model:
            return
        if self._on_model_selected:
            self._on_model_selected(engine, model)

    def _on_hotkeys_clicked(self, _widget: Any) -> None:
        if self._on_hotkeys:
            self._on_hotkeys()

    def _on_dictionary_clicked(self, _widget: Any) -> None:
        if self._on_dictionary:
            self._on_dictionary()

    def _on_logging_clicked(self, _widget: Any) -> None:
        if self._on_logging:
            self._on_logging()

    def _on_quit_clicked(self, _widget: Any) -> None:
        if self._on_quit:
            self._on_quit()
