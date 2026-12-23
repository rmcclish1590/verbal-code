"""Tray Model menu with every engine (MCC-16 regression, MCC-125).

GTK is replaced by minimal fakes so the menu-building and check-mark logic
runs without a display.
"""

import types

import pytest

from verbal_code.transcriber import AVAILABLE_MODELS, footprint_label
from verbal_code.tray import SystemTray


class _FakeMenuItem:
    def __init__(self, label=""):
        self.label = label
        self.submenu = None
        self.handlers = []

    def connect(self, signal, handler, *args):
        self.handlers.append((signal, handler, args))

    def set_label(self, label):
        self.label = label

    def set_submenu(self, submenu):
        self.submenu = submenu

    def activate(self):
        for _signal, handler, args in self.handlers:
            handler(self, *args)

    def set_sensitive(self, sensitive):
        pass


class _FakeMenu:
    def __init__(self):
        self.items = []

    def append(self, item):
        self.items.append(item)

    def show_all(self):
        pass


class _FakeGtk:
    MenuItem = _FakeMenuItem
    Menu = _FakeMenu
    SeparatorMenuItem = _FakeMenuItem

    @staticmethod
    def main():
        pass


class _ImmediateGLib:
    @staticmethod
    def idle_add(func, *args):
        func(*args)


_MODEL_MENU = [(engine, models) for engine, models in AVAILABLE_MODELS.items()]


def _tray(current, selected, gpu_engines=frozenset()):
    tray = SystemTray(
        on_model_selected=lambda engine, model: selected.append((engine, model)),
        model_menu=_MODEL_MENU,
        current_model=current,
        gpu_engines=gpu_engines,
    )
    tray._gtk = _FakeGtk
    tray._glib = _ImmediateGLib
    tray._available = True
    return tray


def _labels(root):
    return [item.label for item in root.submenu.items]


class TestModelMenu:
    def test_lists_every_engine_model_with_one_check_mark(self):
        tray = _tray(("parakeet", "nemo-parakeet-tdt-0.6b-v2"), [])
        root = tray._build_model_submenu()

        expected = [
            (engine, model) for engine, models in _MODEL_MENU for model in models
        ]
        assert root.label == "Model"
        for (engine, model), label in zip(expected, _labels(root), strict=True):
            size = footprint_label(engine, model, False)
            assert label.strip().endswith(f"{engine}: {model} · {size} (CPU)")
        checked = [label for label in _labels(root) if label.startswith("✓")]
        assert checked == ["✓ parakeet: nemo-parakeet-tdt-0.6b-v2 · ~1.3 GB RAM (CPU)"]

    def test_set_model_moves_the_check_mark(self):
        tray = _tray(("parakeet", "nemo-parakeet-tdt-0.6b-v2"), [])
        root = tray._build_model_submenu()
        model = AVAILABLE_MODELS["parakeet"][1]

        tray.set_model("parakeet", model)

        checked = [label for label in _labels(root) if label.startswith("✓")]
        size = footprint_label("parakeet", model, False)
        assert checked == [f"✓ parakeet: {model} · {size} (CPU)"]

    def test_clicks_dispatch_except_on_the_current_model(self):
        selected: list[tuple[str, str]] = []
        tray = _tray(("parakeet", "nemo-parakeet-tdt_ctc-110m"), selected)
        tray._build_model_submenu()
        items = tray._model_items

        items[("parakeet", "nemo-parakeet-tdt_ctc-110m")].activate()  # already active
        items[("transcribe_cpp", "parakeet-tdt-0.6b-v2")].activate()
        items[("parakeet", "nemo-parakeet-tdt-0.6b-v3")].activate()

        assert selected == [
            ("transcribe_cpp", "parakeet-tdt-0.6b-v2"),
            ("parakeet", "nemo-parakeet-tdt-0.6b-v3"),
        ]


class TestGpuLabel:
    @staticmethod
    def _model_labels(root):
        return [label for label in _labels(root) if ": " in label]

    def test_every_entry_says_gpu_or_cpu(self):
        tray = _tray(("parakeet", "nemo-parakeet-tdt_ctc-110m"), [],
                     gpu_engines=frozenset({"transcribe_cpp"}))
        labels = self._model_labels(tray._build_model_submenu())
        assert labels
        for label in labels:
            engine = label.split(": ")[0].strip().lstrip("✓ ")
            suffix = " (GPU)" if engine == "transcribe_cpp" else " (CPU)"
            assert label.endswith(suffix), label

    def test_everything_is_cpu_without_gpu(self):
        tray = _tray(("parakeet", "nemo-parakeet-tdt_ctc-110m"), [])
        root = tray._build_model_submenu()
        labels = self._model_labels(root)
        assert not any("(GPU)" in label for label in labels)
        assert all(label.endswith(" (CPU)") for label in labels)

    def test_labels_follow_the_engine_set(self):
        """A future GPU engine (MCC-213) is labelled from the set alone."""
        tray = _tray(("parakeet", "nemo-parakeet-tdt-0.6b-v2"), [],
                     gpu_engines=frozenset({"parakeet"}))
        labels = self._model_labels(tray._build_model_submenu())
        assert any(label.startswith("✓ parakeet") and label.endswith("(GPU)")
                   for label in labels)
        assert all(label.endswith("(CPU)") for label in labels
                   if "transcribe_cpp:" in label)


class TestDeviceIndicator:
    """The status line shows where the loaded model runs (MCC-206)."""

    def test_status_line_follows_set_device(self):
        from verbal_code.tray import _model_label

        assert _model_label("transcribe_cpp", "parakeet-tdt-0.6b-v2") == \
            "Engine: transcribe_cpp · parakeet-tdt-0.6b-v2"
        assert _model_label("transcribe_cpp", "x", "GPU").endswith("· on GPU")
        assert _model_label("parakeet", "x", "CPU").endswith("· on CPU")
        assert _model_label("transcribe_cpp", "x", "none").endswith("· not loaded")

    def test_set_device_updates_the_model_item(self):
        tray = _tray(("transcribe_cpp", "parakeet-tdt-0.6b-v2"), [])
        tray._model_item = _FakeMenuItem(label="")
        tray.set_device("GPU")
        assert tray._model_item.label == (
            "Engine: transcribe_cpp · parakeet-tdt-0.6b-v2 · on GPU")
        tray.set_device("CPU")
        assert tray._model_item.label.endswith("· on CPU")
        tray.set_model("parakeet", "nemo-parakeet-tdt-0.6b-v2")
        assert tray._model_item.label.endswith("tdt-0.6b-v2 · on CPU")


class TestApplicationName:
    """The panel names the icon "Verbal Code", not "__main__.py" (MCC-244)."""

    @pytest.fixture
    def started(self, monkeypatch):
        import verbal_code.tray as tray_module
        from verbal_code import APP_ID, APP_NAME

        events: list[tuple] = []

        class GLib(_ImmediateGLib):
            @staticmethod
            def set_prgname(name):
                events.append(("prgname", name))

            @staticmethod
            def set_application_name(name):
                events.append(("application_name", name))

        class Indicator:
            def __init__(self, indicator_id):
                self.id = indicator_id
                self.title = None
                self.icons = []

            @classmethod
            def new(cls, indicator_id, icon, category):
                events.append(("indicator", indicator_id))
                return cls(indicator_id)

            def set_title(self, title):
                events.append(("title", title))
                self.title = title

            def set_icon_theme_path(self, path):
                pass

            def set_status(self, status):
                pass

            def set_menu(self, menu):
                self.menu = menu

            def set_icon_full(self, name, description):
                self.icons.append(name)

        class AppIndicator3:
            IndicatorCategory = types.SimpleNamespace(APPLICATION_STATUS=0)
            IndicatorStatus = types.SimpleNamespace(ACTIVE=1)

        AppIndicator3.Indicator = Indicator

        def import_gtk():
            events.append(("import gtk",))
            return _FakeGtk, object(), AppIndicator3

        monkeypatch.setattr(tray_module, "_import_glib", lambda: GLib)
        monkeypatch.setattr(tray_module, "_import_gtk", import_gtk)
        monkeypatch.setattr(tray_module, "_write_icons", lambda: None)
        tray = SystemTray(on_dictionary=lambda: None, on_logging=lambda: None)
        tray.start()
        return tray, events, APP_ID, APP_NAME

    def test_program_name_is_set_before_gtk_and_the_indicator(self, started):
        tray, events, app_id, app_name = started
        assert events[:5] == [("prgname", app_id), ("application_name", app_name),
                              ("import gtk",), ("indicator", "verbal-code"),
                              ("title", "Verbal Code")]
        assert app_id == "verbal-code" and app_name == "Verbal Code"

    def test_the_title_stays_in_every_state(self, started):
        from verbal_code.tray import TrayState

        tray, events, _, app_name = started
        for state in TrayState:
            tray.set_state(state)
        assert tray._indicator.title == app_name
        assert [e for e in events if e[0] == "title"] == [("title", app_name)]
        assert tray._indicator.icons == [
            "mic-idle", "mic-listening", "mic-processing", "mic-error"]

    def test_menu_labels_are_unchanged(self, started):
        tray, *_ = started
        labels = [item.label for item in tray._indicator.menu.items if item.label]
        assert labels == ["Verbal Code \u2014 Idle", "Hotkeys...", "Dictionary...",
                          "Logging...", "Quit Verbal Code"]

    def test_notifications_carry_the_name(self, monkeypatch):
        import verbal_code.tray as tray_module

        calls = []
        monkeypatch.setattr(tray_module.subprocess, "run",
                            lambda argv, **kw: calls.append(argv))
        SystemTray().notify("Verbal Code", "hello")
        assert calls == [["notify-send", "-a", "Verbal Code", "--",
                          "Verbal Code", "hello"]]

    def test_window_titles_use_the_name(self):
        import pathlib

        root = pathlib.Path(__file__).resolve().parent.parent / "verbal_code"
        for name in ("hotkey_editor.py", "dictionary_editor.py", "log_viewer.py"):
            source = (root / name).read_text()
            assert 'gtk.Window(title=f"{APP_NAME}' in source, name

    def test_the_name_is_spelled_out_only_in_the_constant(self):
        # Notification titles, window titles, the tray and the banner all
        # take it from verbal_code.APP_NAME (MCC-244).
        import pathlib
        import re

        root = pathlib.Path(__file__).resolve().parent.parent / "verbal_code"
        for name in ("app.py", "tray.py", "hotkey_editor.py",
                     "dictionary_editor.py", "log_viewer.py"):
            source = (root / name).read_text()
            assert not re.findall(r'f?"Verbal Code', source), name
