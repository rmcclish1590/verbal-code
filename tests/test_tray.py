"""Tray Model menu with every engine (MCC-16 regression, MCC-125).

GTK is replaced by minimal fakes so the menu-building and check-mark logic
runs without a display.
"""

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


class _FakeMenu:
    def __init__(self):
        self.items = []

    def append(self, item):
        self.items.append(item)


class _FakeGtk:
    MenuItem = _FakeMenuItem
    Menu = _FakeMenu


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
        sherpa = AVAILABLE_MODELS["sherpa"][1]

        tray.set_model("sherpa", sherpa)

        checked = [label for label in _labels(root) if label.startswith("✓")]
        size = footprint_label("sherpa", sherpa, False)
        assert checked == [f"✓ sherpa: {sherpa} · {size} (CPU)"]

    def test_clicks_dispatch_except_on_the_current_model(self):
        selected: list[tuple[str, str]] = []
        tray = _tray(("whisper", "distil-small.en"), selected)
        tray._build_model_submenu()
        items = tray._model_items

        items[("whisper", "distil-small.en")].activate()  # already active
        items[("vosk", "vosk-model-small-en-us-0.15")].activate()
        items[("parakeet", "nemo-parakeet-tdt-0.6b-v3")].activate()

        assert selected == [
            ("vosk", "vosk-model-small-en-us-0.15"),
            ("parakeet", "nemo-parakeet-tdt-0.6b-v3"),
        ]


class TestGpuLabel:
    @staticmethod
    def _model_labels(root):
        return [label for label in _labels(root) if ": " in label]

    def test_every_entry_says_gpu_or_cpu(self):
        tray = _tray(("whisper", "distil-small.en"), [],
                     gpu_engines=frozenset({"whisper"}))
        labels = self._model_labels(tray._build_model_submenu())
        assert labels
        for label in labels:
            engine = label.split(": ")[0].strip().lstrip("✓ ")
            suffix = " (GPU)" if engine == "whisper" else " (CPU)"
            assert label.endswith(suffix), label

    def test_everything_is_cpu_without_gpu(self):
        root = _tray(("whisper", "distil-small.en"), [])._build_model_submenu()
        labels = self._model_labels(root)
        assert not any("(GPU)" in label for label in labels)
        assert all(label.endswith(" (CPU)") for label in labels)

    def test_labels_follow_the_engine_set_not_whisper(self):
        """A future GPU engine (MCC-213) is labelled from the set alone."""
        tray = _tray(("parakeet", "nemo-parakeet-tdt-0.6b-v2"), [],
                     gpu_engines=frozenset({"parakeet"}))
        labels = self._model_labels(tray._build_model_submenu())
        assert any(label.startswith("✓ parakeet") and label.endswith("(GPU)")
                   for label in labels)
        assert all(label.endswith("(CPU)") for label in labels
                   if "whisper:" in label)


class TestDeviceIndicator:
    """The status line shows where the loaded model runs (MCC-206)."""

    def test_status_line_follows_set_device(self):
        from verbal_code.tray import _model_label

        assert _model_label("whisper", "large-v3-turbo") == \
            "Engine: whisper · large-v3-turbo"
        assert _model_label("whisper", "large-v3-turbo", "GPU").endswith("· on GPU")
        assert _model_label("parakeet", "x", "CPU").endswith("· on CPU")
        assert _model_label("whisper", "x", "none").endswith("· not loaded")

    def test_set_device_updates_the_model_item(self):
        tray = _tray(("whisper", "large-v3-turbo"), [])
        tray._model_item = _FakeMenuItem(label="")
        tray.set_device("GPU")
        assert tray._model_item.label == "Engine: whisper · large-v3-turbo · on GPU"
        tray.set_device("CPU")
        assert tray._model_item.label.endswith("· on CPU")
        tray.set_model("parakeet", "nemo-parakeet-tdt-0.6b-v2")
        assert tray._model_item.label.endswith("tdt-0.6b-v2 · on CPU")
