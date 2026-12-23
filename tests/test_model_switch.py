"""Tray model-switch flow tests (MCC-16) — bare VerbalCode, fake tray/transcriber."""

import threading

import pytest
import yaml

from verbal_code.app import VerbalCode


class _FakeTray:
    def __init__(self):
        self.states: list[str] = []
        self.notifications: list[str] = []
        self.model: tuple[str, str] | None = None

    def set_state(self, state):
        self.states.append(getattr(state, "value", str(state)))

    def notify(self, title, msg):
        self.notifications.append(msg)

    def set_device(self, device):
        self.device = device

    def set_model(self, engine, model):
        self.model = (engine, model)


class _FakeTrayState:
    class _S:
        def __init__(self, value):
            self.value = value

    IDLE = _S("idle")
    LISTENING = _S("listening")
    PROCESSING = _S("processing")
    ERROR = _S("error")


class _FakeTranscriber:
    supports_live_streaming = False

    def __init__(self, fail=False):
        self.fail = fail
        self.loaded = False

    def load_model(self):
        if self.fail:
            raise RuntimeError("model download failed")
        self.loaded = True

    def unload_model(self):
        self.loaded = False


def _make_app(tmp_path, fail_load=False, recording=False, monkeypatch=None):
    app = object.__new__(VerbalCode)
    app.config = {"stt": {"engine": "parakeet",
                          "parakeet": {"model": "nemo-parakeet-tdt_ctc-110m"}}}
    app._config_path = str(tmp_path / "config.yaml")
    app.tray = _FakeTray()
    app._TrayState = _FakeTrayState
    app._recording = recording
    app._processing = False
    app._streaming_enabled = False
    app._live_injection = False
    app._model_switch_lock = threading.Lock()
    app._dictation_lock = threading.Lock()
    app._gpu_retry_lock = threading.Lock()
    app._idle_release_seconds = 0
    app._idle_timer = None
    app._lifecycle_lock = threading.Lock()
    app._model_ready = threading.Event()
    app._model_ready.set()
    app._released = False
    app._reload_thread = None
    app._dictation_reloaded = False
    app._switch_fits = lambda config, engine, model: (True, "")
    app.transcriber = _FakeTranscriber()
    if monkeypatch is not None:
        import verbal_code.transcriber as transcriber_module

        monkeypatch.setattr(
            transcriber_module,
            "create_transcriber",
            lambda config: _FakeTranscriber(fail=fail_load),
        )
    return app


class TestModelSwitch:
    def test_switch_swaps_transcriber_and_persists(self, tmp_path, monkeypatch):
        app = _make_app(tmp_path, monkeypatch=monkeypatch)
        old = app.transcriber
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")

        assert app.transcriber is not old
        assert app.transcriber.loaded
        assert app.config["stt"]["parakeet"]["model"] == "nemo-parakeet-tdt-0.6b-v3"
        assert app.tray.model == ("parakeet", "nemo-parakeet-tdt-0.6b-v3")
        assert app.tray.states[-1] == "idle"

        with open(app._config_path) as f:
            saved = yaml.safe_load(f)
        assert saved["stt"]["engine"] == "parakeet"
        assert saved["stt"]["parakeet"]["model"] == "nemo-parakeet-tdt-0.6b-v3"

    def test_failed_load_keeps_old_transcriber(self, tmp_path, monkeypatch):
        app = _make_app(tmp_path, fail_load=True, monkeypatch=monkeypatch)
        old = app.transcriber
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")

        assert app.transcriber is old
        assert app.tray.states[-1] == "error"
        assert app.tray.model is None

    def test_dictation_during_load_cancels_swap(self, tmp_path, monkeypatch):
        """MCC-44: a dictation started mid-load must keep its transcriber."""
        import os

        import verbal_code.transcriber as transcriber_module

        app = _make_app(tmp_path)
        old = app.transcriber

        class _RacingTranscriber(_FakeTranscriber):
            def load_model(self):
                app._recording = True  # dictation starts while loading
                super().load_model()

        monkeypatch.setattr(
            transcriber_module,
            "create_transcriber",
            lambda config: _RacingTranscriber(),
        )
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")

        assert app.transcriber is old
        assert app.config["stt"]["parakeet"]["model"] == "nemo-parakeet-tdt_ctc-110m"
        assert not os.path.isfile(app._config_path)  # nothing persisted
        assert app.tray.model is None
        assert app.tray.states[-1] == "listening"
        assert any("cancelled" in n for n in app.tray.notifications)

    def test_switch_refused_while_recording(self, tmp_path, monkeypatch):
        app = _make_app(tmp_path, recording=True, monkeypatch=monkeypatch)
        old = app.transcriber
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")

        assert app.transcriber is old
        assert any("Finish" in n for n in app.tray.notifications)


class TestMemoryLogging:
    """Every model load and unload logs host PSS and VRAM (MCC-205)."""

    def test_switch_logs_load_and_unload(self, tmp_path, monkeypatch, caplog):
        caplog.set_level("INFO", logger="verbal_code")
        app = _make_app(tmp_path, monkeypatch=monkeypatch)
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v2")
        lines = [r.getMessage() for r in caplog.records
                 if r.getMessage().startswith("Memory ")]
        assert lines[0].startswith(
            "Memory after load: engine=parakeet model=nemo-parakeet-tdt-0.6b-v2 "
            "device=cpu daemon pss=")
        assert lines[0].endswith(" | worker none")  # MCC-240
        assert lines[1].startswith(
            "Memory after unload: engine=parakeet model=nemo-parakeet-tdt_ctc-110m")
        assert all("vram=" in line for line in lines)

    def test_failed_load_logs_the_unload(self, tmp_path, monkeypatch, caplog):
        caplog.set_level("INFO", logger="verbal_code")
        app = _make_app(tmp_path, fail_load=True, monkeypatch=monkeypatch)
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v2")
        lines = [r.getMessage() for r in caplog.records
                 if r.getMessage().startswith("Memory ")]
        assert [line.split(":")[0] for line in lines] == ["Memory after unload"]


class _Tracked:
    """Fake transcriber that logs load/unload into a shared event list."""

    supports_live_streaming = False

    def __init__(self, name, events, fail=False, on_load=None):
        self.name, self.events, self.fail, self.on_load = name, events, fail, on_load
        self.loaded = name == "old"

    def load_model(self):
        self.events.append(f"load {self.name}")
        if self.on_load:
            self.on_load()
        if self.fail:
            raise RuntimeError("out of memory")
        self.loaded = True

    def unload_model(self):
        self.events.append(f"unload {self.name}")
        self.loaded = False


def _switch_app(tmp_path, monkeypatch, fits, fail=False, on_load=None):
    import verbal_code.transcriber as transcriber_module

    events: list[str] = []
    app = _make_app(tmp_path)
    app.transcriber = _Tracked("old", events)
    app._switch_fits = lambda config, engine, model: (
        (True, "") if fits else (False, "512 MiB of VRAM free, ~2870 MiB needed"))
    new = _Tracked("new", events, fail=fail, on_load=on_load)
    monkeypatch.setattr(transcriber_module, "create_transcriber", lambda c: new)
    return app, new, events


class TestSwitchOrdering:
    """MCC-209: never hold two models when they don't both fit."""

    def test_fitting_models_load_beside_the_old_one(self, tmp_path, monkeypatch):
        app, new, events = _switch_app(tmp_path, monkeypatch, fits=True)
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")
        assert events == ["load new", "unload old"]
        assert app.transcriber is new

    def test_a_switch_to_transcribe_cpp_always_unloads_first(
            self, tmp_path, monkeypatch):
        # MCC-241: even when both would fit.
        app, new, events = _switch_app(tmp_path, monkeypatch, fits=True)
        app._switch_model("transcribe_cpp", "parakeet-tdt-0.6b-v2")
        assert events == ["unload old", "load new"]
        assert app.transcriber is new

    def test_a_switch_from_transcribe_cpp_always_unloads_first(
            self, tmp_path, monkeypatch):
        app, new, events = _switch_app(tmp_path, monkeypatch, fits=True)
        app.config = {"stt": {"engine": "transcribe_cpp"}}
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v2")
        assert events == ["unload old", "load new"]

    def test_a_dictation_during_a_transcribe_cpp_switch_keeps_the_old_model(
            self, tmp_path, monkeypatch):
        # The MCC-44 guard on the unload-first path: a dictation that
        # starts while the new model loads cancels the switch.
        def start_dictation():
            app._recording = True

        app, new, events = _switch_app(tmp_path, monkeypatch, fits=True,
                                       on_load=start_dictation)
        old = app.transcriber
        app._switch_model("transcribe_cpp", "parakeet-tdt-0.6b-v2")
        assert app.transcriber is old and old.loaded
        assert events == ["unload old", "load new", "unload new", "load old"]
        assert app.config["stt"]["engine"] == "parakeet"

    def test_not_fitting_unloads_the_old_one_first(self, tmp_path, monkeypatch, caplog):
        caplog.set_level("INFO", logger="verbal_code")
        app, new, events = _switch_app(tmp_path, monkeypatch, fits=False)
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")
        assert events == ["unload old", "load new"]
        assert app.transcriber is new
        assert app.config["stt"]["parakeet"]["model"] == "nemo-parakeet-tdt-0.6b-v3"
        assert app._model_ready.is_set()
        assert app.tray.notifications[-1] == (
            "Now using parakeet (nemo-parakeet-tdt-0.6b-v3)")
        assert any("unloading the current model first" in r.getMessage()
                   for r in caplog.records)
        memory = [r.getMessage().split(":")[0] for r in caplog.records
                  if r.getMessage().startswith("Memory ")]
        assert memory == ["Memory after unload", "Memory after load"]

    def test_failed_load_restores_the_previous_model(self, tmp_path, monkeypatch):
        app, new, events = _switch_app(tmp_path, monkeypatch, fits=False, fail=True)
        old = app.transcriber
        before = yaml.safe_dump(app.config)
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")
        assert events == ["unload old", "load new", "unload new", "load old"]
        assert app.transcriber is old and old.loaded
        assert yaml.safe_dump(app.config) == before  # config unchanged
        assert not (tmp_path / "config.yaml").exists()
        assert app.tray.states[-1] == "error"
        assert app.tray.notifications[-1] == "Model switch failed — check logs"
        assert app._model_ready.is_set()

    def test_dictation_during_unload_first_finishes_on_the_old_model(
        self, tmp_path, monkeypatch
    ):
        holder = {}

        def dictation_starts():
            # Dictations wait for the model while the switch has none loaded.
            assert not holder["app"]._model_ready.is_set()
            holder["app"]._recording = True

        app, new, events = _switch_app(tmp_path, monkeypatch, fits=False,
                                       on_load=dictation_starts)
        holder["app"] = app
        old = app.transcriber
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")
        assert events == ["unload old", "load new", "unload new", "load old"]
        assert app.transcriber is old and old.loaded
        assert app.config["stt"]["parakeet"]["model"] == "nemo-parakeet-tdt_ctc-110m"
        assert app._model_ready.is_set()
        assert "cancelled" in app.tray.notifications[-1]

    def test_released_model_is_not_reloaded_by_a_failed_switch(
        self, tmp_path, monkeypatch
    ):
        app, new, events = _switch_app(tmp_path, monkeypatch, fits=False, fail=True)
        app.transcriber.loaded = False
        app._released = True
        app._model_ready.clear()
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")
        assert events == ["load new", "unload new"]
        assert app._released and not app._model_ready.is_set()

    def test_busy_at_start_never_unloads(self, tmp_path, monkeypatch):
        app, new, events = _switch_app(tmp_path, monkeypatch, fits=False)
        app._processing = True  # released, still transcribing
        app._switch_model("parakeet", "nemo-parakeet-tdt-0.6b-v3")
        assert events == []
        assert "cancelled" in app.tray.notifications[-1]


class TestSwitchFits:
    GiB = 1024 ** 3

    @pytest.fixture
    def probes(self, monkeypatch):
        from verbal_code import memstats

        state = {"avail": 10 * self.GiB}
        monkeypatch.setattr(memstats, "mem_available", lambda: state["avail"])
        return state

    def test_enough_ram_fits(self, probes):
        from verbal_code.app import switch_fits

        assert switch_fits({}, "parakeet", "nemo-parakeet-tdt-0.6b-v3") == (True, "")

    def test_short_ram_does_not_fit(self, probes):
        from verbal_code.app import switch_fits

        probes["avail"] = 512 * 1024 ** 2
        fits, why = switch_fits({}, "parakeet", "nemo-parakeet-tdt-0.6b-v2")
        assert not fits and "RAM available" in why

    def test_unknown_figures_count_as_fitting(self, probes):
        from verbal_code.app import switch_fits

        probes["avail"] = None
        assert switch_fits({}, "parakeet", "nemo-parakeet-tdt-0.6b-v2")[0]


def test_model_footprint_scales_with_size():
    from verbal_code.transcriber import model_footprint

    small, _ = model_footprint("parakeet", "nemo-parakeet-tdt_ctc-110m", False)
    parakeet, no_vram = model_footprint("parakeet", "nemo-parakeet-tdt-0.6b-v2", False)
    assert 1000 * 1024**2 < parakeet < 1500 * 1024**2 and small < parakeet
    assert no_vram == 0


def test_mem_available_reads_meminfo(tmp_path):
    from verbal_code import memstats

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       16252000 kB\nMemAvailable:   10700000 kB\n")
    assert memstats.mem_available(str(meminfo)) == 10700000 * 1024
    assert memstats.mem_available(str(tmp_path / "missing")) is None
