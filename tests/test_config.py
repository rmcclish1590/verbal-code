import contextlib
import logging
import os
import sys

import pytest

from verbal_code import app
from verbal_code.app import load_config, main, validate_config


class TestLoadConfig:
    def test_loads_from_explicit_path(self, tmp_path):
        cfg_file = tmp_path / "test.yaml"
        cfg_file.write_text("hotkey:\n  key: x\n")
        config = load_config(str(cfg_file))
        assert config["hotkey"]["key"] == "x"

    def test_returns_empty_dict_when_no_config(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOME", str(tmp_path))
        config = load_config(str(tmp_path / "nonexistent.yaml"))
        assert config == {}

    def test_explicit_path_takes_priority(self, tmp_path):
        cfg1 = tmp_path / "first.yaml"
        cfg1.write_text("stt:\n  engine: whisper\n")
        cfg2 = tmp_path / "second.yaml"
        cfg2.write_text("stt:\n  engine: vosk\n")
        config = load_config(str(cfg1))
        assert config["stt"]["engine"] == "whisper"

    def test_empty_yaml_returns_empty_dict(self, tmp_path):
        cfg_file = tmp_path / "empty.yaml"
        cfg_file.write_text("")
        config = load_config(str(cfg_file))
        assert config == {}


class TestValidateConfig:
    def test_warns_on_unknown_sections(self, caplog):
        config = {"hotkey": {}, "stt": {"engine": "whisper"}, "audio": {}, "bogus": {}}
        with caplog.at_level("WARNING"), contextlib.suppress(SystemExit):
            validate_config(config)
        assert "Unknown config sections" in caplog.text
        assert "bogus" in caplog.text

    def test_warns_on_missing_required_sections(self, caplog):
        config = {"stt": {"engine": "whisper"}}
        with caplog.at_level("WARNING"), contextlib.suppress(SystemExit):
            validate_config(config)
        assert "Missing config section" in caplog.text

    def test_unknown_engine_is_rejected(self, caplog):
        """MCC-45: a typo'd engine must fail fast, not silently use whisper."""
        config = {"hotkey": {}, "stt": {"engine": "wisper"}, "audio": {}}
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config(config)
        assert "stt.engine" in caplog.text
        assert "'whisper', 'parakeet', 'sherpa', 'moonshine', 'vosk'" in caplog.text
        assert "wisper" in caplog.text

    def test_whisper_rejects_non_16k_sample_rate(self):
        config = {
            "hotkey": {},
            "stt": {"engine": "whisper"},
            "audio": {"sample_rate": 48000},
        }
        with pytest.raises(SystemExit):
            validate_config(config)

    @pytest.mark.parametrize("engine", ["parakeet", "sherpa"])
    def test_new_engines_are_accepted(self, engine):
        validate_config({"hotkey": {}, "stt": {"engine": engine}, "audio": {}})

    def test_missing_engine_package_names_the_pip_package(self, caplog, monkeypatch):
        import importlib

        real_import = importlib.import_module

        def fake_import(name, *args, **kwargs):
            if name == "sherpa_onnx":
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(importlib, "import_module", fake_import)
        config = {"hotkey": {}, "stt": {"engine": "sherpa"}, "audio": {}}
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config(config)
        assert "pip install sherpa-onnx" in caplog.text

    def test_parakeet_accepts_resampled_capture_rates(self):
        config = {
            "hotkey": {},
            "stt": {"engine": "parakeet"},
            "audio": {"sample_rate": 48000},
        }
        validate_config(config)

    def test_parakeet_rejects_unsupported_sample_rate(self, caplog):
        config = {
            "hotkey": {},
            "stt": {"engine": "parakeet"},
            "audio": {"sample_rate": 96000},
        }
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config(config)
        assert "parakeet" in caplog.text

    def test_whisper_accepts_16k_sample_rate(self):
        config = {
            "hotkey": {},
            "stt": {"engine": "whisper"},
            "audio": {"sample_rate": 16000},
        }
        validate_config(config)


class TestNumericConfigValidation:
    """Numeric config values are bounds-checked at startup (MCC-8)."""

    @staticmethod
    def _config(**overrides):
        config = {
            "hotkey": {},
            "stt": {"engine": "whisper", "whisper": {}},
            "audio": {"sample_rate": 16000},
            "injection": {},
            "vad": {},
        }
        for dotted, value in overrides.items():
            section, key = dotted.rsplit("__", 1)
            target = config
            for part in section.split("__"):
                target = target.setdefault(part, {})
            target[key] = value
        return config

    def test_valid_config_passes(self):
        validate_config(
            self._config(
                audio__chunk_size=1024,
                stt__whisper__beam_size=5,
                stt__whisper__batch_size=8,
                injection__delay_ms=0,
                vad__trim_threshold_db=-40.0,
            )
        )

    @pytest.mark.parametrize(
        "overrides",
        [
            {"audio__sample_rate": "16000"},  # string, not int
            {"audio__sample_rate": True},  # bool is not a count
            {"audio__sample_rate": 4000},  # below range
            {"audio__channels": 0},
            {"audio__chunk_size": 63},
            {"audio__chunk_size": 10**9},  # resource exhaustion
            {"audio__chunk_size": 1024.5},  # float for int field
            {"audio__max_seconds": -1},
            {"audio__max_seconds": "forever"},
            {"audio__release_tail_ms": -1},
            {"audio__release_tail_ms": 2001},
            {"audio__release_tail_ms": "short"},
            {"stt__cpu_threads": 0},
            {"stt__cpu_threads": 1000},
            {"stt__cpu_threads": 2.5},
            {"stt__whisper__beam_size": 0},
            {"stt__whisper__beam_size": 100},
            {"stt__whisper__batch_size": 0},
            {"injection__delay_ms": -1},
            {"injection__delay_ms": 5000},
            {"vad__trim_threshold_db": 3},  # positive dBFS is nonsense
            {"vad__trim_threshold_db": "loud"},
        ],
    )
    def test_bad_values_exit(self, overrides):
        with pytest.raises(SystemExit):
            validate_config(self._config(**overrides))

    @pytest.mark.parametrize("tail", [0, 300, 2000, 150.5])
    def test_release_tail_in_range_passes(self, tail):
        validate_config(self._config(audio__release_tail_ms=tail))

    @pytest.mark.parametrize("marker", ["-", "\u2022", "*"])
    def test_bullet_markers_pass(self, marker):
        validate_config(self._config(injection__bullet_marker=marker))

    @pytest.mark.parametrize("marker", ["", "->", "- ", None, 1, ["-"]])
    def test_other_bullet_markers_exit(self, marker, caplog):
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config(self._config(injection__bullet_marker=marker))
        assert "injection.bullet_marker must be one of" in caplog.text

    @pytest.mark.parametrize("mode", ["paste", "type"])
    def test_multiline_modes_pass(self, mode):
        validate_config(self._config(injection__multiline=mode))

    @pytest.mark.parametrize("mode", ["", "Paste", "clipboard", None, True, 0])
    def test_other_multiline_modes_exit(self, mode, caplog):
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config(self._config(injection__multiline=mode))
        assert "injection.multiline must be one of" in caplog.text

    def test_cpu_threads_in_range_passes(self):
        validate_config(self._config(stt__cpu_threads=6))

    def test_missing_values_use_defaults(self):
        validate_config({"stt": {"engine": "whisper"}, "audio": {}, "hotkey": {}})

    def test_error_names_the_offending_key(self, caplog):
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config(self._config(stt__whisper__beam_size=100))
        assert "stt.whisper.beam_size" in caplog.text


class TestSetupLogging:
    """logging.file is sanitized before reaching FileHandler (MCC-9)."""

    @pytest.fixture(autouse=True)
    def _restore_root_logger(self):
        root = logging.getLogger()
        saved = (root.handlers[:], root.level)
        yield
        for handler in root.handlers[:]:
            if handler not in saved[0]:
                handler.close()
        root.handlers, root.level = saved

    @staticmethod
    def _file_handlers():
        root = logging.getLogger()
        return [h for h in root.handlers if isinstance(h, logging.FileHandler)]

    def test_valid_path_adds_file_handler(self, tmp_path):
        log_file = tmp_path / "app.log"
        app.setup_logging({"logging": {"file": str(log_file)}})
        handlers = self._file_handlers()
        assert len(handlers) == 1
        assert handlers[0].baseFilename == str(log_file)

    def test_tilde_is_expanded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        app.setup_logging({"logging": {"file": "~/app.log"}})
        handlers = self._file_handlers()
        assert len(handlers) == 1
        assert handlers[0].baseFilename == str(tmp_path / "app.log")

    def test_missing_parent_directory_degrades_to_console(self, tmp_path, capsys):
        log_file = tmp_path / "nonexistent" / "app.log"
        app.setup_logging({"logging": {"file": str(log_file)}})
        assert self._file_handlers() == []
        assert "does not exist" in capsys.readouterr().err

    def test_symlink_is_refused(self, tmp_path, capsys):
        target = tmp_path / "target.log"
        target.write_text("")
        link = tmp_path / "link.log"
        link.symlink_to(target)
        app.setup_logging({"logging": {"file": str(link)}})
        assert self._file_handlers() == []
        assert "symlink" in capsys.readouterr().err

    def test_directory_is_refused(self, tmp_path, capsys):
        app.setup_logging({"logging": {"file": str(tmp_path)}})
        assert self._file_handlers() == []
        assert "directory" in capsys.readouterr().err

    def test_no_file_configured_is_console_only(self):
        app.setup_logging({})
        assert self._file_handlers() == []

    def test_log_file_is_owner_only(self, tmp_path):
        log_file = tmp_path / "app.log"
        app.setup_logging({"logging": {"file": str(log_file)}})
        assert (log_file.stat().st_mode & 0o777) == 0o600


class TestMainValidatesBeforeTestModes:
    """validate_config must run before the diagnostic modes (MCC-6)."""

    @pytest.fixture(autouse=True)
    def _isolate(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOME", str(tmp_path))

    @pytest.mark.parametrize(
        "flag", ["--test-audio", "--test-transcribe", "--test-inject"]
    )
    def test_test_modes_run_after_validation(self, monkeypatch, flag):
        runner = "_run" + flag.replace("--", "_").replace("-", "_")
        monkeypatch.setattr("sys.argv", ["verbal-code", flag])
        monkeypatch.setattr(app, "validate_config", lambda config: sys.exit(1))
        monkeypatch.setattr(
            app,
            runner,
            lambda config: pytest.fail(f"{runner} ran before validate_config"),
        )
        with pytest.raises(SystemExit):
            main()

    def test_list_devices_skips_validation(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["verbal-code", "--list-devices"])
        monkeypatch.setattr(
            app,
            "validate_config",
            lambda config: pytest.fail("validate_config ran for --list-devices"),
        )
        monkeypatch.setattr(app, "_run_list_devices", lambda: None)
        with pytest.raises(SystemExit):
            main()


class TestTemplatePresets:
    """The shipped config.yaml and its documented live-streaming preset
    both validate (MCC-123)."""

    @staticmethod
    def _template():
        import os

        path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
        return load_config(path)

    def test_template_defaults_to_parakeet_push_to_talk(self):
        config = self._template()
        validate_config(config)
        assert config["stt"]["engine"] == "parakeet"
        assert config["stt"]["streaming_enabled"] is False
        assert "cpu_threads" not in config["stt"]  # unset = physical cores

    def test_live_streaming_preset_validates(self):
        config = self._template()
        config["stt"]["engine"] = "sherpa"
        config["stt"]["streaming_enabled"] = True
        config["stt"]["cpu_threads"] = 6
        config["stt"]["sherpa"]["model"] = (
            "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25"
        )
        validate_config(config)


class TestWhisperDeviceConfig:
    """MCC-197: stt.whisper.device / compute_type / device_index."""

    def _config(self, **whisper):
        return {"hotkey": {}, "stt": {"engine": "whisper", "whisper": whisper},
                "audio": {}}

    @pytest.mark.parametrize("device", ["auto", "cpu", "cuda"])
    def test_known_devices_pass(self, device):
        validate_config(self._config(device=device))

    @pytest.mark.parametrize("device", ["gpu", "rocm", "CUDA", 0])
    def test_unknown_device_is_rejected(self, device, caplog):
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config(self._config(device=device))
        assert "stt.whisper.device" in caplog.text
        assert "'cuda' for AMD ROCm" in caplog.text

    def test_unknown_compute_type_is_rejected(self, caplog):
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config(self._config(compute_type="fp16"))
        assert "stt.whisper.compute_type" in caplog.text

    @pytest.mark.parametrize("compute_type", ["auto", "int8", "float16"])
    def test_known_compute_types_pass(self, compute_type):
        validate_config(self._config(compute_type=compute_type))

    @pytest.mark.parametrize("index", [-1, 64, "0", True])
    def test_bad_device_index_is_rejected(self, index):
        with pytest.raises(SystemExit):
            validate_config(self._config(device_index=index))

    def test_device_index_in_range_passes(self):
        validate_config(self._config(device_index=1))


class TestCt2Allocator:
    """MCC-198: stt.whisper.ct2_allocator reaches CTranslate2."""

    def _write(self, tmp_path, allocator):
        path = tmp_path / "config.yaml"
        path.write_text(
            "hotkey: {}\naudio: {}\nstt:\n  engine: whisper\n  whisper:\n"
            f"    ct2_allocator: {allocator}\n"
        )
        return path

    def test_set_before_faster_whisper_is_imported(self, tmp_path, monkeypatch):
        import importlib

        from verbal_code import app

        # setenv first so the undo restores "unset" after main() exports it.
        monkeypatch.setenv("CT2_CUDA_ALLOCATOR", "placeholder")
        monkeypatch.delenv("CT2_CUDA_ALLOCATOR")
        path = self._write(tmp_path, "cuda_malloc_async")
        seen: dict[str, object] = {}
        real_import = importlib.import_module

        def spy(name, *args, **kwargs):
            if name in ("faster_whisper", "ctranslate2") and name not in seen:
                seen[name] = os.environ.get("CT2_CUDA_ALLOCATOR")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(importlib, "import_module", spy)
        monkeypatch.setattr(app, "_run_test_inject", lambda config: None)
        monkeypatch.setattr("sys.argv", ["verbal-code", "-c", str(path),
                                         "--test-inject"])
        with pytest.raises(SystemExit) as exit_info:
            main()
        assert exit_info.value.code == 0
        assert seen["faster_whisper"] == "cuda_malloc_async"

    def test_exported_variable_wins(self, monkeypatch):
        from verbal_code.app import apply_ct2_environment

        env = {"CT2_CUDA_ALLOCATOR": "cub_caching"}
        apply_ct2_environment(
            {"stt": {"whisper": {"ct2_allocator": "cuda_malloc_async"}}}, env)
        assert env["CT2_CUDA_ALLOCATOR"] == "cub_caching"

    def test_null_leaves_the_environment_alone(self):
        from verbal_code.app import apply_ct2_environment

        env: dict[str, str] = {}
        apply_ct2_environment({"stt": {"whisper": {"ct2_allocator": None}}}, env)
        assert env == {}

    def test_unknown_allocator_is_rejected(self, caplog):
        config = {"hotkey": {}, "audio": {},
                  "stt": {"engine": "whisper", "whisper": {"ct2_allocator": "x"}}}
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config(config)
        assert "ct2_allocator" in caplog.text


def test_allocator_does_not_leak_between_tests():
    assert os.environ.get("CT2_CUDA_ALLOCATOR") != "cuda_malloc_async"


class TestGpuRequired:
    """stt.whisper.gpu_required (MCC-206)."""

    @pytest.mark.parametrize("value", ["yes", 1, None, "true"])
    def test_non_boolean_exits(self, value, caplog):
        cfg = {"stt": {"engine": "whisper", "whisper": {"gpu_required": value}}}
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config(cfg)
        assert "stt.whisper.gpu_required must be true or false" in caplog.text

    def test_contradicting_cpu_device_exits(self, caplog):
        cfg = {"stt": {"engine": "whisper",
                       "whisper": {"gpu_required": True, "device": "cpu"}}}
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config(cfg)
        assert "device" in caplog.text

    @pytest.mark.parametrize("whisper", [{}, {"gpu_required": False},
                                         {"gpu_required": True, "device": "auto"}])
    def test_valid_or_missing_loads(self, whisper):
        validate_config({"stt": {"engine": "whisper", "whisper": whisper}})


class TestOnnxOptions:
    """stt.onnx.cpu_mem_arena / mem_pattern (MCC-211)."""

    @pytest.mark.parametrize("onnx", [{"cpu_mem_arena": "no"}, {"mem_pattern": 0},
                                      "off"])
    def test_non_boolean_exits(self, onnx, caplog):
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config({"stt": {"engine": "whisper", "onnx": onnx}})
        assert "stt.onnx" in caplog.text

    @pytest.mark.parametrize("onnx", [None, {}, {"cpu_mem_arena": False},
                                      {"cpu_mem_arena": True, "mem_pattern": False}])
    def test_valid_or_missing_loads(self, onnx):
        cfg = {"stt": {"engine": "whisper"}}
        if onnx is not None:
            cfg["stt"]["onnx"] = onnx
        validate_config(cfg)


class TestRocmHipblaslt:
    """stt.whisper.rocm_hipblaslt (MCC-211): opt-in rocBLAS without hipBLASLt."""

    def test_false_exports_the_variable(self):
        from verbal_code.app import apply_ct2_environment

        env: dict = {}
        apply_ct2_environment({"stt": {"whisper": {"rocm_hipblaslt": False}}}, env)
        assert env == {"ROCBLAS_USE_HIPBLASLT": "0"}

    @pytest.mark.parametrize("whisper", [{}, {"rocm_hipblaslt": True}])
    def test_default_and_true_leave_it_alone(self, whisper):
        from verbal_code.app import apply_ct2_environment

        env: dict = {}
        apply_ct2_environment({"stt": {"whisper": whisper}}, env)
        assert "ROCBLAS_USE_HIPBLASLT" not in env

    def test_exported_value_wins(self):
        from verbal_code.app import apply_ct2_environment

        env = {"ROCBLAS_USE_HIPBLASLT": "1"}
        apply_ct2_environment({"stt": {"whisper": {"rocm_hipblaslt": False}}}, env)
        assert env == {"ROCBLAS_USE_HIPBLASLT": "1"}

    def test_non_boolean_exits(self, caplog):
        with caplog.at_level("ERROR"), pytest.raises(SystemExit):
            validate_config({"stt": {"engine": "whisper",
                                     "whisper": {"rocm_hipblaslt": "no"}}})
        assert "rocm_hipblaslt" in caplog.text
