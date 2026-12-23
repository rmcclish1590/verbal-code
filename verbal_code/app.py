import argparse
import logging
import os
import signal
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, TextIO

import yaml

from verbal_code import APP_NAME, __version__

if TYPE_CHECKING:
    from verbal_code.live_text import LiveText

logger = logging.getLogger("verbal_code")

# Brief pause before injection gives the focused window time to settle after the
# hotkey release so modifiers are not misinterpreted as part of the typed text.
# Counted from the release (MCC-243): transcription usually takes longer than
# this, and the text is then typed without waiting again.
_PRE_INJECT_DELAY_SECONDS = 0.05

_KNOWN_CONFIG_SECTIONS = {
    "hotkey",
    "stt",
    "audio",
    "injection",
    "vad",
    "tray",
    "logging",
    "dictionary",
    "address",
}

# Single source of truth for the default hotkey, matching config.yaml and README.
DEFAULT_HOTKEY_MODIFIERS = ["super", "alt"]
DEFAULT_HOTKEY_KEY = "space"

_KNOWN_MODIFIERS = {"ctrl", "alt", "shift", "super", "meta"}

# Engines create_transcriber() can actually build; anything else would
# silently fall through to the whisper branch there.
_KNOWN_STT_ENGINES = (
    "whisper", "parakeet", "sherpa", "vosk", "transcribe_cpp",
)

# engine -> (importable module, pip package to suggest when it's missing)
_STT_ENGINE_PACKAGES: dict[str, tuple[str, str]] = {
    "whisper": ("faster_whisper", "faster-whisper"),
    "parakeet": ("onnx_asr", "onnx-asr[cpu,hub]"),
    "sherpa": ("sherpa_onnx", "sherpa-onnx"),
    "vosk": ("vosk", "vosk"),
    # Installed hash-checked by install.sh/update.sh (verbal_code.tcpp_wheels).
    "transcribe_cpp": ("transcribe_cpp", "transcribe-cpp"),
}

# Input rates onnx-asr resamples from for Parakeet (onnx_asr.utils.SampleRates).
_PARAKEET_SAMPLE_RATES = (8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000)


def _create_address_normalizer(config: dict, on_spelled=None):
    """Build the address ITN pass from ``config["address"]``, or None when
    it is disabled (MCC-188). ``on_spelled`` receives each term spelled out
    in an address, unless ``address.suggest_spelled_terms`` is off."""
    from verbal_code.address_itn import (
        DEFAULT_BEGIN_PHRASES,
        DEFAULT_END_PHRASES,
        AddressNormalizer,
    )

    cfg = config.get("address") or {}
    if not cfg.get("enabled", True):
        return None
    return AddressNormalizer(
        explicit=cfg.get("explicit", True),
        inferred=cfg.get("inferred", True),
        begin_phrases=cfg.get("begin_phrases") or DEFAULT_BEGIN_PHRASES,
        end_phrases=cfg.get("end_phrases") or DEFAULT_END_PHRASES,
        extra_tlds=cfg.get("extra_tlds") or (),
        on_spelled=on_spelled if cfg.get("suggest_spelled_terms", True) else None,
    )


def resolve_hotkey_config(config: dict) -> tuple[list[str], str]:
    """Return the saved (modifiers, key), or the defaults if unusable.

    A hand-edited or out-of-date config must never leave the app without a
    working hotkey, so anything malformed — modifiers that aren't a list of
    known modifier names, a key that isn't a non-empty string — falls back to
    the default combo with a warning instead of breaking startup.
    """
    hotkey_cfg = config.get("hotkey", {})
    modifiers = hotkey_cfg.get("modifiers", DEFAULT_HOTKEY_MODIFIERS)
    key = hotkey_cfg.get("key", DEFAULT_HOTKEY_KEY)

    valid_modifiers = (
        isinstance(modifiers, list)
        and len(modifiers) > 0
        and all(
            isinstance(m, str) and m.lower() in _KNOWN_MODIFIERS for m in modifiers
        )
    )
    valid_key = isinstance(key, str) and bool(key.strip())
    if not (valid_modifiers and valid_key):
        logger.warning(
            "Saved hotkey config is invalid (modifiers=%r, key=%r); "
            "falling back to the default %s+%s",
            modifiers,
            key,
            "+".join(DEFAULT_HOTKEY_MODIFIERS),
            DEFAULT_HOTKEY_KEY,
        )
        return list(DEFAULT_HOTKEY_MODIFIERS), DEFAULT_HOTKEY_KEY

    return [m.lower() for m in modifiers], key.strip().lower()

_shutdown = False


def _handle_signal(signum: int, frame: object) -> None:
    global _shutdown
    _shutdown = True


def _config_candidates(path: str | None = None) -> list[str]:
    """Return the ordered list of config file paths to search."""
    candidates: list[str] = []
    if path:
        candidates.append(path)
    candidates.append(os.path.expanduser("~/.config/verbal-code/config.yaml"))
    candidates.append(os.path.join(os.getcwd(), "config.yaml"))
    return candidates


def resolve_config_path(path: str | None = None) -> str | None:
    """Return the path to the first config file found, or ``None``."""
    for candidate in _config_candidates(path):
        if os.path.isfile(candidate):
            return candidate
    return None


def load_config(path: str | None = None) -> dict:
    """Load config from an explicit path, the XDG location, or the CWD.

    Search order:
    1. ``path`` (if provided)
    2. ``~/.config/verbal-code/config.yaml``
    3. ``./config.yaml``
    """
    for candidate in _config_candidates(path):
        if os.path.isfile(candidate):
            with open(candidate) as f:
                cfg = yaml.safe_load(f) or {}
            logger.debug("Loaded config from %s", candidate)
            return cfg

    logger.warning("No config file found, using defaults")
    return {}


def validate_config(config: dict) -> None:
    """Warn on unknown sections and verify the selected STT engine is installed.

    Exits with a non-zero status if the required STT library is missing, because
    the application cannot function at all without a transcription backend.
    """
    unknown = set(config.keys()) - _KNOWN_CONFIG_SECTIONS
    if unknown:
        logger.warning("Unknown config sections: %s", ", ".join(sorted(unknown)))

    for section in ("hotkey", "stt", "audio"):
        if section not in config:
            logger.warning("Missing config section '%s', using defaults", section)

    from verbal_code.transcriber import selected_engine

    engine = selected_engine(config)
    if engine not in _KNOWN_STT_ENGINES:
        logger.error(
            "stt.engine must be one of %s, got %r",
            ", ".join(f"'{e}'" for e in _KNOWN_STT_ENGINES),
            engine,
        )
        sys.exit(1)
    _assert_stt_engine_available(engine)
    _assert_numeric_values(config)
    _assert_whisper_device(config)
    _assert_tcpp_device(config)
    _assert_onnx_options(config)
    _assert_sample_rate_supported(engine, config)

    mode = config.get("hotkey", {}).get("mode", "hold")
    if mode not in ("hold", "toggle"):
        logger.error("hotkey.mode must be 'hold' or 'toggle', got %r", mode)
        sys.exit(1)
    _assert_address_config(config)
    _assert_injection_options(config)


def _assert_injection_options(config: dict) -> None:
    """Exit when an ``injection`` option isn't one of its allowed values."""
    from verbal_code.injector import BULLET_MARKERS, MULTILINE_MODES

    section = config.get("injection") or {}
    for key, allowed in (
        ("bullet_marker", BULLET_MARKERS),
        ("multiline", MULTILINE_MODES),
    ):
        if key in section and section[key] not in allowed:
            logger.error(
                "injection.%s must be one of %s, got %r",
                key, ", ".join(f'"{value}"' for value in allowed), section[key],
            )
            sys.exit(1)


_ONNX_BOOL_KEYS = ("cpu_mem_arena", "mem_pattern")


def _assert_onnx_options(config: dict) -> None:
    """``stt.onnx.cpu_mem_arena`` / ``mem_pattern`` must be booleans
    (MCC-211); missing keys use the measured defaults."""
    section = (config.get("stt") or {}).get("onnx")
    if section is None:
        return
    if not isinstance(section, dict):
        logger.error("stt.onnx must be a mapping, got %r", section)
        sys.exit(1)
    for key in _ONNX_BOOL_KEYS:
        if key in section and not isinstance(section[key], bool):
            logger.error("stt.onnx.%s must be true or false, got %r",
                         key, section[key])
            sys.exit(1)


_ADDRESS_BOOL_KEYS = ("enabled", "explicit", "inferred", "suggest_spelled_terms")
_ADDRESS_LIST_KEYS = ("begin_phrases", "end_phrases", "extra_tlds")


def _assert_address_config(config: dict) -> None:
    """Exit when the ``address`` section has a value the normalizer can't use."""
    section = config.get("address") or {}
    if not isinstance(section, dict):
        logger.error("address must be a mapping, got %r", section)
        sys.exit(1)
    for key in _ADDRESS_BOOL_KEYS:
        if key in section and not isinstance(section[key], bool):
            logger.error("address.%s must be true or false, got %r", key, section[key])
            sys.exit(1)
    for key in _ADDRESS_LIST_KEYS:
        value = section.get(key)
        if value is None:
            continue
        if not isinstance(value, list) or not all(
            isinstance(v, str) and v.strip() for v in value
        ):
            logger.error("address.%s must be a list of non-empty strings", key)
            sys.exit(1)
    for tld in section.get("extra_tlds") or []:
        if not tld.lstrip(".").isalpha():
            logger.error("address.extra_tlds entries must be letters, got %r", tld)
            sys.exit(1)


# (section path, key, expected type, min, max) — bounds are inclusive. Values
# outside these ranges either crash the subsystems or exhaust resources
# (e.g. a huge chunk_size or beam_size).
_BoundSpec = tuple[tuple[str, ...], str, "type | tuple", float, float]
_NUMERIC_CONFIG_BOUNDS: list[_BoundSpec] = [
    (("audio",), "sample_rate", int, 8000, 192000),
    (("audio",), "channels", int, 1, 8),
    (("audio",), "chunk_size", int, 64, 65536),
    (("audio",), "max_seconds", (int, float), 0, 86400),
    # Recording after the hotkey is released, in ms; 0 = none (MCC-247).
    (("audio",), "release_tail_ms", (int, float), 0, 2000),
    (("stt",), "cpu_threads", int, 1, 256),
    # null or 0 = never release (MCC-208).
    (("stt",), "release_after_idle_seconds", (int, float), 0, 7 * 86400),
    (("stt", "whisper"), "beam_size", int, 1, 20),
    (("stt", "whisper"), "batch_size", int, 1, 64),
    (("stt", "whisper"), "device_index", int, 0, 63),
    # Session threads with the model on the GPU (MCC-231): 2 matches the
    # library default's latency for a third of the CPU time.
    (("stt", "transcribe_cpp"), "n_threads", int, 1, 64),
    (("injection",), "delay_ms", int, 0, 1000),
    (("injection",), "clipboard_threshold", int, 0, 100000),
    (("vad",), "trim_threshold_db", (int, float), -120, 0),
    (("dictionary",), "fuzzy_threshold", (int, float), 0, 1),
]


# Numeric options where null means "off".
_NULLABLE_NUMERIC = frozenset({"stt.release_after_idle_seconds"})
# Numeric options that also take "auto" (a default per engine).
_AUTO_NUMERIC = frozenset({"stt.release_after_idle_seconds"})

#: Idle release per engine when stt.release_after_idle_seconds is "auto" or
#: absent (MCC-236). transcribe_cpp reloads in ~0.35 s (a fresh worker,
#: 0.58 s with the model file cold) and its idle release ends the worker,
#: which returns all of its RAM and VRAM. The others take 1.5-2.1 s to
#: reload, so they keep the model unless asked.
IDLE_RELEASE_DEFAULTS = {"transcribe_cpp": 60}


def idle_release_seconds(config: dict) -> float:
    """Seconds without a dictation before the model is released; 0 means
    never. An explicit number, null or 0 in the config always wins."""
    stt = config.get("stt") or {}
    value = stt.get("release_after_idle_seconds", "auto")
    if value == "auto":
        from verbal_code.transcriber import selected_engine

        return IDLE_RELEASE_DEFAULTS.get(selected_engine(config), 0)
    return value or 0


def _assert_numeric_values(config: dict) -> None:
    """Exit with a clear message when a numeric config value is unusable."""
    for path, key, expected, low, high in _NUMERIC_CONFIG_BOUNDS:
        section: object = config
        for part in path:
            section = section.get(part, {}) if isinstance(section, dict) else {}
        if not isinstance(section, dict) or key not in section:
            continue

        value = section[key]
        dotted = ".".join((*path, key))
        if value is None and dotted in _NULLABLE_NUMERIC:
            continue
        if value == "auto" and dotted in _AUTO_NUMERIC:
            continue
        kind = "an integer" if expected is int else "a number"
        if isinstance(value, bool) or not isinstance(value, expected):
            logger.error("%s must be %s, got %r", dotted, kind, value)
            sys.exit(1)
        if not low <= value <= high:
            logger.error(
                "%s is %s, outside the supported range %s to %s",
                dotted, value, low, high,
            )
            sys.exit(1)


def _assert_tcpp_device(config: dict) -> None:
    """``stt.transcribe_cpp.device`` is auto or cpu, ``gpu_required`` a
    boolean that needs auto (MCC-233)."""
    from verbal_code.transcriber import TCPP_DEVICES

    tcpp_cfg = (config.get("stt") or {}).get("transcribe_cpp") or {}
    device = tcpp_cfg.get("device", "auto")
    if device not in TCPP_DEVICES:
        logger.error("stt.transcribe_cpp.device must be one of %s, got %r",
                     ", ".join(f"'{v}'" for v in TCPP_DEVICES), device)
        sys.exit(1)
    required = tcpp_cfg.get("gpu_required", False)
    if not isinstance(required, bool):
        logger.error("stt.transcribe_cpp.gpu_required must be true or false, "
                     "got %r", required)
        sys.exit(1)
    if required and device == "cpu":
        logger.error("stt.transcribe_cpp.gpu_required is true but "
                     "stt.transcribe_cpp.device is 'cpu'; use 'auto'")
        sys.exit(1)


def _assert_whisper_device(config: dict) -> None:
    """Exit on a ``stt.whisper.device`` / ``compute_type`` CTranslate2
    doesn't know. ``cuda`` means an NVIDIA GPU (MCC-197, MCC-257)."""
    from verbal_code.transcriber import WHISPER_COMPUTE_TYPES, WHISPER_DEVICES

    whisper_cfg = (config.get("stt") or {}).get("whisper") or {}
    for key, allowed in (("device", WHISPER_DEVICES),
                         ("compute_type", WHISPER_COMPUTE_TYPES)):
        if key in whisper_cfg and whisper_cfg[key] not in allowed:
            logger.error(
                "stt.whisper.%s must be one of %s, got %r%s",
                key,
                ", ".join(f"'{v}'" for v in allowed),
                whisper_cfg[key],
                " ('cuda' is an NVIDIA GPU)" if key == "device" else "",
            )
            sys.exit(1)
    if "gpu_required" in whisper_cfg:
        required = whisper_cfg["gpu_required"]
        if not isinstance(required, bool):
            logger.error("stt.whisper.gpu_required must be true or false, got %r",
                         required)
            sys.exit(1)
        if required and whisper_cfg.get("device") == "cpu":
            logger.error("stt.whisper.gpu_required is true but stt.whisper.device "
                         "is 'cpu'; use 'auto' or 'cuda'")
            sys.exit(1)


def _assert_sample_rate_supported(engine: str, config: dict) -> None:
    """Exit if the configured capture rate cannot work with the STT engine.

    faster-whisper interprets raw numpy input as 16 kHz and does not resample,
    so any other capture rate produces silently garbled transcriptions.
    """
    sample_rate = config.get("audio", {}).get("sample_rate", 16000)
    if engine == "whisper" and sample_rate != 16000:
        logger.error(
            "audio.sample_rate is %d, but the whisper engine requires 16000. "
            "Set audio.sample_rate: 16000 (or switch to the parakeet engine).",
            sample_rate,
        )
        sys.exit(1)
    if engine == "transcribe_cpp" and sample_rate != 16000:
        logger.error(
            "audio.sample_rate is %d, but the transcribe_cpp engine requires "
            "16000. Set audio.sample_rate: 16000.", sample_rate,
        )
        sys.exit(1)
    if engine == "parakeet" and sample_rate not in _PARAKEET_SAMPLE_RATES:
        logger.error(
            "audio.sample_rate is %d, but the parakeet engine only accepts %s. "
            "Set audio.sample_rate: 16000.",
            sample_rate,
            ", ".join(str(r) for r in _PARAKEET_SAMPLE_RATES),
        )
        sys.exit(1)


def _assert_stt_engine_available(engine: str) -> None:
    """Exit with a helpful message if the required STT package is not installed."""
    import importlib

    module, pip_name = _STT_ENGINE_PACKAGES[engine]
    if engine == "transcribe_cpp":
        # Importing it starts the native runtime and probes Vulkan; finding
        # it is enough here, and the model load reports a broken install.
        import importlib.util

        if importlib.util.find_spec(module) is not None:
            return
        logger.error(
            "transcribe-cpp is not installed. Run ./update.sh (or "
            "%s -m verbal_code.tcpp_wheels ensure) to install the pinned, "
            "hash-checked wheels.", sys.executable,
        )
        sys.exit(1)
    try:
        importlib.import_module(module)
    except ImportError:
        logger.error(
            "%s is not installed. Install it with:\n"
            "  pip install %s\n"
            "Or run ./install.sh to set up everything.",
            pip_name,
            pip_name,
        )
        sys.exit(1)


_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def _resolve_log_file(path: object) -> str | None:
    """Return a usable log file path, or None if the value is unsafe.

    The path is user-controlled config; expanding ``~`` and refusing
    symlinks/directories keeps a crafted value from redirecting log writes
    onto an arbitrary file, and a missing parent directory becomes a warning
    instead of a FileHandler traceback.
    """
    resolved = os.path.expanduser(str(path))
    if os.path.islink(resolved):
        logger.warning("logging.file %r is a symlink; file logging disabled", path)
        return None
    if os.path.isdir(resolved):
        logger.warning("logging.file %r is a directory; file logging disabled", path)
        return None
    parent = os.path.dirname(resolved) or "."
    if not os.path.isdir(parent):
        logger.warning(
            "logging.file directory %r does not exist; file logging disabled", parent
        )
        return None
    return resolved


def setup_logging(config: dict) -> None:
    """Configure the root logger from the ``logging`` section of ``config``.

    Console logging is configured first so problems with ``logging.file``
    can be reported; an unusable file path degrades to console-only logging
    rather than aborting startup.
    """
    log_cfg = config.get("logging", {})
    level = log_cfg.get("level", "INFO").upper()

    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format=_LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stderr)],
        force=True,
    )
    # huggingface_hub's HTTP client logs every request of a model download
    # at INFO; keep only its warnings.
    for http_logger in ("httpx", "httpx2"):
        logging.getLogger(http_logger).setLevel(logging.WARNING)

    log_file = log_cfg.get("file")
    if not log_file:
        return
    resolved = _resolve_log_file(log_file)
    if resolved is None:
        return
    try:
        handler = logging.FileHandler(resolved)
    except OSError as exc:
        logger.warning("Cannot open logging.file %r: %s", log_file, exc)
        return
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    # The log file may capture transcript text when transcript logging is
    # enabled, so keep it readable by the owner only.
    try:
        os.chmod(resolved, 0o600)
    except OSError as exc:
        logger.warning("Could not restrict permissions on %r: %s", resolved, exc)
    logging.getLogger().addHandler(handler)


def _gpu_engines(config: dict) -> frozenset[str]:
    """Engines whose models run on the GPU here, for the tray's "(GPU)" /
    "(CPU)" labels: each GPU-capable engine (``gpu.GPU_CAPABLE_ENGINES``)
    whose ``device`` setting allows the GPU, when this machine has the GPU it
    needs: a Vulkan one, or for Whisper an NVIDIA one. A label only (MCC-197,
    MCC-210); imports no GPU library."""
    from verbal_code import gpu, vulkan

    stt = config.get("stt") or {}
    # The installer recorded a Vulkan GPU (MCC-232); an install that
    # predates that counts any hardware Vulkan driver.
    available = {"vulkan": vulkan.stamp_device() is not None
                 or gpu.vulkan_driver_present(),
                 "cuda": gpu.detect().recommended_backend == "cuda"}
    return frozenset(
        engine for engine in gpu.GPU_CAPABLE_ENGINES
        if available[gpu.GPU_RUNTIME[engine]]
        and (stt.get(engine) or {}).get("device", "auto") != "cpu"
    )


# Written the first time the tray suggests a GPU engine, so the hint shows
# once per install rather than on every start (MCC-210). uninstall.sh
# removes it with the rest of ~/.local/share/verbal-code.
GPU_SUGGESTION_MARKER = os.path.expanduser(
    "~/.local/share/verbal-code/gpu-suggestion-shown"
)


def suggest_gpu_engine(
    config: dict,
    tray: object,
    gpu_engines: frozenset[str],
    marker_path: str = GPU_SUGGESTION_MARKER,
) -> bool:
    """One tray notification per install when a CPU-only engine is selected
    on a machine whose GPU an engine could use. Never changes the config.
    Returns True when it notified."""
    from verbal_code import gpu
    from verbal_code.transcriber import current_selection

    engine, _ = current_selection(config)
    if engine in gpu.GPU_CAPABLE_ENGINES or not gpu_engines:
        return False
    if os.path.exists(marker_path):
        return False
    tray.notify(  # type: ignore[attr-defined]
        APP_NAME,
        f"Your GPU can run speech recognition; {engine} runs on the CPU. "
        "Pick a model "
        "marked (GPU) in the Model menu to use it (verbal-code --doctor has "
        "the command).",
    )
    try:
        os.makedirs(os.path.dirname(marker_path), exist_ok=True)
        with open(marker_path, "w") as f:
            f.write(f"{engine}\n")
    except OSError as exc:
        logger.warning("Could not record the GPU suggestion: %s", exc)
    logger.info("Suggested a GPU engine (the %s engine is CPU-only)", engine)
    return True


def _unload_quietly(
    transcriber: object, selection: tuple[str, str] | None = None,
    event: str = "after unload",
) -> None:
    """Release a transcriber's model; a failure here must not fail a switch.
    With ``selection`` (engine, model), log the memory left afterwards."""
    from verbal_code.memstats import trim_heap

    try:
        transcriber.unload_model()  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001 — best-effort memory release
        logger.warning("Could not unload transcriber: %s", exc)
    # Freed model memory stays in the allocator, so RSS sits near its peak
    # until it is handed back (MCC-208; ~810 MB for large-v3-turbo int8).
    trim_heap()
    if selection is not None:
        log_memory(event, selection, transcriber)


#: Engines a tray switch to or from always unloads first (MCC-241).
_UNLOAD_FIRST_ENGINES = frozenset({"transcribe_cpp"})


def switch_fits(config: dict, engine: str, model: str) -> tuple[bool, str]:
    """Whether ``engine``/``model`` (selected in ``config``) can load while
    the current model stays loaded (MCC-209): free VRAM for a GPU model,
    ``MemAvailable`` for the host side. Unknown figures count as fitting,
    which keeps today's load-then-swap order. Returns (fits, why not)."""
    from verbal_code import gpu, memstats
    from verbal_code.transcriber import model_footprint

    on_gpu = engine in _gpu_engines(config)
    host_need, vram_need = model_footprint(engine, model, on_gpu)
    mib = 1024 * 1024
    if on_gpu and vram_need:
        index = ((config.get("stt") or {}).get(engine) or {}).get("device_index", 0)
        device = next((d for d in gpu.detect().devices
                       if d.index == index and d.supported), None)
        free = device.vram_free if device is not None else None
        if free is not None and free < vram_need:
            return False, (f"{free // mib} MiB of VRAM free, "
                           f"~{vram_need // mib} MiB needed")
    available = memstats.mem_available()
    if available is not None and available < host_need:
        return False, (f"{available // mib} MiB of RAM available, "
                       f"~{host_need // mib} MiB needed")
    return True, ""


def device_label(transcriber: object) -> str:
    """"GPU" or "CPU": where the loaded model runs. Whisper (MCC-197) and
    transcribe_cpp (MCC-231) report a device; the other engines are
    CPU-only."""
    on_gpu = getattr(transcriber, "device", None) in ("cuda", "vulkan")
    return "GPU" if on_gpu else "CPU"


def log_memory(event: str, selection: tuple[str, str], transcriber: object) -> None:
    """One INFO line with the host PSS and VRAM of this process (the
    daemon) and of its speech worker, if one runs, after a model load or
    unload, a worker start or crash, and an idle release (MCC-205,
    MCC-240). Metadata only, never transcript content."""
    from verbal_code import memstats

    engine, model = selection
    device = getattr(transcriber, "device", None)
    if device not in ("cuda", "vulkan", "cpu"):
        device = "cpu"  # Whisper and transcribe_cpp report a device
    logger.info(
        "Memory %s: engine=%s model=%s device=%s daemon %s | %s",
        event, engine, model, device, memstats.snapshot().describe(),
        memstats.describe_workers(memstats.find_worker_pids(os.getpid())),
    )


def watch_memory(transcriber: object, selection: tuple[str, str]) -> None:
    """Have a transcriber that runs a worker process (transcribe_cpp,
    MCC-235) write the "Memory …" line when its worker starts outside an
    app-driven load (a GPU retry, a reload in a dictation) and when the
    worker crashes (MCC-240)."""
    if hasattr(transcriber, "on_memory_event"):
        transcriber.on_memory_event = (  # type: ignore[attr-defined]
            lambda event: log_memory(event, selection, transcriber))



def _is_ydotoold_missing(exc: BaseException) -> bool:
    """The injector's fixed message for a stopped ydotool daemon: safe to
    show, it never contains dictated text."""
    from verbal_code.injector import YDOTOOLD_HINT, InjectionError

    return isinstance(exc, InjectionError) and str(exc) == YDOTOOLD_HINT

@dataclass
class _Stopped:
    """A dictation whose capture has stopped (MCC-247)."""

    audio: object
    duration: float  # seconds of audio, the release tail included
    tail_s: float  # how much of it was recorded after the release
    live_tail: str = ""  # live engines: the flushed text, post-processed
    stream_failure: Exception | None = None  # the stream thread failed
    finalize_failure: Exception | None = None  # stream_finalize raised
    live: LiveText | None = None  # engines that stream fragments (MCC-256)
    stream_lost: bool = False  # the engine couldn't finish the stream


class VerbalCode:
    """Top-level application object that wires together all subsystems.

    Owns the audio capture, transcriber, text injector, hotkey listener, and
    system tray.  A dictation session records audio while the hotkey is held
    and transcribes it in a single batched pass on release.
    """

    MIN_AUDIO_SECONDS = 0.3
    # Recording accumulates float32 audio in memory (~3.8 MB/min); an
    # unattended toggle-mode session would otherwise grow without bound.
    DEFAULT_MAX_RECORD_SECONDS = 300.0

    def __init__(self, config: dict, config_path: str | None = None):
        # Deferred imports keep startup fast and avoid circular dependencies
        # at module load time — all subsystems import from each other indirectly.
        from verbal_code.audio import AudioCapture, release_tail_seconds
        from verbal_code.dictionary import DictionaryStore, default_dictionary_path
        from verbal_code.dictionary_corrector import (
            DEFAULT_FUZZY_THRESHOLD,
            DictionaryCorrector,
        )
        from verbal_code.hotkeys import create_hotkey_listener
        from verbal_code.injector import (
            DEFAULT_BULLET_MARKER,
            TextProcessor,
            create_injector,
        )
        from verbal_code.transcriber import create_transcriber, current_selection
        from verbal_code.tray import SystemTray, TrayState

        self._TrayState = TrayState
        self.config = config
        self._config_path = config_path or os.path.expanduser(
            "~/.config/verbal-code/config.yaml"
        )

        audio_cfg = config.get("audio", {})
        hotkey_cfg = config.get("hotkey", {})
        self._hotkey_mode: str = hotkey_cfg.get("mode", "hold")
        # Saved (or default) combo, validated once; every consumer — listener,
        # ready banner, hotkey editor — uses these so they can't disagree.
        self._hotkey_modifiers, self._hotkey_key = resolve_hotkey_config(config)
        stt_cfg = config.get("stt", {})
        tray_cfg = config.get("tray", {})
        vad_cfg = config.get("vad", {})

        # Dictated text can contain anything the user speaks (passwords,
        # personal details), so transcript content stays out of the logs
        # unless explicitly opted in; only metadata is logged by default.
        self._log_transcripts: bool = bool(
            config.get("logging", {}).get("log_transcripts", False)
        )

        # Energy-based trim of leading/trailing silence before batch
        # transcription. Whisper's built-in vad_filter would cope without it,
        # but Vosk receives the raw capture otherwise.
        self._trim_silence_enabled: bool = vad_cfg.get("trim_silence", True)
        self._trim_threshold_db: float = vad_cfg.get("trim_threshold_db", -40.0)

        # Live typing: transcribe_cpp types while the user speaks (MCC-256),
        # sherpa and vosk after each pause. Off by default: batch
        # transcription on hotkey release costs nothing while recording.
        self._streaming_enabled: bool = stt_cfg.get("streaming_enabled", False)

        self.capture = AudioCapture(
            sample_rate=audio_cfg.get("sample_rate", 16000),
            channels=audio_cfg.get("channels", 1),
            chunk_size=audio_cfg.get("chunk_size", 1024),
            device_index=audio_cfg.get("device"),
        )
        self.transcriber = create_transcriber(config)
        watch_memory(self.transcriber, current_selection(config))
        self.injector = create_injector(config)
        self.text_processor = TextProcessor(
            punctuation_commands=config.get("injection", {}).get(
                "punctuation_commands", True
            ),
            bullet_marker=config.get("injection", {}).get(
                "bullet_marker", DEFAULT_BULLET_MARKER
            ),
        )

        # Corrects known-mangled proper nouns/jargon/acronyms before
        # injection (MCC-55); reads the persisted term store from MCC-54. An
        # empty (or absent) dictionary is a no-op, so this changes nothing
        # for users who haven't added any terms.
        dictionary_cfg = config.get("dictionary", {})
        self._dictionary_enabled: bool = dictionary_cfg.get("enabled", True)
        self.dictionary_store = DictionaryStore(
            dictionary_cfg.get("path") or default_dictionary_path()
        )
        self.dictionary_corrector = DictionaryCorrector(
            self.dictionary_store,
            fuzzy_threshold=dictionary_cfg.get(
                "fuzzy_threshold", DEFAULT_FUZZY_THRESHOLD
            ),
        )
        self.address_normalizer = _create_address_normalizer(
            config,
            on_spelled=self._on_spelled_term if self._dictionary_enabled else None,
        )
        self.hotkey = create_hotkey_listener(
            modifiers=self._hotkey_modifiers,
            key=self._hotkey_key,
            on_activate=self._on_hotkey_pressed,
            on_deactivate=self._on_hotkey_released,
            on_error=self._on_hotkey_unavailable,
        )
        self._tray_enabled: bool = tray_cfg.get("enabled", True)
        from verbal_code.transcriber import (
            available_models,
            current_selection,
            installed_engines,
        )

        models = available_models(config)
        model_menu = [
            (engine, models[engine])
            for engine in installed_engines()
            if engine in models
        ]
        self.tray = SystemTray(
            on_quit=self._on_tray_quit,
            on_hotkeys=self._on_hotkeys_requested,
            on_dictionary=self._on_dictionary_requested,
            on_logging=self._on_logging_requested,
            notifications=tray_cfg.get("notifications", True),
            on_model_selected=self._on_model_requested,
            model_menu=model_menu,
            current_model=current_selection(config),
            gpu_engines=_gpu_engines(config),
        )
        self._model_switch_lock = threading.Lock()
        self._dictation_lock = threading.Lock()
        # A GPU retry after a low-VRAM fallback runs on its own thread
        # after a dictation; this keeps it to one at a time (MCC-206).
        self._gpu_retry_lock = threading.Lock()
        self._recording = False
        # True from hotkey release until the dictation's text is injected:
        # the transcriber is still in use even though recording has stopped.
        self._processing = False
        self._record_start: float = 0.0
        # Watchdog that stops a dictation left recording past
        # audio.max_seconds (0 disables the cap).
        self._max_record_seconds: float = audio_cfg.get(
            "max_seconds", self.DEFAULT_MAX_RECORD_SECONDS
        )
        self._max_record_timer: threading.Timer | None = None
        # Release tail (MCC-247): the microphone keeps recording this long
        # after the hotkey is released, so the last word, the capture block
        # in progress and the audio still in the sound pipeline (~105 ms
        # on PipeWire) reach the recording. A press during the tail ends it
        # early (_tail_cancel); _capture_free is clear while a stopped
        # dictation's stream is still open.
        self._release_tail_s: float = release_tail_seconds(config)
        self._tail_cancel = threading.Event()
        self._capture_free = threading.Event()
        self._capture_free.set()
        # A press that is waiting for the last dictation's tail to close
        # (_press_waiting), and whether the key was released meanwhile.
        self._press_waiting = False
        self._released_while_waiting = False

        # Idle release (MCC-208): unload the model after this many seconds
        # without a dictation; the next hotkey press reloads it while the
        # user speaks. None/0 = never.
        self._idle_release_seconds: float = idle_release_seconds(config)
        self._idle_timer: threading.Timer | None = None
        # Serializes every load/unload the app does outside a model switch
        # (idle release, reload), and a switch's unload of the old model.
        self._lifecycle_lock = threading.Lock()
        # Clear while the model is released or reloading; transcription and
        # the streaming loop wait on it.
        self._model_ready = threading.Event()
        self._model_ready.set()
        self._released = False
        self._reload_thread: threading.Thread | None = None
        # This dictation had to wait for (or start) a reload: logged with
        # its latency.
        self._dictation_reloaded = False
        # Can a new model load beside the current one? (MCC-209; injectable
        # so tests never run real GPU detection.)
        self._switch_fits = switch_fits

        self._stream_stop = threading.Event()
        self._stream_thread: threading.Thread | None = None
        # Set by the streaming thread when the engine raised; reported by
        # _finish_live_dictation.
        self._stream_failure: Exception | None = None
        # This dictation's text, for engines that stream fragments; None for
        # those that stream whole utterances.
        self._live_text: LiveText | None = None
        # Typing isn't possible until the release (this dictation).
        self._live_blocked = False
        # Live injection needs stream text the engine will never revise;
        # engines with revisable partials (Whisper) keep streaming log-only
        # and rely on batch transcription at release.
        self._live_injection: bool = (
            self._streaming_enabled and self.transcriber.supports_live_streaming
        )
        if self._streaming_enabled and not self._live_injection:
            logger.info(
                "stt.streaming_enabled is on, but the configured engine can't "
                "type while you speak (transcribe_cpp on a GPU, sherpa and "
                "vosk can); text is typed in one batch on hotkey release."
            )

    def start(self) -> None:
        """Load the model, start subsystems, and print the ready banner."""
        from verbal_code.gguf_models import GgufVerificationError
        from verbal_code.transcriber import GpuRequiredError, current_selection

        logger.info("Loading transcription model...")
        gpu_required_error: GpuRequiredError | None = None
        bad_model_file: GgufVerificationError | None = None
        try:
            self.transcriber.load_model()
        except GpuRequiredError as exc:
            # No CPU model on purpose; the first dictation tries the GPU
            # again. Keep running so the tray can say why (MCC-206).
            gpu_required_error = exc
        except GgufVerificationError as exc:
            # The file was removed; the first dictation downloads it again
            # (MCC-230).
            bad_model_file = exc
        log_memory("at startup", current_selection(self.config), self.transcriber)
        if self._tray_enabled:
            self.tray.start()
            suggest_gpu_engine(self.config, self.tray, _gpu_engines(self.config))
        if gpu_required_error is not None:
            self._report_gpu_required(gpu_required_error)
        elif bad_model_file is not None:
            self._report_bad_model_file(bad_model_file)
        else:
            self._refresh_device()
        self._report_gpu_fallback()
        self.hotkey.start()
        logger.info("Starting Verbal Code v%s", __version__)
        mods = "+".join(self._hotkey_modifiers)
        key = self._hotkey_key
        if self._hotkey_mode == "toggle":
            action = f"press {mods}+{key} to start/stop dictation"
        else:
            action = f"hold {mods}+{key} to dictate"
        print(f"{APP_NAME} v{__version__} ready \u2014 {action}")
        self._arm_idle_timer()
        if hasattr(self.transcriber, "warm_shaders"):
            threading.Thread(target=self._warm_shaders_if_mesa_changed,
                             args=(self.transcriber,), daemon=True,
                             name="shader-warmup").start()

    def _warm_shaders_if_mesa_changed(self, transcriber) -> None:
        """MCC-238: Mesa's shader cache is empty after a Mesa update. When
        the running Mesa isn't the one the last warm-up recorded in the
        stamp, warm it now, in the background, and record it. Never raises."""
        from verbal_code import shader_warmup, vulkan

        try:
            running = vulkan.mesa_version()
            recorded = vulkan.stamp_field(shader_warmup.STAMP_KEY)
            if running is None or running == recorded:
                return
            logger.info("Mesa %s differs from the warmed %s; warming the "
                        "Vulkan shaders", running, recorded or "(none)")
            if transcriber.warm_shaders():
                vulkan.set_stamp_field(shader_warmup.STAMP_KEY, running)
        except Exception as exc:  # noqa: BLE001 — a warm-up must never break the app
            logger.warning("Shader warm-up failed: %s", exc)

    def stop(self) -> None:
        """Gracefully shut down all subsystems."""
        self._cancel_idle_timer()
        self.hotkey.stop()
        self._join_stream_thread()
        if self._recording:
            self.capture.stop()
        if self._tray_enabled:
            self.tray.stop()
        # Release the model: for transcribe_cpp this ends the worker process
        # now rather than when the daemon exits (MCC-242).
        with self._lifecycle_lock:
            _unload_quietly(self.transcriber)
        logger.info("Shutting down")

    def _on_tray_quit(self) -> None:
        global _shutdown
        _shutdown = True

    def _on_hotkeys_requested(self) -> None:
        from verbal_code.hotkey_editor import HotkeyEditorWindow

        editor = HotkeyEditorWindow(
            gtk=self.tray._gtk,
            gdk=self.tray._gdk,
            current_modifiers=self._hotkey_modifiers,
            current_key=self._hotkey_key,
            config_path=self._config_path,
            on_save=self._on_hotkey_saved,
            on_recording_start=self.hotkey.stop,
            on_recording_stop=self.hotkey.start,
        )
        editor.show()

    def _on_hotkey_saved(self, modifiers: list[str], key: str) -> None:
        from verbal_code.hotkeys import create_hotkey_listener

        self.hotkey.stop()
        self.config.setdefault("hotkey", {})["modifiers"] = modifiers
        self.config["hotkey"]["key"] = key
        self._hotkey_modifiers, self._hotkey_key = modifiers, key
        self.hotkey = create_hotkey_listener(
            modifiers=modifiers,
            key=key,
            on_activate=self._on_hotkey_pressed,
            on_deactivate=self._on_hotkey_released,
            on_error=self._on_hotkey_unavailable,
        )
        self.hotkey.start()
        mods_str = "+".join(modifiers)
        logger.info("Hotkey updated to %s+%s", mods_str, key)
        self.tray.notify(APP_NAME, f"Hotkey changed to {mods_str}+{key}")

    def _on_hotkey_unavailable(self, message: str) -> None:
        """The hotkey listener can't read any keyboard: show why (MCC-219).
        Runs on the listener's thread."""
        tray = getattr(self, "tray", None)
        if tray is None:
            return
        tray.set_state(self._TrayState.ERROR)
        tray.notify(f"{APP_NAME}: hotkey not working", message)

    def _on_dictionary_requested(self) -> None:
        from verbal_code.dictionary_editor import DictionaryEditorWindow

        editor = DictionaryEditorWindow(gtk=self.tray._gtk, store=self.dictionary_store)
        editor.show()

    def _on_logging_requested(self) -> None:
        from verbal_code.log_viewer import LogViewerWindow

        log_path = self.config.get("logging", {}).get("file")
        if log_path:
            log_path = os.path.expanduser(log_path)
        viewer = LogViewerWindow(gtk=self.tray._gtk, log_path=log_path)
        viewer.show()

    def _on_model_requested(self, engine: str, model: str) -> None:
        """Tray callback: switch models off the GTK thread."""
        threading.Thread(
            target=self._switch_model, args=(engine, model), daemon=True
        ).start()

    def _switch_model(self, engine: str, model: str) -> None:
        """Load the requested engine/model, swap it in, and persist the choice.

        When both models fit in memory (MCC-209), the new one loads beside
        the old, which stays the fallback for a failed or cancelled switch
        (MCC-44, MCC-125). When they don't, the old one is unloaded first and
        reloaded if the new load fails or a dictation started meanwhile.
        """
        import copy

        from verbal_code.transcriber import (
            apply_selection,
            create_transcriber,
            selected_engine,
        )

        if self._recording:
            self.tray.notify(
                APP_NAME, "Finish the current dictation before switching models"
            )
            return
        if not self._model_switch_lock.acquire(blocking=False):
            # Another switch, or an idle release (MCC-208), holds the lock.
            self.tray.notify(
                APP_NAME, "The model is busy changing; try again in a moment"
            )
            return
        try:
            self.tray.set_state(self._TrayState.PROCESSING)
            self.tray.notify(APP_NAME, f"Loading {engine} ({model})...")
            # Build the new transcriber from a config copy so self.config only
            # changes if the swap actually commits below.
            new_config = copy.deepcopy(self.config)
            apply_selection(new_config, engine, model)
            transcriber = create_transcriber(new_config)
            watch_memory(transcriber, (engine, model))
            current = selected_engine(self.config)
            if _UNLOAD_FIRST_ENGINES & {engine, current}:
                # transcribe_cpp holds a Vulkan context (and, with MCC-235,
                # a worker process): never beside another model (MCC-241).
                fits, why = False, "transcribe_cpp never loads beside another model"
            else:
                fits, why = self._switch_fits(new_config, engine, model)
            if fits:
                done = self._switch_load_beside(engine, model, transcriber)
            else:
                logger.info("Switch to %s (%s): %s; unloading the current model "
                            "first", engine, model, why)
                done = self._switch_unload_first(engine, model, transcriber)
            if done:
                self._finish_switch(engine, model)
        except Exception as exc:
            logger.error("Model switch to %s (%s) failed: %s", engine, model, exc)
            self.tray.set_state(self._TrayState.ERROR)
            self.tray.notify(APP_NAME, "Model switch failed — check logs")
        finally:
            self._model_switch_lock.release()

    def _commit_switch(self, engine: str, model: str, transcriber: object):
        """Swap ``transcriber`` in unless a dictation is in progress: one
        started while the model was loading must finish on the transcriber
        it began with (MCC-44), including transcribing after release, since
        the old model is unloaded once the swap commits (MCC-125). Returns
        (previous transcriber, its selection), or None when busy."""
        from verbal_code.transcriber import apply_selection, current_selection

        with self._dictation_lock:
            if self._recording or self._processing:
                return None
            previous = self.transcriber
            previous_selection = current_selection(self.config)
            apply_selection(self.config, engine, model)
            self.transcriber = transcriber
            self._live_injection = (
                self._streaming_enabled and transcriber.supports_live_streaming
            )
            self._released = False
        return previous, previous_selection

    def _cancel_switch(self, engine: str, model: str) -> None:
        logger.info(
            "Dictation in progress during model load; switch to %s (%s) "
            "cancelled", engine, model,
        )
        self.tray.set_state(
            self._TrayState.LISTENING if self._recording
            else self._TrayState.PROCESSING
        )
        self.tray.notify(
            APP_NAME, "Dictation in progress — model switch cancelled, try again"
        )

    def _switch_load_beside(self, engine: str, model: str, transcriber) -> bool:
        """Both models fit: load the new one while the old stays loaded."""
        selection = (engine, model)
        try:
            transcriber.load_model()
        except Exception:
            # Free whatever loaded before failing.
            _unload_quietly(transcriber, selection)
            raise
        log_memory("after load", selection, transcriber)
        committed = self._commit_switch(engine, model, transcriber)
        if committed is None:
            _unload_quietly(transcriber, selection)
            self._cancel_switch(engine, model)
            return False
        previous, previous_selection = committed
        # The outgoing model stayed loaded until now as the fallback for
        # a failed or cancelled switch; nothing can be using it anymore.
        with self._lifecycle_lock:
            _unload_quietly(previous, previous_selection)
        self._model_ready.set()
        return True

    def _switch_unload_first(self, engine: str, model: str, transcriber) -> bool:
        """The models don't both fit (MCC-209): unload the old one, load the
        new one, and put the old one back if that fails or a dictation
        started meanwhile. Dictations wait on ``_model_ready`` throughout."""
        from verbal_code.transcriber import current_selection

        selection = (engine, model)
        with self._dictation_lock:
            if self._recording or self._processing:
                self._cancel_switch(engine, model)
                return False
            previous = self.transcriber
            previous_selection = current_selection(self.config)
            was_released = self._released
            self._model_ready.clear()
        try:
            with self._lifecycle_lock:
                if not was_released:
                    _unload_quietly(previous, previous_selection)
                try:
                    transcriber.load_model()
                except Exception:
                    _unload_quietly(transcriber, selection)
                    if not was_released:
                        self._restore_model(previous, previous_selection)
                    raise
            log_memory("after load", selection, transcriber)
            if self._commit_switch(engine, model, transcriber) is None:
                with self._lifecycle_lock:
                    _unload_quietly(transcriber, selection)
                    if not was_released:
                        self._restore_model(previous, previous_selection)
                self._cancel_switch(engine, model)
                return False
            return True
        finally:
            if not self._released:
                self._model_ready.set()

    def _restore_model(self, transcriber, selection: tuple[str, str]) -> None:
        """Reload the model an unload-first switch took out (MCC-209)."""
        logger.info("Reloading %s (%s) after the switch did not complete",
                    *selection)
        transcriber.load_model()
        log_memory("after reload", selection, transcriber)

    def _finish_switch(self, engine: str, model: str) -> None:
        # "auto" idle release follows the engine (MCC-236).
        self._idle_release_seconds = idle_release_seconds(self.config)
        self._arm_idle_timer()
        self._save_stt_selection(engine, model)
        self.tray.set_model(engine, model)
        self._refresh_device()
        self.tray.set_state(self._TrayState.IDLE)
        self.tray.notify(APP_NAME, f"Now using {engine} ({model})")
        self._report_gpu_fallback()
        logger.info("Switched STT to %s (%s)", engine, model)

    def _save_stt_selection(self, engine: str, model: str) -> None:
        """Persist the engine/model choice to the config file."""
        from verbal_code.config_store import update_config
        from verbal_code.transcriber import apply_selection

        try:
            update_config(
                self._config_path,
                lambda cfg: apply_selection(cfg, engine, model),
            )
            logger.info("STT selection saved to %s", self._config_path)
        except Exception as exc:
            logger.warning("Could not persist model choice: %s", exc)

    def _on_hotkey_pressed(self) -> None:
        """Dispatch a hotkey press according to hotkey.mode.

        Hold mode starts recording (release stops it); toggle mode starts on
        one press and stops on the next, so long dictations don't require
        holding the chord.
        """
        if self._hotkey_mode == "toggle" and self._recording:
            self._on_dictation_stop()
        else:
            self._on_dictation_start()

    def _on_hotkey_released(self) -> None:
        if self._hotkey_mode == "hold":
            self._on_dictation_stop()

    def _on_dictation_start(self) -> None:
        """Start a dictation. If the last dictation's release tail is still
        recording, end it now and wait for its capture to close: its audio
        up to this press is kept, and only one stream is ever open
        (MCC-247). The wait happens outside _dictation_lock, because a live
        engine's stream can be waiting for a model reload that needs that
        lock before it reports the model ready."""
        with self._dictation_lock:
            if self._press_waiting:
                self._repress_while_waiting()
                return
            if self._recording:
                return
            if self._capture_free.is_set():
                self._begin_recording()
                return
            self._press_waiting = True
            self._released_while_waiting = False
            self._tail_cancel.set()
        self._capture_free.wait()
        with self._dictation_lock:
            self._press_waiting = False
            if self._released_while_waiting:
                logger.info("Hotkey released before the last dictation's "
                            "release tail closed; nothing recorded")
                return
            if not self._recording:
                self._begin_recording()

    def _repress_while_waiting(self) -> None:
        """Under _dictation_lock: another press while one waits for the last
        tail. In hold mode the key is down again, so the waiting press goes
        ahead; in toggle mode each press flips start/stop."""
        if self._hotkey_mode == "toggle":
            self._released_while_waiting = not self._released_while_waiting
        else:
            self._released_while_waiting = False

    def _begin_recording(self) -> None:
        """Under _dictation_lock, with the capture free: start recording."""
        self._recording = True
        self._record_start = time.monotonic()
        self._cancel_idle_timer()
        self._dictation_reloaded = False
        # A released model starts reloading now, while the user speaks
        # (MCC-208); the audio buffers meanwhile.
        self._start_reload_if_released()
        self.text_processor.reset()
        self.transcriber.reset()
        self.capture.start()
        # Streaming only runs when its text can be injected live. For
        # engines with revisable partials (Whisper) it would re-transcribe
        # the whole session every interval — O(n²) CPU — to produce
        # nothing but debug logs, so the batch pass on release covers
        # them instead (MCC-42).
        if self._live_injection:
            self._stream_failure = None
            self._live_blocked = False
            self._live_text = (
                self._new_live_text()
                if getattr(self.transcriber, "stream_yields_fragments", False)
                else None)
            self._stream_stop.clear()
            self._stream_thread = threading.Thread(
                target=self._streaming_loop, daemon=True
            )
            self._stream_thread.start()
        if self._max_record_seconds > 0:
            self._max_record_timer = threading.Timer(
                self._max_record_seconds, self._on_max_duration_reached
            )
            self._max_record_timer.daemon = True
            self._max_record_timer.start()
        self.tray.set_state(self._TrayState.LISTENING)
        logger.info("Dictation started")

    def _on_max_duration_reached(self) -> None:
        """Watchdog: stop a dictation that has hit ``audio.max_seconds``.

        Guards against a forgotten toggle-mode session growing the in-memory
        capture buffer without bound; the audio recorded so far is still
        transcribed and injected normally.
        """
        if not self._recording:
            return
        logger.warning(
            "Recording reached audio.max_seconds (%.0fs); stopping dictation",
            self._max_record_seconds,
        )
        self.tray.notify(
            APP_NAME, "Maximum recording length reached — transcribing"
        )
        self._on_dictation_stop(tail=False)

    def _streaming_loop(self) -> None:
        # A live engine needs its recognizer before the first chunk; until a
        # reload finishes, chunks stay queued in the capture buffer.
        while not self._model_ready.wait(timeout=0.1):
            if self._stream_stop.is_set():
                break
        self._model_ready.wait()
        try:
            while not self._stream_stop.is_set():
                chunk = self.capture.get_chunk(timeout=0.1)
                if chunk is None:
                    continue
                self._emit_stream_text(chunk)
            # Chunks captured before the stop request may still be queued;
            # feed them through so the end of the dictation isn't lost.
            for chunk in self.capture.get_all_chunks():
                self._emit_stream_text(chunk)
        except Exception as exc:  # noqa: BLE001 — reported on release
            # An engine that can't load or decode (a failed reload after an
            # idle release, MCC-208) must fail the dictation visibly rather
            # than kill this thread and leave an empty "success" (MCC-39).
            self._stream_failure = exc

    def _emit_stream_text(self, chunk: object) -> None:
        for text in self.transcriber.transcribe_stream(chunk):  # type: ignore[arg-type]
            if not text:
                continue
            if self._log_transcripts:
                logger.debug("[stream] %s", text)
            else:
                logger.debug("[stream] %d chars", len(text))
            if self._live_text is not None:
                self._type_live(self._live_text, text)
            elif self._live_injection:
                self._inject_stream_text(text)

    def _new_live_text(self) -> LiveText:
        """The text of one live dictation, put through the same passes as
        :meth:`_postprocess`, minus its side effect (spelled terms)."""
        import copy

        from verbal_code.live_text import LiveText

        corrector = (self.dictionary_corrector.for_one_dictation()
                     if self._dictionary_enabled else None)
        address = (self.address_normalizer.without_suggestions()
                   if self.address_normalizer is not None else None)
        address_phrases = address.trigger_phrases if address is not None else []

        def correct(text: str) -> str:
            if corrector is not None:
                text = corrector.correct(text)
            return address.normalize(text) if address is not None else text

        phrases = [phrase for entry in self.dictionary_store.entries
                   if corrector is not None and entry.enabled
                   for phrase in (entry.term, *entry.variants)]
        self.text_processor.reset()
        return LiveText(correct, copy.deepcopy(self.text_processor), phrases,
                        address_phrases)

    def _type_live(self, live: LiveText, piece: str) -> None:
        """Type what a committed piece makes certain. What can't be typed
        now stays in ``live`` and comes with the next piece or the tail."""
        text = live.add(piece)
        if not text or self._live_blocked:
            return
        if not self._can_type_now():
            self._live_blocked = True
            logger.warning("Live typing isn't possible while this hotkey is "
                           "held; the text is typed on release. Set "
                           "hotkey.mode: toggle to see it while you speak.")
            return
        try:
            self.injector.inject(text)
        except Exception as exc:  # noqa: BLE001 — reported with the tail
            logger.error("Live injection failed: %s", exc)
            return
        live.typed(text)

    def _can_type_now(self) -> bool:
        """Typing is safe although the hotkey may be held: the listener can
        tell the typed keys from the user's (X11 only)."""
        if self._hotkey_mode == "toggle":
            return True
        before_typing = getattr(self.hotkey, "before_typing", None)
        return before_typing is not None and before_typing()

    def _typing_done(self) -> None:
        """Go back to following the hotkey's key events."""
        if self._live_text is None or self._hotkey_mode == "toggle":
            return
        after_typing = getattr(self.hotkey, "after_typing", None)
        if after_typing is not None:
            after_typing()

    def _inject_stream_text(self, text: str) -> None:
        """Inject one finalised stream utterance into the focused window."""
        try:
            text = self._postprocess(text)
            self.injector.inject(text)
        except Exception as exc:
            logger.error("Live injection failed: %s", exc)
            if _is_ydotoold_missing(exc):
                self.tray.set_state(self._TrayState.ERROR)
                self.tray.notify(f"{APP_NAME}: can't type", str(exc))

    def _on_dictation_stop(self, tail: bool = True) -> None:
        """End a dictation: keep recording for the release tail (unless
        ``tail`` is False, as for the max-duration watchdog), then transcribe
        and inject what was captured."""
        # Timer for the release→text-on-screen latency metric; this handler
        # runs the moment the hotkey is released.
        released_at = time.monotonic()

        # Only a key, not the watchdog, can cancel a press that is waiting.
        if not self._end_recording(by_key=tail):
            return
        try:
            stopped = self._stop_capture(self._release_tail_s if tail else 0.0)
            self._process_dictation(stopped, released_at)
        finally:
            self._typing_done()
            with self._dictation_lock:
                self._processing = False
        self._schedule_gpu_retry()
        self._arm_idle_timer()

    def _process_dictation(self, stopped: _Stopped, released_at: float) -> None:
        """Transcribe and inject a stopped recording (batch or live tail)."""
        if self._live_injection:
            if self._finish_live_dictation(stopped):
                self._log_dictation_latency(released_at)
            return

        # A tap is judged without the release tail, which must not turn it
        # into a dictation (MCC-247).
        spoken = max(0.0, stopped.duration - stopped.tail_s)
        if spoken < self.MIN_AUDIO_SECONDS:
            logger.info("Audio too short (%.2fs), skipping transcription", spoken)
            self.tray.set_state(self._TrayState.IDLE)
            return

        audio = self._trim_batch_audio(stopped.audio)
        if audio is None:
            return

        text = self._run_transcription(audio)
        if text is None:
            return

        if self._inject_text(text, released_at):
            self._log_dictation_latency(released_at)

    def _log_dictation_latency(self, released_at: float) -> None:
        """Log the hotkey-release→injection-complete latency for this cycle."""
        elapsed_ms = int((time.monotonic() - released_at) * 1000)
        if self._dictation_reloaded:
            logger.info("dictation_latency_ms=%d model_reload=1", elapsed_ms)
        else:
            logger.info("dictation_latency_ms=%d", elapsed_ms)

    def _join_stream_thread(self) -> None:
        """Stop the per-session streaming thread and wait for it to drain."""
        if self._stream_thread is None:
            return
        self._stream_stop.set()
        self._stream_thread.join(timeout=5.0)
        if self._stream_thread.is_alive():
            logger.warning("Streaming thread did not stop within timeout")
        self._stream_thread = None

    def _end_live_stream(self, stopped: _Stopped) -> None:
        """Live engines, before the capture is handed to the next dictation:
        drain this dictation's stream thread and flush the engine's last
        text into ``stopped``. A press during the release tail resets the
        transcriber and starts a new stream thread, so both must be done
        with this dictation first (MCC-247)."""
        # A reload started at the hotkey press must finish before the live
        # stream can drain.
        self._wait_for_model()
        self._join_stream_thread()
        if self._stream_failure is not None:
            stopped.stream_failure, self._stream_failure = self._stream_failure, None
            return
        try:
            tail = self.transcriber.stream_finalize()
            if self._live_text is not None:
                stopped.live = self._live_text
                stopped.stream_lost = self.transcriber.stream_lost
                if stopped.stream_lost:
                    stopped.live.raw += tail
                else:
                    stopped.live_tail = stopped.live.finish(tail)
                return
            # Post-processed here too: the next press resets the text
            # processor, whose capitalization carries across segments.
            stopped.live_tail = self._postprocess(tail) if tail.strip() else ""
        except Exception as exc:  # noqa: BLE001 — reported by the caller
            stopped.finalize_failure = exc

    def _finish_live_dictation(self, stopped: _Stopped) -> bool:
        """Inject the stream tail; everything else already landed live.

        Returns True when the cycle completed (with or without a tail to
        inject), False on failure — the caller uses this for the latency log.
        """
        if stopped.stream_failure is not None:
            if self._report_known_failure(stopped.stream_failure):
                return False
            logger.error("Live transcription failed: %s", stopped.stream_failure)
            self.tray.set_state(self._TrayState.ERROR)
            self.tray.notify(APP_NAME, "Live transcription failed — check logs")
            return False
        if stopped.finalize_failure is not None:
            logger.error("Stream finalize failed: %s", stopped.finalize_failure)
            self.tray.set_state(self._TrayState.ERROR)
            return False
        if stopped.live is not None:
            return self._finish_live_text(stopped, stopped.live)
        if stopped.live_tail:
            return self._inject_text(stopped.live_tail)
        self.tray.set_state(self._TrayState.IDLE)
        return True

    def _finish_live_text(self, stopped: _Stopped, live: LiveText) -> bool:
        """Type the rest of a live dictation (MCC-256). When the GPU failed
        on the way, the whole recording is transcribed again, on the CPU,
        and only what follows the text already committed is typed."""
        spoken = max(0.0, stopped.duration - stopped.tail_s)
        if spoken < self.MIN_AUDIO_SECONDS:
            logger.info("Audio too short (%.2fs), skipping transcription", spoken)
            self.tray.set_state(self._TrayState.IDLE)
            return True
        tail, failed = stopped.live_tail, False
        if stopped.stream_lost:
            audio = self._trim_batch_audio(stopped.audio)
            if audio is not None:
                raw = self._transcribe(audio)
                failed = raw is None
                live.replace_rest(raw or "")
            tail = live.finish()
        logger.info("Transcribed %d chars live", len(live.raw))
        if self.address_normalizer is not None:
            # For its side effect: offering spelled terms (MCC-192).
            self.address_normalizer.normalize(self._apply_dictionary(live.raw))
        typed = self._inject_text(tail) if tail else True
        if failed:
            self.tray.set_state(self._TrayState.ERROR)
            return False
        if typed:
            self.tray.set_state(self._TrayState.IDLE)
        return typed

    def _end_recording(self, by_key: bool = True) -> bool:
        """At the release: mark the dictation as processing and show it.

        Returns False if no recording was active. The stream stays open for
        the release tail; ``_stop_capture`` closes it.
        """
        with self._dictation_lock:
            if not self._recording:
                if self._press_waiting and by_key:
                    # A press waiting for the last tail: it must not start.
                    self._released_while_waiting = True
                return False
            self._recording = False
            self._processing = True
            if self._max_record_timer is not None:
                self._max_record_timer.cancel()
                self._max_record_timer = None
            # "Processing" shows at the release, not after the tail.
            self.tray.set_state(self._TrayState.PROCESSING)
            # Last: nothing between here and _stop_capture's finally may
            # raise, or the next press would wait for a free capture forever.
            self._tail_cancel.clear()
            self._capture_free.clear()
        return True

    def _stop_capture(self, tail_s: float) -> _Stopped:
        """Record ``tail_s`` more (a new press cuts it short), stop the
        stream and, for a live engine, finish its stream. Only then is the
        capture free for the next dictation. Runs outside _dictation_lock,
        so a press during the tail isn't blocked behind it."""
        waited = 0.0
        try:
            if tail_s > 0:
                t0 = time.monotonic()
                self._tail_cancel.wait(tail_s)
                waited = time.monotonic() - t0
            audio = self.capture.stop()
            sample_rate = self.config.get("audio", {}).get("sample_rate", 16000)
            stopped = _Stopped(audio, len(audio) / sample_rate, waited)
            if waited:
                logger.info("Dictation stopped (%.2fs of audio, %.0f ms after "
                            "the release)", stopped.duration, waited * 1000)
            else:
                logger.info("Dictation stopped (%.2fs of audio)", stopped.duration)
            if self._live_injection:
                self._end_live_stream(stopped)
        finally:
            self._capture_free.set()
        return stopped

    def _trim_batch_audio(self, audio: object) -> object | None:
        """Trim leading/trailing silence before batch transcription.

        Logs one line per dictation with how much each end lost and how loud
        the end of the recording was (MCC-246): levels and durations only.
        Returns None (and resets the tray) when the recording contains no
        audible speech at all, so callers can skip transcription entirely.
        """
        from verbal_code.audio import prepare_batch_audio

        sample_rate = self.config.get("audio", {}).get("sample_rate", 16000)
        batch = prepare_batch_audio(
            audio,  # type: ignore[arg-type]
            sample_rate,
            trim=self._trim_silence_enabled,
            threshold_db=self._trim_threshold_db,
        )
        logger.info("%s", batch.log_line())
        if batch.silent:
            logger.info("No speech detected (recording below silence threshold)")
            self.tray.set_state(self._TrayState.IDLE)
            return None
        return batch.audio

    def _report_known_failure(self, exc: Exception) -> bool:
        """Report a failure that has a message of its own; False: it doesn't."""
        from verbal_code.gguf_models import GgufVerificationError
        from verbal_code.transcriber import GpuRequiredError

        if isinstance(exc, GpuRequiredError):
            self._report_gpu_required(exc)
        elif isinstance(exc, GgufVerificationError):
            self._report_bad_model_file(exc)
        else:
            return False
        return True

    def _transcribe(self, audio: object) -> str | None:
        """Batch transcription: the engine's own text, or None on failure."""
        self._wait_for_model()
        try:
            raw: str = self.transcriber.transcribe_batch(audio)  # type: ignore[arg-type]
        except Exception as exc:
            if self._report_known_failure(exc):
                return None
            logger.error("Transcription failed: %s", exc)
            self.tray.set_state(self._TrayState.ERROR)
            self.tray.notify(
                APP_NAME, "Transcription failed \u2014 check logs for details"
            )
            return None

        self._refresh_device()
        self._report_gpu_fallback()
        return raw

    def _run_transcription(self, audio: object) -> str | None:
        """Run batch transcription; return the processed text or None on failure."""
        raw = self._transcribe(audio)
        if raw is None:
            return None
        if not raw.strip():
            logger.info("No speech detected")
            self.tray.set_state(self._TrayState.IDLE)
            return None

        text = self._postprocess(raw)
        if self._log_transcripts:
            logger.info("Transcribed: %s", text)
        else:
            logger.info("Transcribed %d chars", len(text))
        return text

    # ── Idle release (MCC-208) ──

    def _arm_idle_timer(self) -> None:
        """(Re)start the countdown to releasing the model; a no-op when
        stt.release_after_idle_seconds is unset or the model is released."""
        self._cancel_idle_timer()
        if self._idle_release_seconds <= 0 or self._released:
            return
        timer = threading.Timer(self._idle_release_seconds, self._on_idle_timeout)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _cancel_idle_timer(self) -> None:
        timer, self._idle_timer = self._idle_timer, None
        if timer is not None:
            timer.cancel()

    def _on_idle_timeout(self) -> None:
        """Release the model from RAM and VRAM. Never during a dictation or
        a model switch: a busy app re-arms instead."""
        from verbal_code.transcriber import current_selection

        if not self._model_switch_lock.acquire(blocking=False):
            self._arm_idle_timer()  # a switch is running; it re-arms anyway
            return
        try:
            # _lifecycle_lock before _dictation_lock (the switch's order), and
            # held through the unload: a hotkey press right after the check
            # starts a reload that waits here, so it can't load first and
            # then have its fresh model unloaded under it.
            with self._lifecycle_lock:
                with self._dictation_lock:
                    if self._recording or self._processing or self._released:
                        return
                    self._released = True
                    self._model_ready.clear()
                    transcriber = self.transcriber
                logger.info("No dictation for %.0fs; releasing the model",
                            self._idle_release_seconds)
                _unload_quietly(transcriber, current_selection(self.config),
                                "after idle release")
                self.tray.set_device("released")
        finally:
            self._model_switch_lock.release()

    def _start_reload_if_released(self) -> None:
        """Called under _dictation_lock at the hotkey press: begin loading a
        released model on a background thread while audio records."""
        if not self._released or self._reload_thread is not None:
            return
        self._dictation_reloaded = True
        thread = threading.Thread(target=self._reload_model, daemon=True)
        self._reload_thread = thread
        thread.start()

    def _reload_model(self) -> None:
        from verbal_code.transcriber import GpuRequiredError, current_selection

        transcriber = self.transcriber
        t0 = time.monotonic()
        failure: Exception | None = None
        with self._lifecycle_lock:
            try:
                transcriber.load_model()
            except Exception as exc:  # noqa: BLE001 — reported below
                failure = exc
        with self._dictation_lock:
            self._released = False
            self._reload_thread = None
        # Ready either way: a failed load surfaces through transcription,
        # which reloads lazily and reports the error as usual.
        self._model_ready.set()
        if isinstance(failure, GpuRequiredError):
            self._report_gpu_required(failure)
            return
        if failure is not None:
            # The dictation in progress fails on its own path (a batch
            # engine's lazy load, or the live stream); this says why.
            logger.error("Reloading the model failed: %s", failure)
            self.tray.set_device("none")
            self.tray.notify(APP_NAME,
                             f"Reloading the model failed: {failure} — check logs")
            return
        logger.info("Model reloaded in %.2fs", time.monotonic() - t0)
        log_memory("after reload", current_selection(self.config), transcriber)
        self._refresh_device()
        self._report_gpu_fallback()

    def _wait_for_model(self) -> None:
        """Block until a reload in flight finishes (no-op when loaded)."""
        if not self._model_ready.is_set():
            self._dictation_reloaded = True
            logger.info("Waiting for the model to finish reloading")
            self._model_ready.wait()

    def _refresh_device(self) -> None:
        """Show the device the loaded model actually runs on (MCC-206)."""
        self.tray.set_device(device_label(self.transcriber))

    def _report_gpu_fallback(self) -> None:
        """One tray notification, with the cause, each time Whisper moves
        off a GPU it should have been able to use: under ``device: auto``
        too (MCC-206), and when the GPU is an AMD one Whisper can't use
        (MCC-257). A machine without a GPU never notifies; the log has the
        details every time."""
        transcriber = self.transcriber
        if not getattr(transcriber, "fallback_notify", False):
            return
        transcriber.fallback_notify = False  # type: ignore[attr-defined]
        reason = getattr(transcriber, "fallback_reason", None) or "unknown cause"
        name = getattr(transcriber, "display_name", "Whisper")
        self.tray.notify(
            APP_NAME,
            f"{name} is running on the CPU: {reason} (run verbal-code --doctor)",
        )

    def _report_bad_model_file(self, exc: Exception) -> None:
        """A model file failed its size or SHA-256 check and was removed
        (MCC-230): say so; the next dictation downloads it again."""
        logger.error("%s", exc)
        self.tray.set_device("none")
        self.tray.set_state(self._TrayState.ERROR)
        self.tray.notify(f"{APP_NAME}: model file failed its check", str(exc))

    def _report_gpu_required(self, exc: Exception) -> None:
        """gpu_required and no GPU: error state with the reason, no CPU
        model; the next dictation tries the GPU again (MCC-206)."""
        self.tray.set_device("none")
        self.tray.set_state(self._TrayState.ERROR)
        self.tray.notify(
            APP_NAME,
            f"GPU required but unavailable: {exc}. The next dictation tries "
            "the GPU again (run verbal-code --doctor)",
        )

    def _schedule_gpu_retry(self) -> None:
        """After a dictation, try the GPU again in the background when the
        transcriber fell back for low free VRAM (MCC-206). Never while a
        dictation is in flight: it starts only once ``_processing`` is clear,
        and the transcriber swaps models under its own lock."""
        if not getattr(self.transcriber, "gpu_retry_pending", False):
            return
        threading.Thread(target=self._retry_gpu, daemon=True).start()

    def _retry_gpu(self) -> None:
        from verbal_code.transcriber import current_selection

        if not self._gpu_retry_lock.acquire(blocking=False):
            return
        try:
            with self._dictation_lock:
                if self._recording or self._processing:
                    return
                transcriber = self.transcriber
            if not transcriber.retry_gpu():  # type: ignore[attr-defined]
                return
            if transcriber is not self.transcriber:
                return  # a model switch committed meanwhile
            self._refresh_device()
            log_memory("after GPU retry", current_selection(self.config),
                       transcriber)
            name = getattr(transcriber, "display_name", "Whisper")
            self.tray.notify(APP_NAME, f"{name} is back on the GPU")
        except Exception as exc:  # noqa: BLE001 — a retry must never break the app
            logger.warning("GPU retry failed: %s", exc)
        finally:
            self._gpu_retry_lock.release()

    def _postprocess(self, text: str) -> str:
        """Raw transcript -> text to type. The order matters: the dictionary
        repairs mangled words first (a domain heard as "lee at treo" would
        otherwise give address detection a spurious "at"); address ITN then
        turns spoken addresses into written ones before the punctuation
        commands can read "colon" or "period" inside them (MCC-188)."""
        text = self._apply_dictionary(text)
        if self.address_normalizer is not None:
            text = self.address_normalizer.normalize(text)
        return self.text_processor.process(text)

    def _on_spelled_term(self, term: str) -> None:
        """Offer a term spelled out in an address as a dictionary candidate
        (MCC-192). It is added disabled, with source "spelled", so it does
        nothing until the user enables it in the Dictionary window. The
        term is dictation, so it is never logged."""
        if self.dictionary_store.lookup(term) is not None:
            return
        try:
            self.dictionary_store.add(
                term, source="spelled", enabled=False, address=True
            )
        except (ValueError, OSError) as exc:
            logger.warning(
                "Couldn't save a spelled dictionary candidate: %s",
                type(exc).__name__,
            )
            return
        logger.info("Added a spelled dictionary candidate (%d chars)", len(term))

    def _apply_dictionary(self, text: str) -> str:
        """Correct known-mangled terms before punctuation/capitalization
        post-processing runs. A no-op when the dictionary is empty or
        disabled (MCC-55)."""
        if not self._dictionary_enabled:
            return text
        return self.dictionary_corrector.correct(text)

    def _inject_text(self, text: str, released_at: float | None = None) -> bool:
        """Inject ``text`` into the focused window once the hotkey was
        released at least ``_PRE_INJECT_DELAY_SECONDS`` ago (``released_at``,
        a ``time.monotonic()``; None: wait the whole delay now).

        Returns True when the injection completed, False on failure.
        """
        waited = 0.0 if released_at is None else time.monotonic() - released_at
        if waited < _PRE_INJECT_DELAY_SECONDS:
            time.sleep(_PRE_INJECT_DELAY_SECONDS - waited)
        try:
            self.injector.inject(text)
            logger.info("Text injected")
            self.tray.set_state(self._TrayState.IDLE)
            return True
        except Exception as exc:
            logger.error("Injection failed: %s", exc)
            self.tray.set_state(self._TrayState.ERROR)
            if _is_ydotoold_missing(exc):
                # The fix itself, not "check logs" (MCC-219).
                self.tray.notify(f"{APP_NAME}: can't type", str(exc))
            else:
                self.tray.notify(
                    APP_NAME, "Injection failed \u2014 check logs for details"
                )
            return False


# ---------------------------------------------------------------------------
# CLI helpers — each --test-* branch is extracted into its own function so
# main() stays within the 30-line limit and each scenario is independently
# testable.
# ---------------------------------------------------------------------------


def _run_list_devices() -> None:
    from verbal_code.audio import AudioCapture

    print(AudioCapture.list_devices())


def _run_test_audio(config: dict) -> None:
    from verbal_code.audio import AudioCapture

    audio_cfg = config.get("audio", {})
    sample_rate: int = audio_cfg.get("sample_rate", 16000)
    capture = AudioCapture(
        sample_rate=sample_rate,
        channels=audio_cfg.get("channels", 1),
        chunk_size=audio_cfg.get("chunk_size", 1024),
        device_index=audio_cfg.get("device"),
    )
    print("Recording 3 seconds...")
    capture.start()
    time.sleep(3)
    audio = capture.stop()
    # mkstemp creates a fresh file we own — a fixed /tmp name could be a
    # symlink planted by another user, redirecting the write.
    fd, out_path = tempfile.mkstemp(prefix="verbal_code_test_", suffix=".wav")
    os.close(fd)
    AudioCapture.save_wav(out_path, audio, sample_rate=sample_rate)
    print(f"Saved {len(audio) / sample_rate:.2f}s of audio to {out_path}")


def _run_test_transcribe(config: dict) -> None:
    from verbal_code.audio import AudioCapture
    from verbal_code.transcriber import create_transcriber

    audio_cfg = config.get("audio", {})
    sample_rate: int = audio_cfg.get("sample_rate", 16000)
    capture = AudioCapture(
        sample_rate=sample_rate,
        channels=audio_cfg.get("channels", 1),
        chunk_size=audio_cfg.get("chunk_size", 1024),
        device_index=audio_cfg.get("device"),
    )
    transcriber = create_transcriber(config)
    transcriber.load_model()
    print("Recording 5 seconds... speak now!")
    capture.start()
    time.sleep(5)
    audio = capture.stop()
    print(f"\nTranscription: {transcriber.transcribe_batch(audio)}")


def _run_test_inject(config: dict) -> None:
    from verbal_code.injector import create_injector

    injector = create_injector(config)
    print("Click into a text field... injecting in 3 seconds")
    time.sleep(3)
    injector.inject("Hello from Verbal Code! This is a test.")
    print("Done!")


def _run_list_models(file: TextIO | None = None) -> None:
    """Print the selectable models of every installed engine, one
    ``ENGINE MODEL`` pair per line (the tray's Model menu, as text)."""
    from verbal_code.transcriber import AVAILABLE_MODELS, installed_engines

    for engine in installed_engines():
        for model in AVAILABLE_MODELS[engine]:
            print(engine, model, file=file)


def _run_set_model(
    config: dict,
    config_path: str | None,
    engine: str,
    model: str,
) -> None:
    """Select ``engine``/``model`` in the config file, as the tray's Model menu
    does, and in ``config`` so a following ``--download-model`` fetches it."""
    from verbal_code.config_store import update_config
    from verbal_code.transcriber import (
        AVAILABLE_MODELS,
        apply_selection,
        available_models,
        installed_engines,
    )

    known = AVAILABLE_MODELS.get(engine, []) + available_models(config).get(engine, [])
    if engine not in installed_engines() or model not in known:
        print(f"Unknown model '{engine} {model}'. Choose one of:", file=sys.stderr)
        _run_list_models(file=sys.stderr)
        sys.exit(2)
    if config_path is None:
        print("No config file found to save the model choice in.", file=sys.stderr)
        sys.exit(1)
    def mutate(cfg: dict) -> None:
        apply_selection(cfg, engine, model)

    update_config(config_path, mutate)
    mutate(config)
    print(f"Selected the {engine} model '{model}' in {config_path}.")


def _run_download_model(config: dict) -> None:
    """Download the configured engine's model ahead of the first dictation.

    Exits 1 on a failed download and 130 when interrupted, so install.sh can
    tell the user the model will be fetched on first start instead.
    """
    from verbal_code.transcriber import create_transcriber, current_selection

    engine, model = current_selection(config)
    transcriber = create_transcriber(config)
    if transcriber.is_model_downloaded():
        print(f"The {engine} model '{model}' is already downloaded.")
        return
    print(f"Downloading the {engine} model '{model}'...")
    licence = getattr(transcriber, "model_licence", "")
    if licence:
        print(f"Using this model means accepting its licence: {licence}")
    retry = "Run `verbal-code --download-model` again to finish it."
    try:
        transcriber.download_model()
    except KeyboardInterrupt:
        print(f"\nDownload interrupted. {retry}", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001 — any failure gets the same advice
        print(
            f"Downloading the {engine} model '{model}' failed: {exc}\n"
            f"Check your internet connection. {retry}",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"The {engine} model '{model}' is ready.")


def _run_model_commands(args: argparse.Namespace, config: dict) -> None:
    """Handle ``--set-model`` and ``--download-model``, which combine:
    install.sh selects a model and downloads it in one call."""
    if args.set_model:
        engine, model = args.set_model
        _run_set_model(config, resolve_config_path(args.config), engine, model)
    if args.download_model:
        _run_download_model(config)


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verbal-code",
        description="Voice-to-text input for Linux",
    )
    parser.add_argument("-c", "--config", help="Path to config.yaml")
    parser.add_argument(
        "--list-devices", action="store_true", help="List audio devices and exit"
    )
    parser.add_argument(
        "--test-audio",
        action="store_true",
        help="Record 3 seconds of audio and save to WAV",
    )
    parser.add_argument(
        "--test-transcribe",
        action="store_true",
        help="Record 5 seconds, transcribe, and print result",
    )
    parser.add_argument(
        "--test-inject",
        action="store_true",
        help="Inject test text into focused window after 3s delay",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List the selectable models of every installed engine and exit",
    )
    parser.add_argument(
        "--set-model",
        nargs=2,
        metavar=("ENGINE", "MODEL"),
        help="Select an STT model in the config file and exit",
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Download the configured STT model (if missing) and exit; "
        "with --set-model, the newly selected one",
    )
    parser.add_argument(
        "--migrate-engine",
        action="store_true",
        help="Offer again to move from Whisper, Parakeet on the CPU or sherpa "
        "to Parakeet on the GPU, and exit",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Report whether GPU transcription works, and why not; exits 1 "
        "when the selected engine should use the GPU and can't",
    )
    parser.add_argument(
        "--version", action="version", version=f"{APP_NAME} {__version__}"
    )
    return parser


def main() -> None:
    """Entry point: parse arguments, dispatch diagnostic modes, or run the app."""
    args = _build_argument_parser().parse_args()
    config = load_config(args.config)
    # Before any model loads: keep glibc from moving large buffers into the
    # heap, where freed model memory gets stuck (MCC-206, MCC-211: Parakeet
    # uses ~30% less RAM). An exported MALLOC_MMAP_THRESHOLD_ wins.
    from verbal_code.memstats import pin_mmap_threshold
    from verbal_code.retired import replace_engine

    pin_mmap_threshold()
    setup_logging(config)

    if args.doctor:
        # Like --list-devices, skips validate_config: the doctor must work
        # when the config or the engine is what is broken.
        from verbal_code.doctor import run_doctor

        sys.exit(run_doctor(config))
    if args.migrate_engine:
        # Before validate_config: the current engine may be what is broken.
        from verbal_code.engine_move import offer

        sys.exit(offer(config, resolve_config_path(args.config), update=False,
                       interactive=sys.stdin.isatty()))
    if args.list_devices:
        _run_list_devices()
        sys.exit(0)
    if args.list_models:
        _run_list_models()
        sys.exit(0)

    config_path = resolve_config_path(args.config)
    diagnostic = (args.test_audio or args.test_transcribe or args.test_inject
                  or args.set_model or args.download_model)
    # Only the app itself writes the change down, so it is the one to say it.
    notice = replace_engine(config, None if diagnostic else config_path)

    # Validate before the remaining diagnostic modes so a missing STT package
    # produces the friendly install hint instead of a raw traceback.
    validate_config(config)

    if args.test_audio:
        _run_test_audio(config)
        sys.exit(0)
    if args.test_transcribe:
        _run_test_transcribe(config)
        sys.exit(0)
    if args.test_inject:
        _run_test_inject(config)
        sys.exit(0)
    if args.set_model or args.download_model:
        _run_model_commands(args, config)
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        app = VerbalCode(config, config_path=config_path)
        app.start()
        if notice:
            app.tray.notify(APP_NAME, notice)
    except Exception as exc:
        logger.error("Failed to start: %s", exc)
        sys.exit(1)

    while not _shutdown:
        try:
            time.sleep(0.5)
        except (KeyboardInterrupt, SystemExit):
            break

    app.stop()
