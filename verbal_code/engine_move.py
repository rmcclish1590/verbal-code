"""Offer an existing install the move to Parakeet on the GPU (MCC-255).

``update.sh`` runs ``python -m verbal_code.engine_move --update`` after each
deploy: it asks once, on a terminal, and remembers the answer in the install
stamp. ``verbal-code --migrate-engine`` asks again on demand. A yes downloads
and verifies the model first and only then changes the config, so a failed
download leaves the config as it was.
"""

from __future__ import annotations

import argparse
import datetime
import sys
from collections.abc import Callable
from typing import Any

ENGINE = "transcribe_cpp"
MODEL, LIVE_MODEL = "parakeet-tdt-0.6b-v2", "parakeet-unified-en-0.6b"
#: The stamp's record that the question was answered: "accepted"/"declined".
STAMP_KEY = "engine_move"
ASK_AGAIN = "verbal-code --migrate-engine"

#: What the user has now, against Parakeet on the GPU: the reference machine's
#: measurements (Gate 1, docs/phase-1-results.md; sherpa's accuracy is the
#: personal set, batch).
_GAIN = ("Measured on an RX 9060 XT, for 3.8 / 15 s of speech: 54 / 113 ms and "
         "183 MiB of RAM.")
_AGAINST = {
    "whisper": ("Whisper large-v3-turbo on the same GPU took 293 / 361 ms and "
                "1,100 MiB, but typed slightly more accurately: 2.9% of words "
                "wrong, against 3.4%."),
    "parakeet": "The same model on the CPU took 177 / 440 ms and 958 MiB.",
    "sherpa": ("sherpa Kroko uses about as much RAM, but typed 6.9% of words "
               "wrong, against 3.2%."),
}
#: With live typing on, for the engines that have it (the MCC-254 spike).
_LIVE_GAIN = ("Your config has live typing on: it types while you speak, with the "
              "Parakeet Unified model. 4.0% of words were wrong, against 7.6% "
              "for sherpa Kroko.")


def _unavailable(config: dict) -> str | None:
    """Why this machine or config can't run the engine, or None."""
    from verbal_code import vulkan
    from verbal_code.transcriber import installed_engines

    if ENGINE not in installed_engines():
        return "transcribe.cpp is not installed; run ./update.sh"
    section = (config.get("stt") or {}).get(ENGINE) or {}
    if section.get("device") == "cpu":
        return "stt.transcribe_cpp.device is set to cpu"
    if (config.get("audio") or {}).get("sample_rate", 16000) != 16000:
        return "it needs audio.sample_rate: 16000"
    report = vulkan.detect()
    if report.chosen is None:
        return report.error or "no usable Vulkan GPU was found"
    return None


def _apply(config_path: str, engine: str, model: str) -> None:
    from verbal_code.config_store import update_config
    from verbal_code.transcriber import apply_selection

    def mutate(cfg: Any) -> None:
        apply_selection(cfg, ENGINE, MODEL)
        cfg["stt"].yaml_set_comment_before_after_key(
            "engine", indent=cfg["stt"].lc.col or 2,
            before=f"was: {engine}, model {model} (moved to Parakeet on the "
                   f"GPU on {datetime.date.today().isoformat()})")

    update_config(config_path, mutate)


def offer(config: dict, config_path: str | None, *, update: bool,
          interactive: bool, ask: Callable[[str], str] = input) -> int:
    """Offer the move and make it on a yes. ``update``: called by update.sh,
    so stay silent when it doesn't apply and respect an earlier answer.
    Returns an exit code."""
    from verbal_code import gguf_models, vulkan
    from verbal_code.transcriber import current_selection

    engine, model = current_selection(config)

    def say(text: str) -> int:
        """An explanation, only wanted by someone who asked for the move."""
        if not update:
            print(text)
        return 0

    if engine == ENGINE:
        return say("Verbal Code already uses Parakeet on the GPU engine.")
    if engine not in _AGAINST:
        return say(f"The {engine} engine isn't moved automatically; choose a "
                   "model in the tray's Model menu.")
    if config_path is None:
        return say("There is no config file to change.")
    if update and vulkan.stamp_field(STAMP_KEY):
        return 0
    why = _unavailable(config)
    if why is not None:
        return say(f"Parakeet on the GPU can't be used here: {why}.")
    live = bool((config.get("stt") or {}).get("streaming_enabled"))
    new_model = LIVE_MODEL if live else MODEL
    if not interactive:
        print(f"Parakeet on the GPU is available for this machine; to move to "
              f"it from {engine}, run {ASK_AGAIN} in a terminal.")
        return 0

    print(f"\nVerbal Code can now run Parakeet on your GPU instead of {engine} "
          f"({model}).\n{_LIVE_GAIN if live else _GAIN + chr(10) + _AGAINST[engine]}")
    download = ("" if gguf_models.is_downloaded(new_model)
                else " It downloads a 730 MB model.")
    licence = gguf_models.GGUF_MODELS[new_model].licence
    if licence:
        print(f"Using that model means accepting its licence: {licence}")
    try:
        answer = ask(f"Your other settings stay.{download} Move to it? [Y/n] ")
    except (EOFError, KeyboardInterrupt):
        print(f"\nNo answer; nothing changed. To be asked again: {ASK_AGAIN}")
        return 0
    if answer.strip().lower() not in ("", "y", "yes"):
        vulkan.set_stamp_field(STAMP_KEY, "declined")
        print(f"Staying on {engine}. To be asked again: {ASK_AGAIN}")
        return 0

    try:
        gguf_models.ensure_downloaded(new_model)
        _apply(config_path, engine, model)
    except KeyboardInterrupt:
        print(f"\nInterrupted; your config still selects {engine}. "
              f"To try again: {ASK_AGAIN}")
        return 1
    except Exception as exc:  # noqa: BLE001 — any failure leaves the old engine
        print(f"The move failed ({exc}); your config still selects {engine}. "
              f"To try again: {ASK_AGAIN}", file=sys.stderr)
        return 1
    vulkan.set_stamp_field(STAMP_KEY, "accepted")
    print("Moved to Parakeet on the GPU. To go back, choose "
          f"{model} in the tray's Model menu.")
    if not update:
        print("If Verbal Code is running, restart it to use the new engine.")
    return 0


def main(argv: list[str] | None = None) -> int:
    from verbal_code.app import load_config, resolve_config_path

    parser = argparse.ArgumentParser(prog="python -m verbal_code.engine_move")
    parser.add_argument("-c", "--config")
    parser.add_argument("--update", action="store_true",
                        help="called by update.sh: ask at most once")
    args = parser.parse_args(argv)
    return offer(load_config(args.config),
                 resolve_config_path(args.config), update=args.update,
                 interactive=sys.stdin.isatty())


if __name__ == "__main__":
    sys.exit(main())
