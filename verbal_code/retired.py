"""Engines Verbal Code no longer has, and what is left of them (MCC-260).

A config that selects one starts on the default engine, and says so once
(:func:`replace_engine`). ``update.sh`` takes their packages out of the venv
(``packages``), and offers to delete the models only they used
(``caches``); it never deletes one without a yes.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import logging
import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata

logger = logging.getLogger("verbal_code")

HF_HUB = "~/.cache/huggingface/hub"


@dataclass(frozen=True)
class Retired:
    name: str  # as the user knows it
    package: str  # its pip package
    #: Models only this engine used: globs under HF_HUB, and other folders.
    hf_models: tuple[str, ...] = ()
    cache_dirs: tuple[str, ...] = ()


RETIRED: dict[str, Retired] = {
    "moonshine": Retired("Moonshine", "useful-moonshine-onnx",
                         hf_models=("models--UsefulSensors--moonshine*",)),
    # The vosk package kept its downloads in a folder other apps use too:
    # only the one model Verbal Code offered.
    "vosk": Retired("Vosk", "vosk",
                    cache_dirs=("~/.cache/vosk/vosk-model-small-en-us-0.15",
                                "~/.cache/verbal-code/models")),
    "sherpa": Retired("sherpa-onnx", "sherpa-onnx",
                      cache_dirs=("~/.cache/verbal-code/sherpa-onnx",)),
    # faster-whisper's model table spans these Hugging Face orgs.
    "whisper": Retired("Whisper", "faster-whisper", hf_models=(
        "models--Systran--faster-whisper-*",
        "models--Systran--faster-distil-whisper-*",
        "models--distil-whisper--distil-*-ct2",
        "models--mobiuslabsgmbh--faster-whisper-*")),
}


# ── A config that selects one ──


def replace_engine(config: dict, config_path: str | None = None) -> str | None:
    """When ``config`` selects a retired engine, select the default one, in
    ``config`` and in the file at ``config_path`` (so this happens once).
    Returns the notice for the user, or None."""
    from verbal_code.config_store import comment_above, update_config
    from verbal_code.transcriber import default_engine

    stt = config.get("stt")
    old = RETIRED.get(stt.get("engine")) if isinstance(stt, dict) else None
    if old is None:
        return None
    new = default_engine()
    today = datetime.date.today().isoformat()

    def mutate(cfg: dict) -> None:
        was = cfg["stt"]["engine"]
        cfg["stt"]["engine"] = new
        comment_above(cfg["stt"], "engine",
                      f"was: {was}, which Verbal Code no longer has ({today})")
        audio = cfg.get("audio")
        if (new == "transcribe_cpp" and isinstance(audio, dict)
                and audio.get("sample_rate", 16000) != 16000):
            audio["sample_rate"] = 16000  # the only rate it takes

    mutate(config)
    if config_path is not None:
        try:
            update_config(config_path, mutate)
        except Exception as exc:  # noqa: BLE001 — the app still starts
            logger.warning("Could not save the engine change: %s", exc)
    message = (f"Verbal Code no longer has the {old.name} engine, so it now "
               f"uses {_engine_label(new)}. Other models are in the Model menu.")
    logger.warning("%s", message)
    return message


def _engine_label(engine: str) -> str:
    return {"transcribe_cpp": "Parakeet (transcribe.cpp)",
            "parakeet": "Parakeet on the CPU"}.get(engine, engine)


# ── Packages in the venv ──


def _installed() -> dict[str, metadata.Distribution]:
    """The venv's own distributions, not the system's it also sees."""
    from verbal_code.depcheck import normalize

    prefix = os.path.realpath(sys.prefix) + os.sep
    found = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name and os.path.realpath(str(dist.locate_file(""))).startswith(prefix):
            found[normalize(name)] = dist
    return found


def unused_packages() -> list[str]:
    """The retired engines' packages still in the venv, with the ones only
    they needed. What the user added to the venv stays, and so does whatever
    that needs."""
    from verbal_code.depcheck import dependency_tree, normalize

    installed = _installed()
    roots = {normalize(r.package) for r in RETIRED.values()} & set(installed)
    if not roots:
        return []
    theirs: set[str] = set()
    for root in roots:
        theirs |= dependency_tree(root)
    theirs &= set(installed)
    needed: set[str] = set()
    for name in set(installed) - theirs:
        needed |= dependency_tree(name)
    return sorted(theirs - needed | roots)


# ── Model caches ──


def caches() -> list[tuple[str, list[str], int]]:
    """(engine, directories, bytes) for each retired engine with models."""
    from verbal_code import hf_cache

    found = []
    for old in RETIRED.values():
        hub = os.path.expanduser(HF_HUB)
        models = sorted(d for g in old.hf_models
                        for d in glob.glob(os.path.join(hub, g)))
        own = [d for name in old.cache_dirs
               if os.path.isdir(d := os.path.expanduser(name))]
        if models or own:
            size = hf_cache.size(models) + sum(
                os.path.getsize(os.path.join(p, f))
                for d in own for p, _, fs in os.walk(d) for f in fs)
            found.append((old.name, models + own, size))
    return found


def offer_caches(interactive: bool, ask: Callable[[str], str] = input) -> int:
    """List the models no engine can use any more, and delete them on a yes."""
    from verbal_code import hf_cache

    found = caches()
    if not found:
        return 0
    total = sum(size for _, _, size in found)
    if not interactive:
        print(f"Models of engines Verbal Code no longer has use {_mb(total)}; "
              "run ./update.sh in a terminal to delete them.")
        return 0
    print("\nThese models are for engines Verbal Code no longer has:")
    for name, dirs, size in found:
        print(f"  {name}: {_mb(size)}")
        for path in dirs:
            print(f"    {path.replace(os.path.expanduser('~'), '~', 1)}")
    if any("huggingface" in d for _, dirs, _ in found for d in dirs):
        print("Other apps can use the ones in ~/.cache/huggingface too.")
    try:
        answer = ask(f"Delete them and free {_mb(total)}? [y/N] ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
        print()
    if answer.strip().lower() not in ("y", "yes"):
        print("Kept. The next update asks again.")
        return 0
    for _, dirs, _ in found:
        models = [d for d in dirs if os.path.basename(d).startswith("models--")]
        if models:
            hf_cache.remove(models)
        for path in set(dirs) - set(models):
            shutil.rmtree(path)
    print(f"Deleted: {_mb(total)} freed.")
    return 0


def _mb(size: int) -> str:
    return f"{size / 1e6:,.0f} MB"


def main(argv: list[str] | None = None) -> int:
    from verbal_code.app import load_config

    parser = argparse.ArgumentParser(prog="python -m verbal_code.retired")
    parser.add_argument("what", choices=("engine", "packages", "caches"))
    parser.add_argument("-c", "--config")
    args = parser.parse_args(argv)
    if args.what == "engine":  # the notice, without changing the config
        message = replace_engine(load_config(args.config))
        if message:
            print(message)
        return 0
    if args.what == "packages":
        print("\n".join(unused_packages()))
        return 0
    return offer_caches(interactive=sys.stdin.isatty())


if __name__ == "__main__":
    sys.exit(main())
