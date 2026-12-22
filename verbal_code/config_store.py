"""Atomic, comment-preserving updates to the user's config file.

The shipped config.yaml is documented through its comments, so rewrites must
round-trip them (ruamel.yaml) rather than dump a bare data structure.  Writes
go to a temp file in the same directory and are moved into place with
``os.replace`` so a crash mid-write can never leave a truncated config, and a
process-wide lock serializes the writers (tray model switch and hotkey editor
run on different threads).
"""

import contextlib
import logging
import os
import tempfile
import threading
from collections.abc import Callable
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.error import CommentMark
from ruamel.yaml.tokens import CommentToken

logger = logging.getLogger("verbal_code")

_write_lock = threading.Lock()

_DEFAULT_MODE = 0o644


def _make_yaml() -> YAML:
    yaml = YAML()  # round-trip mode: preserves comments, ordering, quoting
    yaml.default_flow_style = False
    yaml.preserve_quotes = True
    return yaml


def _split_comment(text: str, column: int) -> tuple[str, str]:
    """A value's comment text, split into what belongs to it and to the
    section it is in, and what introduces the next section: everything from
    the first comment line indented less than ``column``, with the blank
    lines before it (or the blank lines at the end)."""
    lines = text.splitlines(keepends=True)
    cut = next((i for i, line in enumerate(lines[1:], 1)
                if line.strip() and len(line) - len(line.lstrip()) < column),
               len(lines))
    while cut > 1 and not lines[cut - 1].strip():
        cut -= 1
    return "".join(lines[:cut]), "".join(lines[cut:])


def add_key(mapping: Any, key: str, value: Any) -> None:
    """Append ``key: value`` (a scalar or a flat section) to ``mapping``, a
    plain dict or a round-trip one. ruamel hangs the comments that introduce
    the *next* section on this one's last value, so a plain append would put
    the new key after them; here they stay in front of the section they
    describe (MCC-255)."""
    if not isinstance(mapping, CommentedMap) or not mapping:
        mapping[key] = value
        return
    holder: Any = mapping
    last: Any = next(reversed(mapping))
    while isinstance(holder[last], (CommentedMap, CommentedSeq)) and holder[last]:
        holder = holder[last]
        last = (len(holder) - 1 if isinstance(holder, CommentedSeq)
                else next(reversed(holder)))
    target, leaf = mapping, key  # where the moved comment hangs now
    if isinstance(value, dict) and value:
        value = target = CommentedMap(value)
        leaf = next(reversed(target))
    mapping[key] = value
    # ruamel keeps a map value's comment in slot 2, a list item's in slot 0.
    slot = 0 if isinstance(holder, CommentedSeq) else 2
    token = (holder.ca.items.get(last) or [None] * 4)[slot]
    if token is None:
        return
    own, moved = _split_comment(token.value, mapping.lc.col or 0)
    if moved:
        token.value = own
        target.ca.items[leaf] = [
            None, None, CommentToken("\n" + moved, CommentMark(0), None), None]


def comment_above(mapping: Any, key: str, text: str) -> None:
    """Put ``# text`` on its own line above ``key`` (round-trip maps only)."""
    if isinstance(mapping, CommentedMap):
        mapping.yaml_set_comment_before_after_key(
            key, before=text, indent=mapping.lc.col or 2)


def update_config(path: str, mutate: Callable[[dict], None]) -> None:
    """Read the YAML config at ``path``, apply ``mutate``, and write it back.

    The write is atomic and preserves comments; a missing file (or an empty
    one) starts from an empty mapping.  Raises ``OSError`` or a ruamel
    parsing error on failure — callers decide how to surface it.
    """
    with _write_lock:
        yaml = _make_yaml()
        directory = os.path.dirname(path) or "."
        os.makedirs(directory, exist_ok=True)

        if os.path.isfile(path):
            with open(path) as f:
                cfg = yaml.load(f) or {}
            mode = os.stat(path).st_mode & 0o777
        else:
            cfg = {}
            mode = _DEFAULT_MODE

        mutate(cfg)

        fd, tmp_path = tempfile.mkstemp(
            dir=directory, prefix=".config-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w") as f:
                yaml.dump(cfg, f)
            os.chmod(tmp_path, mode)
            os.replace(tmp_path, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise
