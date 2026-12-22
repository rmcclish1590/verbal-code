import logging
import os
import re
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from verbal_code.address_itn import looks_like_address

logger = logging.getLogger("verbal_code")

_SUBPROCESS_TIMEOUT = 10

# Slow applications process the synthesized Ctrl+V asynchronously; restoring the
# clipboard too early makes them paste the restored (old) contents instead.
_PASTE_SETTLE_SECONDS = 0.3


class InjectionError(RuntimeError):
    """Raised when an injection attempt fails to deliver the text.

    Injectors must raise (not just log) on failure so the app can surface
    the error to the user instead of reporting a successful dictation while
    the text was silently lost.
    """


class InjectorBase(ABC):
    """Abstract base for all text-injection strategies."""

    @abstractmethod
    def inject(self, text: str) -> None:
        """Type ``text`` into the currently focused window."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the required system tools are present."""
        ...


class XdotoolInjector(InjectorBase):
    """Injects text by simulating keyboard events via xdotool."""

    def __init__(self, typing_delay_ms: int = 0):
        self.typing_delay_ms = typing_delay_ms

    def inject(self, text: str) -> None:
        """Type ``text`` using ``xdotool type``."""
        cmd = ["xdotool", "type", "--clearmodifiers"]
        if self.typing_delay_ms > 0:
            cmd += ["--delay", str(self.typing_delay_ms)]
        cmd += ["--", text]
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=_SUBPROCESS_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            raise InjectionError(
                f"xdotool timed out after {_SUBPROCESS_TIMEOUT}s"
            ) from exc
        except FileNotFoundError as exc:
            raise InjectionError("xdotool is not installed") from exc
        if result.returncode != 0:
            raise InjectionError(f"xdotool failed: {result.stderr.strip()}")

    def type_then_return(self, text: str) -> None:
        """Type ``text`` and press Return for each line break it ends in.

        ``xdotool type`` sends "\\n" as the Linefeed key where the keymap has
        one (Mint 27's does): a terminal and Chrome take it as Enter, GTK
        editors and LibreOffice ignore it (MCC-251).
        """
        body = text.rstrip("\n")
        if body:
            self.inject(body)
        cmd = ["xdotool", "key", "--clearmodifiers"]
        cmd += ["Return"] * (len(text) - len(body))
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=_SUBPROCESS_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            raise InjectionError("Return keystroke timed out") from exc
        except FileNotFoundError as exc:
            raise InjectionError("xdotool is not installed") from exc
        if result.returncode != 0:
            raise InjectionError(
                f"Return keystroke failed: {result.stderr.strip()}"
            )

    def is_available(self) -> bool:
        """Return True when xdotool is on PATH."""
        return shutil.which("xdotool") is not None



# Clipboard TARGETS that indicate plain-text content xclip can round-trip.
_TEXT_CLIPBOARD_TARGETS = {
    "UTF8_STRING",
    "STRING",
    "TEXT",
    "COMPOUND_TEXT",
    "text/plain",
    "text/plain;charset=utf-8",
}


class ClipboardInjector(InjectorBase):
    """Injects text by writing to the clipboard then pasting with Ctrl+V.

    Previous plain-text clipboard contents are saved and restored so the
    user's clipboard is not permanently overwritten.  Non-text content
    (images, file copies) cannot be round-tripped through xclip, so no
    restore is attempted for it — the dictated text stays on the clipboard
    instead of being replaced by an empty string.
    """

    def inject(self, text: str) -> None:
        """Paste ``text`` via xclip + xdotool Ctrl+V."""
        saved_clipboard = self._save_clipboard()
        self._write_clipboard(text)
        try:
            self._press_paste()
        except InjectionError:
            # The dictation is already on the clipboard; leave it there so
            # the user can recover it with a manual paste.
            logger.warning("Paste failed; dictated text left on the clipboard")
            raise
        time.sleep(_PASTE_SETTLE_SECONDS)
        if saved_clipboard is not None:
            self._restore_clipboard(saved_clipboard, injected=text)

    def _save_clipboard(self) -> str | None:
        """Return the clipboard text to restore later, or None to skip restore.

        None means the clipboard is empty, unreadable, or holds non-text
        content — in every such case actively writing a "restored" value
        would destroy more than it saves.
        """
        targets = self._clipboard_targets()
        if targets is None:
            return None
        if not targets & _TEXT_CLIPBOARD_TARGETS:
            logger.debug(
                "Clipboard holds non-text content that cannot be restored "
                "after pasting; the dictated text will remain on the clipboard"
            )
            return None
        return self._read_clipboard()

    def _clipboard_targets(self) -> set[str] | None:
        """Return the clipboard's advertised TARGETS, or None if unreadable."""
        try:
            result = subprocess.run(
                ["xclip", "-selection", "clipboard", "-o", "-t", "TARGETS"],
                capture_output=True,
                text=True,
                timeout=_SUBPROCESS_TIMEOUT,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return None
        if result.returncode != 0:  # empty clipboard, or no owner
            return None
        return {line.strip() for line in result.stdout.splitlines() if line.strip()}

    def _read_clipboard(self) -> str | None:
        """Return the clipboard text, or None when it cannot be read.

        A failed read must be distinguished from an empty clipboard: callers
        skip the restore on None rather than overwrite the clipboard with an
        empty string.
        """
        try:
            result = subprocess.run(
                ["xclip", "-selection", "clipboard", "-o"],
                capture_output=True,
                text=True,
                timeout=_SUBPROCESS_TIMEOUT,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return None
        if result.returncode != 0:
            return None
        return result.stdout

    def _write_clipboard(self, text: str) -> None:
        try:
            # stdout/stderr go to DEVNULL rather than pipes: xclip forks a
            # daemon that inherits them, and reading a pipe to EOF would block
            # until the daemon exits (i.e. until the clipboard is replaced).
            write_result = subprocess.run(
                ["xclip", "-selection", "clipboard"],
                input=text,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=_SUBPROCESS_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            raise InjectionError("xclip write timed out") from exc
        except FileNotFoundError as exc:
            raise InjectionError("xclip is not installed") from exc
        if write_result.returncode != 0:
            raise InjectionError(
                f"xclip write failed with exit code {write_result.returncode}"
            )

    def _press_paste(self) -> None:
        try:
            result = subprocess.run(
                ["xdotool", "key", "--clearmodifiers", "ctrl+v"],
                capture_output=True,
                text=True,
                timeout=_SUBPROCESS_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            raise InjectionError("paste keystroke timed out") from exc
        except FileNotFoundError as exc:
            raise InjectionError("xdotool is not installed") from exc
        if result.returncode != 0:
            raise InjectionError(
                f"paste keystroke failed: {result.stderr.strip()}"
            )

    def _restore_clipboard(self, saved: str, injected: str) -> None:
        """Write ``saved`` back, unless the user changed the clipboard meanwhile.

        Anything copied during the paste-settle window must win over the
        restore; the clipboard is only restored while it still holds the
        text this injector put there.
        """
        current = self._read_clipboard()
        if current is not None and current != injected:
            logger.debug(
                "Clipboard changed during the paste settle window; "
                "leaving it untouched"
            )
            return
        try:
            subprocess.run(
                ["xclip", "-selection", "clipboard"],
                input=saved,
                text=True,
                timeout=_SUBPROCESS_TIMEOUT,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            logger.warning("Failed to restore clipboard")

    def is_available(self) -> bool:
        """Return True when both xclip and xdotool are on PATH."""
        return shutil.which("xclip") is not None and shutil.which("xdotool") is not None


def ydotool_socket(env: dict[str, str] | None = None) -> str:
    """Where ``ydotool`` (1.0) looks for its daemon: ``$YDOTOOL_SOCKET``,
    else ``$XDG_RUNTIME_DIR/.ydotool_socket``, else /tmp/.ydotool_socket."""
    env = os.environ if env is None else env
    if env.get("YDOTOOL_SOCKET"):
        return env["YDOTOOL_SOCKET"]
    return os.path.join(env.get("XDG_RUNTIME_DIR") or "/tmp", ".ydotool_socket")


YDOTOOLD_HINT = (
    "ydotool's daemon isn't running, so nothing can be typed. "
    "Start it with: systemctl --user enable --now ydotool (it needs the "
    "'input' group: sudo usermod -aG input $USER, then log out and back in)."
)


class YdotoolInjector(InjectorBase):
    """Injects text via ydotool (works under Wayland without X11).

    ydotool 1.0 only talks to its daemon, ydotoold. Its socket is checked
    on every ``inject``, not when the injector is chosen: the daemon is
    often started after the app (README → Wayland), and falling back to
    xdotool for the session would type nothing into native Wayland windows
    without an error (MCC-219, MCC-39).
    """

    def inject(self, text: str) -> None:
        """Type ``text`` using ``ydotool type``."""
        if not os.path.exists(ydotool_socket()):
            raise InjectionError(YDOTOOLD_HINT)
        try:
            result = subprocess.run(
                ["ydotool", "type", "--", text],
                capture_output=True,
                text=True,
                timeout=_SUBPROCESS_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            raise InjectionError(
                f"ydotool timed out after {_SUBPROCESS_TIMEOUT}s"
            ) from exc
        except FileNotFoundError as exc:
            raise InjectionError("ydotool is not installed") from exc
        if result.returncode != 0:
            raise InjectionError(f"ydotool failed: {result.stderr.strip()}")

    def is_available(self) -> bool:
        """Return True when ydotool is on PATH (the daemon is checked per
        dictation, in ``inject``)."""
        return shutil.which("ydotool") is not None


#: ``injection.multiline`` values (MCC-251).
MULTILINE_MODES = ("paste", "type")
DEFAULT_MULTILINE = "paste"


class HybridInjector(InjectorBase):
    """Types short fragments, pastes long ones and multi-line ones.

    Keystroke simulation feels natural for short dictations but scales
    linearly with text length (and multiplies with ``delay_ms``); a clipboard
    paste lands a long dictation instantly.  ``threshold`` is the character
    count at which pasting takes over.

    A line break inside the text is pasted whatever the length: typed, it is
    the Enter key, which sends the message in a chat app and makes a list
    editor add a bullet of its own (MCC-251).  A break only at the end is
    typed, with the Return key: a shell runs a typed line, not a pasted one.
    ``multiline="type"`` turns both rules off.
    """

    def __init__(
        self,
        typing_injector: XdotoolInjector,
        clipboard_injector: InjectorBase,
        threshold: int,
        multiline: str = DEFAULT_MULTILINE,
    ):
        self._typing = typing_injector
        self._clipboard = clipboard_injector
        self.threshold = threshold
        self.multiline = multiline

    def inject(self, text: str) -> None:
        """Route ``text`` to typing or clipboard paste, by its length and
        its line breaks."""
        breaks = self.multiline == "paste" and "\n" in text
        break_inside = breaks and "\n" in text.rstrip("\n")
        if (
            len(text) >= self.threshold or break_inside
        ) and self._clipboard.is_available():
            logger.debug(
                "Text is %d chars (threshold %d, line breaks inside: %s): "
                "using clipboard paste",
                len(text),
                self.threshold,
                break_inside,
            )
            try:
                self._clipboard.inject(text)
                return
            except InjectionError as exc:
                logger.warning(
                    "Clipboard paste failed (%s); falling back to typing", exc
                )
        if breaks and not break_inside:
            self._typing.type_then_return(text)
        else:
            self._typing.inject(text)

    def is_available(self) -> bool:
        """Available when either underlying strategy is."""
        return self._typing.is_available() or self._clipboard.is_available()


#: ``injection.bullet_marker`` values: what "bullet point" types (MCC-250).
#: "-" is the default because Markdown editors and chat apps turn "- " at the
#: start of a line into a real list.
BULLET_MARKERS = ("-", "\u2022", "*")
DEFAULT_BULLET_MARKER = "-"

# Stands for "bullet point" in the table below; ``_replace_commands`` types
# the line break and the marker, which depend on where the bullet lands.
_BULLET = "bullet"

# Spoken command phrases → replacement text, in the order the alternation
# tries them (longer phrases first, so "new paragraph" wins over a "new
# line" prefix). "semicolon" never matches "colon": \b needs a word start.
_COMMAND_PHRASES: list[tuple[str, str]] = [
    (r"new paragraph", "\n\n"),
    (r"new ?line", "\n"),
    (r"full stop", "."),
    (r"period", "."),
    (r"comma", ","),
    (r"question mark", "?"),
    (r"exclamation (?:mark|point)", "!"),
    (r"semicolon", ";"),
    (r"colon", ":"),
    (r"ellipsis", "..."),
    (r"bullet[ -]?point", _BULLET),
]

_MARKS = ".,!?;:"
# A command word, plus whatever the engine wrote around it, typed as the
# command's own mark (MCC-245). Engines that punctuate (Parakeet, Whisper)
# often hear "comma" and write "base, comma, run": one mark the engine put
# directly before the word (with the space after it) and one directly after
# it belong to the command. A mark that is part of a run, such as an
# ellipsis the engine wrote, is never taken, nor the last dot of a dotted
# abbreviation ("e.g. comma" keeps "e.g."). The \s* swallows the space
# before the word, so the mark attaches to the preceding word. One pass over
# the text, so no command can take a mark another command produced.
_COMMAND = re.compile(
    rf"(?P<before>(?<![{_MARKS}])(?<!\.\w)[{_MARKS}])?\s*"
    r"\b(?:" + "|".join(f"(?P<c{i}>{phrase})"
                        for i, (phrase, _) in enumerate(_COMMAND_PHRASES))
    + rf")\b(?P<after>[{_MARKS}](?![{_MARKS}]))?",
    re.IGNORECASE,
)
# The period an engine writes at the end of a bullet item (MCC-250). Like
# the marks above, never part of a run or of a dotted abbreviation.
_ITEM_PERIOD = re.compile(rf"(?<![{_MARKS}])(?<!\.\w)\.\s*$")
# The engine ended a sentence after the command word ("first, comma.
# Finish") and capitalised the next word; when the command's comma, colon
# or semicolon wins, that capital goes too. Not "I", not a word with
# another capital (an acronym, a name like McClish), and not a day or
# month, which keep their capital mid-sentence.
_ENGINE_CAPITAL = re.compile(
    r"^(\s+)([A-Z])([a-z]+(?:['\u2019][a-z]+)?)\b(?![@\w.-]\w)"
)
_KEEP_CAPITAL = frozenset({
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
})

# Exactly two repeats of a mark collapse; longer runs (an ellipsis) are left
# alone.
_DUPLICATE_PUNCTUATION = re.compile(r"(?<![.,!?;:])([.,!?;:])\1(?!\1)")
_PUNCT_BEFORE_NEWLINE = re.compile(r"[ \t]+(\n)")
_SPACE_AFTER_NEWLINE = re.compile(r"(\n+)[ \t]+")
_SENTENCE_START = re.compile(r"([.!?]\s+|\n\s*)([a-z]\S*)")
# A segment's leading mark, when the segment before it already ended in one
# (live typing, MCC-245): "code base, comma" then ", run a test".
_LEADING_MARK = re.compile(rf"^\s*[{_MARKS}](?![{_MARKS}])\s*")


def _capitalize_sentence_start(match: re.Match[str]) -> str:
    word = match.group(2)
    if looks_like_address(word):
        return match.group(0)
    return match.group(1) + word[0].upper() + word[1:]


def _command_mark(match: re.Match[str]) -> str:
    for i, (_, mark) in enumerate(_COMMAND_PHRASES):
        if match.group(f"c{i}") is not None:
            return mark
    return match.group(0)  # unreachable: one phrase group always matches


def _lower_engine_capital(text: str) -> str:
    match = _ENGINE_CAPITAL.match(text)
    if not match or (match.group(2) + match.group(3)).lower() in _KEEP_CAPITAL:
        return text
    return match.group(1) + match.group(2).lower() + text[match.end(2):]


@dataclass
class _LineState:
    """Where the text cursor is, carried from one streamed segment to the
    next (MCC-250)."""

    at_line_start: bool = True  # nothing typed on this line yet
    in_item: bool = False  # inside a bullet item


def _capitalize_first_letter(text: str) -> str:
    first_word = text.split(maxsplit=1)[0] if text.split() else ""
    if looks_like_address(first_word):
        return text  # ryan@liatrio.com, not Ryan@liatrio.com (MCC-189)
    for i, char in enumerate(text):
        if char.isalpha():
            return text[:i] + char.upper() + text[i + 1 :]
        if not char.isspace():
            break
    return text


def _replace_commands(text: str, marker: str, line: _LineState) -> str:
    """``text`` with every spoken command replaced; updates ``line.in_item``."""
    out = ""
    end = 0
    lower_next = False
    item_starts = False

    def plain(words: str) -> str:
        """The words between two commands, in the case their place needs."""
        if item_starts:
            return _capitalize_first_letter(words.lstrip())
        return _lower_engine_capital(words) if lower_next else words

    for match in _COMMAND.finditer(text):
        out += plain(text[end:match.start()])
        mark = _command_mark(match)
        ends_line = mark == _BULLET or "\n" in mark
        # A line break takes the engine's mark before it, but a question or
        # exclamation that ends a bullet item, or leads into one, is kept.
        if (match.group("before") in ("?", "!")
                and (mark == _BULLET or (ends_line and line.in_item))):
            out += match.group("before")
        if mark == _BULLET:
            on_new_line = out.endswith("\n") if out else line.at_line_start
            out += ("" if on_new_line else "\n") + marker + " "
        else:
            out += mark
        if ends_line:
            line.in_item = mark == _BULLET
        item_starts = mark == _BULLET
        lower_next = mark in (",", ";", ":") and match.group("after") in (".", "!", "?")
        end = match.end()
    rest = text[end:]
    if line.in_item:
        rest = _ITEM_PERIOD.sub("", rest)
    return out + plain(rest)


def _apply_punctuation_commands(
    text: str,
    marker: str = DEFAULT_BULLET_MARKER,
    line: _LineState | None = None,
) -> str:
    text = _replace_commands(text, marker, line or _LineState())
    text = _DUPLICATE_PUNCTUATION.sub(r"\1", text)
    text = _PUNCT_BEFORE_NEWLINE.sub(r"\1", text)
    text = _SPACE_AFTER_NEWLINE.sub(r"\1", text)
    return text


class TextProcessor:
    """Applies lightweight post-processing to raw transcription output.

    Translates spoken punctuation/formatting commands ("period", "comma",
    "new line", "bullet point", ...), capitalises sentence starts, and
    ensures each segment ends with a separator so consecutive injections do
    not run together.
    """

    def __init__(
        self,
        punctuation_commands: bool = True,
        bullet_marker: str = DEFAULT_BULLET_MARKER,
    ) -> None:
        self._capitalize_next: bool = True
        self._commands_enabled = punctuation_commands
        self._bullet_marker = bullet_marker
        self._line = _LineState()
        # The last segment ended in a mark: a mark that opens the next one
        # is the same command split across two streamed chunks (MCC-245).
        self._ended_with_mark = False

    def process(self, text: str) -> str:
        """Return ``text`` with commands applied, capitalisation, and a trailing
        separator."""
        if not text:
            return text
        if self._commands_enabled:
            text = _apply_punctuation_commands(
                text, self._bullet_marker, self._line)
            if self._ended_with_mark:
                text = _LEADING_MARK.sub("", text)
        if not text.strip():
            if "\n" in text:  # a segment that is only "new line"
                self._line.at_line_start = self._capitalize_next = True
            return text

        if self._capitalize_next:
            text = _capitalize_first_letter(text)
        text = _SENTENCE_START.sub(_capitalize_sentence_start, text)

        # Carry sentence state across segments: after "…stop." the next
        # dictation should start capitalised.
        last = text.rstrip(" ")[-1]
        self._capitalize_next = last in ".!?\n"
        self._ended_with_mark = last in _MARKS
        self._line.at_line_start = last == "\n"
        if (self._line.in_item
                and text.rsplit("\n", 1)[-1].strip() == self._bullet_marker):
            # The segment ended on the marker itself: the next one opens the
            # item, and a mark at its start belongs to the command.
            self._capitalize_next = self._ended_with_mark = True

        if not text[-1].isspace():
            text += " "
        return text

    def reset(self) -> None:
        """Reset state so the next segment is treated as a new session start."""
        self._capitalize_next = True
        self._ended_with_mark = False
        self._line = _LineState()


def _build_candidate_list(
    preferred: str,
    delay: int,
) -> list[InjectorBase]:
    """Return an ordered list of injectors with the preferred method first.

    With ``method: auto``, X11 prefers xdotool while Wayland prefers ydotool —
    xdotool/xclip only reach XWayland windows there, so they are kept solely
    as a last resort.
    """
    from verbal_code.hotkeys import is_wayland_session

    xdotool = XdotoolInjector(delay)
    clipboard = ClipboardInjector()
    ydotool = YdotoolInjector()

    if is_wayland_session():
        auto = [ydotool, xdotool, clipboard]
    else:
        auto = [xdotool, clipboard, ydotool]

    priority_map: dict[str, list[InjectorBase]] = {
        "xdotool": [xdotool, clipboard, ydotool],
        "clipboard": [clipboard, xdotool, ydotool],
        "ydotool": [ydotool, xdotool, clipboard],
    }
    return priority_map.get(preferred, auto)


DEFAULT_CLIPBOARD_THRESHOLD = 100


def create_injector(config: dict) -> InjectorBase:
    """Resolve and return the best available injector for the current system.

    Reads ``injection.method``, ``injection.delay_ms``,
    ``injection.clipboard_threshold`` and ``injection.multiline`` from
    ``config``.  Falls back through the full candidate list if the preferred
    tool is absent.  With ``method: auto`` on X11, typing injection is wrapped
    so dictations of ``clipboard_threshold`` characters or more, and those
    with line breaks inside, are pasted via the clipboard instead of typed.
    A threshold of 0 means "always type", line breaks included.
    """
    inj_cfg = config.get("injection", {})
    preferred: str = inj_cfg.get("method", "auto")
    delay: int = inj_cfg.get("delay_ms", 0)
    threshold: int = inj_cfg.get("clipboard_threshold", DEFAULT_CLIPBOARD_THRESHOLD)
    multiline: str = inj_cfg.get("multiline", DEFAULT_MULTILINE)

    resolved: InjectorBase | None = None
    for injector in _build_candidate_list(preferred, delay):
        if injector.is_available():
            resolved = injector
            break

    if resolved is None:
        logger.warning("No injector available, falling back to xdotool (may fail)")
        return XdotoolInjector(delay)

    if (
        preferred == "auto"
        and threshold > 0
        and isinstance(resolved, XdotoolInjector)
    ):
        clipboard = ClipboardInjector()
        if clipboard.is_available():
            logger.info(
                "Using injector: XdotoolInjector with clipboard paste for "
                "%d+ character texts%s",
                threshold,
                " and multi-line texts" if multiline == "paste" else "",
            )
            return HybridInjector(resolved, clipboard, threshold, multiline)

    logger.info("Using injector: %s", type(resolved).__name__)
    return resolved
