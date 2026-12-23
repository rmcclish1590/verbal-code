"""What live typing may type now, and what must wait (MCC-256).

The engine hands over committed text in pieces. It never revises them, but a
piece can end inside a word, and the text pipeline needs whole phrases: a
dictionary term, "new line", or "ryan at example dot com" can be split over
several pieces. Text that is typed can't be taken back, so :class:`LiveText`
types only what the next words can't change:

* It runs the whole pipeline over everything committed so far, never over a
  piece alone, so the finished dictation reads as it would in batch mode.
* It repeats that with likely continuations added (the rest of a command, an
  address, a dictionary term) and types only the start all results share.

The rest waits for the next piece, or for :meth:`finish`.
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Callable, Iterable
from difflib import SequenceMatcher

from verbal_code.injector import TextProcessor

#: What the user might say next, as far as it can change words already said:
#: a plain word, a command (it takes the mark before it), an address.
_CONTINUATIONS = (
    " word", ", word", " comma", " new line", " bullet point",
    " at example dot com", " dot com", " dot example at example dot com",
    " dash example dot com", " underscore example at example dot com",
)
#: More of them, for a last word that is only half of something.
_COMPLETIONS = {
    "new": (" line", " paragraph"), "full": (" stop",),
    "question": (" mark",), "exclamation": (" mark", " point"),
    "bullet": (" point",),
    **dict.fromkeys(
        ("dot", "at", "dash", "hyphen", "underscore", "slash", "colon", "plus"),
        (" example", " com", " example dot com", " example at example dot com",
         " slash slash example dot com", " slash example dot com",
         " example.com", " a", " 5 at example dot com")),
    **dict.fromkeys(
        ("http", "https", "s", "p", "w", "www"),
        (" colon slash slash example dot com", " dot example dot com",
         " w dot example dot com", " w w dot example dot com")),
}
#: Raw text older than this many characters is settled when that changes
#: nothing, so a long dictation doesn't reprocess all of itself every time.
_WINDOW_CHARS = 120
#: How close the last words must be to the start of a dictionary phrase to
#: wait for the rest of it. Low on purpose: a false match only adds delay.
_PHRASE_START_RATIO = 0.7

_LAST_SPACE = re.compile(r"\s(?=\S*$)")


def _word(token: str) -> str:
    return "".join(c for c in token.lower() if c.isalnum())


def text_after(done: str, full: str) -> str:
    """The part of ``full`` that comes after ``done``, where both transcribe
    the same recording, maybe with small differences: the last words they
    share mark the place, so nothing is repeated."""
    tokens = [(m.start(), _word(m.group())) for m in re.finditer(r"\S+", full)]
    a = [w for w in map(_word, done.split()) if w]
    b = [(start, w) for start, w in tokens if w]
    if not a:
        return full
    matcher = SequenceMatcher(None, a, [w for _, w in b], autojunk=False)
    blocks = [m for m in matcher.get_matching_blocks() if m.size]
    if blocks:
        last = blocks[-1]
        after = last.b + last.size + len(a) - (last.a + last.size)
    else:
        after = len(a)
    if after >= len(b):
        return ""
    return full[b[after][0]:]


class LiveText:
    """One live dictation's text, from committed pieces to typed characters.

    ``correct`` is the dictionary and address passes (raw text in, text
    out, no side effects); ``processor`` a fresh :class:`TextProcessor`;
    ``phrases`` the dictionary's terms and variants."""

    def __init__(self, correct: Callable[[str], str], processor: TextProcessor,
                 phrases: Iterable[str] = (),
                 address_phrases: Iterable[str] = ()):
        self._correct = correct
        self._processor = processor
        self._phrases = [p for p in ("".join(p.lower().split()) for p in phrases)
                         if len(p) > 1]
        self._longest = max((len(p.split()) for p in address_phrases), default=0)
        # "begin | address": the rest of a configured begin phrase, and then
        # an address.
        rests = {" ".join(p.split()[k:]) for p in address_phrases
                 for k in range(1, len(p.split()))}
        self._continuations = _CONTINUATIONS + tuple(
            f" {rest} example at example dot com" for rest in sorted(rests))
        #: Everything committed so far, as the engine wrote it.
        self.raw = ""
        self._window = 0  # raw[:_window] is settled: typed and closed
        self._typed = ""  # typed since then

    # ── The pipeline ──

    def _render(self, raw: str) -> str:
        """``raw`` (from the window on) as text to type; changes no state."""
        return copy.deepcopy(self._processor).process(self._correct(raw))

    def add(self, piece: str) -> str:
        """Take a committed piece; return the text that is safe to type.
        Call :meth:`typed` once it has been typed."""
        self.raw += piece
        pending = self.raw[self._window:]
        cut = _LAST_SPACE.search(pending)
        if cut is None:
            return ""  # only (part of) one word yet
        whole = self._before_phrase_start(pending[:cut.start()])
        if not whole.strip():
            return ""
        words = whole.split()
        safe = self._render(pending)
        for continuation in (*_COMPLETIONS.get(_word(words[-1]), ()),
                             *self._continuations):
            result = self._render(whole + continuation)
            safe = os.path.commonprefix((safe, result)).rstrip()
            if len(safe) <= len(self._typed):
                return ""  # nothing new is certain
        return safe[len(self._typed):] if safe.startswith(self._typed) else ""

    def _before_phrase_start(self, text: str) -> str:
        """``text`` without the last words when they may be the start of a
        dictionary phrase (its matching joins and bends words)."""
        if not self._phrases:
            return text
        starts = [m.start() for m in re.finditer(r"\S+", text)][-6:]
        for start in starts:
            tail = "".join(_word(w) for w in text[start:].split())
            if tail and any(self._may_start(tail, p) for p in self._phrases):
                return text[:start]
        return text

    @staticmethod
    def _may_start(tail: str, phrase: str) -> bool:
        head = phrase[:len(tail)]
        if tail == head:
            return True
        return (len(tail) >= 3 and len(tail) <= len(phrase) + 2
                and SequenceMatcher(None, tail, head).ratio() >= _PHRASE_START_RATIO)

    def typed(self, text: str) -> None:
        """``text`` (what :meth:`add` returned) is on screen."""
        self._typed += text
        self._settle()

    def _settle(self) -> None:
        """Close the oldest part of a long dictation: only at a word where
        processing the two parts apart gives exactly the same text."""
        pending = self.raw[self._window:]
        if len(pending) < 2 * _WINDOW_CHARS:
            return
        whole = self._render(pending)
        for match in reversed(list(re.finditer(r"\s+(?=\S)",
                                               pending[:_WINDOW_CHARS]))):
            head, rest = pending[:match.start()], pending[match.start():]
            processor = copy.deepcopy(self._processor)
            done = processor.process(self._correct(head))
            after = copy.deepcopy(processor).process(self._correct(rest.lstrip()))
            if (self._typed.startswith(done) and done + after == whole):
                self._processor = processor
                self._window += match.end()
                self._typed = self._typed[len(done):]
                return

    def finish(self, piece: str = "") -> str:
        """The dictation is over: everything still to type."""
        self.raw += piece
        pending = self.raw[self._window:]
        if not pending.strip():
            return ""
        final = self._render(pending)
        if final.startswith(self._typed):
            return final[len(self._typed):]
        # A continuation nobody listed changed a typed word. That word stays;
        # go on from where the two texts part, at the start of a word:
        # repeating a word is better than losing one.
        shared = os.path.commonprefix((final, self._typed))
        cut = _LAST_SPACE.search(shared)
        rest = final[cut.end() if cut else 0:]
        return rest if self._typed[-1].isspace() else " " + rest

    def replace_rest(self, full: str) -> None:
        """The stream broke, and ``full`` is the whole recording transcribed
        again: keep what was committed and take only what follows it. The
        last committed word may be half a word; it isn't typed yet, so it
        comes from ``full`` too."""
        if full.strip():
            cut = _LAST_SPACE.search(self.raw)
            self.raw = self.raw[:cut.end()] if cut else ""
        rest = text_after(self.raw, full).strip()
        if rest:
            gap = "" if not self.raw or self.raw[-1].isspace() else " "
            self.raw += gap + rest
