"""Which words sound alike, and which words are too common to touch (MCC-262).

A speech model writes the usual spelling of a name: "Caden" for "Kaeden".
Spelling alone can't tell that from "laden" or "Karen", but the sound can.
:func:`sound_key` gives words that sound alike the same key. It is a small
Metaphone: consonants only, plus the first vowel.

:func:`is_common` is the guard. No ordinary English word is ever changed
because it looks or sounds like a dictionary term. The lists come from SCOWL
(``scripts/build_word_lists.py``; ``WORD_LISTS_LICENSE``).
"""

import re
import unicodedata
from difflib import SequenceMatcher
from functools import cache, lru_cache
from pathlib import Path

#: Words with the same key must also be this close in spelling (difflib's
#: ratio): "Cayden" is 0.67 from "Kaeden", "kitten" 0.5.
MIN_SPELLING_RATIO = 0.6
#: A one-sound key ("K" for Kai) would match far too much.
_MIN_KEY = 2

_VOWELS = "aeiou"
_FRONT = "eiy"


class _WordList:
    """A sorted word file, searched in place: as a set of strings it would
    cost the daemon about 4 MB."""

    def __init__(self, data: bytes):
        self._data = data

    def __contains__(self, word: str) -> bool:
        data, key = self._data, word.encode()
        low, high = 0, len(data)
        while low < high:
            middle = (low + high) // 2
            start = data.rfind(b"\n", 0, middle) + 1
            end = data.find(b"\n", start)
            line = data[start:end]
            if line == key:
                return True
            if line < key:
                low = end + 1
            else:
                high = start
        return False


@cache
def _word_list(name: str) -> _WordList:
    return _WordList((Path(__file__).parent / name).read_bytes())


def is_common(word: str) -> bool:
    """An ordinary English word, or its possessive. Not a name."""
    lowered = word.lower().removesuffix("'s")
    return lowered in _word_list("common_words.txt")


def split_ending(word: str) -> list[tuple[str, str]]:
    """``word`` whole, and without a possessive or plural ending:
    [("Cadens", ""), ("Caden", "s")]. A name that simply ends in "s"
    ("James") isn't a plural."""
    ways = [(word, "")]
    if word.lower().endswith("'s"):
        ways.append((word[:-2], word[-2:]))
    elif (word[-1:] in "sS" and word[-2:-1] not in "sS'"
          and word.lower() not in _word_list("names_in_s.txt")):
        ways.append((word[:-1], word[-1:]))
    return ways


def _letters(word: str) -> str:
    plain = unicodedata.normalize("NFKD", word.lower())
    return "".join(c for c in plain if not unicodedata.combining(c))


@lru_cache(maxsize=4096)
def sound_key(word: str) -> str:
    """The consonant sounds of ``word`` and its first vowel, "KTN" for
    Kaeden and Caden. Empty when it has anything but Latin letters."""
    w = _letters(word)
    if not (w.isascii() and w.isalpha()):
        return ""
    if w[:2] in ("kn", "gn", "pn", "wr"):
        w = w[1:]
    elif w[0] == "x":
        w = "s" + w[1:]
    key: list[str] = []
    for i, c in enumerate(w):
        before = w[i - 1] if i else ""
        after = w[i + 1:i + 2]
        if c == before and c != "c":
            continue
        if c in _VOWELS:
            if i == 0:
                key.append(c.upper())
        elif c == "b":
            if not (before == "m" and not after):
                key.append("B")
        elif c == "c":
            if after == "h":
                hard = before == "s" or w[i + 2:i + 3] in ("r", "l")
                key.append("K" if hard else "X")
            elif after and after in _FRONT:
                if w[i + 1:i + 3] == "ia":
                    key.append("X")
                elif before != "s":
                    key.append("S")
            elif before != "c":
                key.append("K")
        elif c == "d":
            key.append("J" if w[i + 1:i + 3] in ("ge", "gi", "gy") else "T")
        elif c == "g":
            if after == "h" and w[i + 2:i + 3] not in tuple(_VOWELS):
                continue  # Leigh, Knight
            if after == "n" and i + 2 == len(w):
                continue  # sign
            if after and after in _FRONT and before != "g":
                if before != "d":
                    key.append("J")
            else:
                key.append("K")
        elif c == "h":
            if before not in tuple("cgpst") and after and after in _VOWELS:
                key.append("H")
        elif c == "k":
            if before != "c":
                key.append("K")
        elif c == "p":
            key.append("F" if after == "h" else "P")
        elif c == "q":
            key.append("K")
        elif c == "s":
            shh = after == "h" or w[i + 1:i + 3] in ("io", "ia")
            key.append("X" if shh else "S")
        elif c == "t":
            if after == "h":
                key.append("0")
            elif w[i + 1:i + 3] in ("io", "ia"):
                key.append("X")
            elif w[i + 1:i + 3] != "ch":
                key.append("T")
        elif c == "v":
            key.append("F")
        elif c in "wy":
            if after and after in _VOWELS:
                key.append(c.upper())
        elif c == "x":
            key.append("KS")
        elif c == "z":
            key.append("S")
        else:  # f j l m n r
            key.append(c.upper())
    return "".join(key)


def by_default(term: str) -> bool:
    """Match ``term`` by sound unless the user says otherwise: one word
    written with a capital, as names are. An abbreviation is spoken letter
    by letter, so what it would sound like as a word means nothing."""
    return (term.isalpha() and term != term.lower()
            and not (len(term) > 1 and term == term.upper()))


def term_key(term: str) -> str:
    """The key to match ``term`` with, or "" when it can't be matched by
    sound: more than one word, or too little to go by."""
    key = sound_key(term)
    return key if len(key) >= _MIN_KEY else ""


def closeness(word: str, term: str) -> float:
    """How close ``word`` is in spelling to ``term``, which has the same
    sound key; 0 when it isn't close enough."""
    ratio = SequenceMatcher(None, word.lower(), term.lower()).ratio()
    return ratio if ratio >= MIN_SPELLING_RATIO else 0.0


#: Other ways to write a sound, for :func:`examples`.
_CONSONANTS = (("k", "c"), ("ph", "f"), ("j", "g"))
_VOWEL_RUNS = (("a", "ae", "ai", "ay"), ("i", "y"), ("o", "oa"), ("u", "oo"))


def examples(term: str, limit: int = 6) -> list[str]:
    """Some spellings that would become ``term``, to show the user what
    matching by sound does. Made by the rules above, checked by the same."""
    key = term_key(term)
    if not key:
        return []
    found = {term.lower()}
    for _ in range(2):  # up to two changes, such as a consonant and a vowel
        for word in list(found):
            for groups, pattern in ((_CONSONANTS, "ph|[a-z]"),
                                    (_VOWEL_RUNS, "[aeiouy]+")):
                for m in re.finditer(pattern, word):
                    for group in groups:
                        if m.group() in group:
                            found.update(word[:m.start()] + new + word[m.end():]
                                         for new in group)
    good = [w for w in found
            if w != term.lower() and sound_key(w) == key
            and closeness(w, term) and not is_common(w)]
    # The simplest spellings first: what a speech model would write.
    good.sort(key=lambda w: (len(w), w))
    return [w.capitalize() for w in good[:limit]]
