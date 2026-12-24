"""Applies dictionary corrections to transcribed text before injection (MCC-55).

An exact case-insensitive match to a term or one of its known variants is
always corrected to the canonical spelling. Anything close enough — measured
by `difflib`'s sequence-matching ratio, no extra dependency — but not exact
also gets corrected, so the STT engine's exact way of mangling a word doesn't
have to be captured as a `variants` entry in advance. Everything else —
spacing, punctuation — passes through untouched; sentence-level
capitalization is `TextProcessor`'s job and runs after this.

A name can also be written with another spelling of the same sound, "Caden"
for "Kaeden", which is too far off for the ratio (MCC-262). Entries matched
by sound (``DictionaryEntry.by_sound``) catch those: same sound key, and a
looser ratio (``sounds``). It is tried last, one word at a time, against the
term itself and not its variants.

An ordinary English word is never changed for looking or sounding like a
term (``sounds.is_common``), only for being listed as a term or variant.

Fuzzy matching compares a phrase only with candidates that have the same
number of words. A two-word phrase such as "at liatrio" is close enough to
the one-word term "liatrio" to pass the threshold, and it would swallow
the "at". A phrase that is exactly a term with its spaces removed
("en gen" for "EnGen") still matches, as long as no symbol word is in it.

Address terms (MCC-192). This pass runs before address ITN, so it repairs a
domain the engine split up ("lee at treo" -> "liatrio") before the
spurious "at" can become a second "@". Next to an address (an "at" or
"dot" beside the phrase, or ".com" stuck to it), entries flagged
``address`` are tried first. They may also match a phrase of up to
``_ADDRESS_MAX_WORDS`` words with the spaces removed, and they are written
lowercase and unspaced.
"""

import re
from difflib import SequenceMatcher

from verbal_code import sounds
from verbal_code.dictionary import DictionaryEntry, DictionaryStore

_TOKEN_RE = re.compile(r"(?P<word>\w+(?:'\w+)*)|(?P<sep>\W+)")

# Fuzzy matching below this length produces too many false-positive hits
# ("a", "an", "or" are a short edit away from all sorts of real words).
_MIN_FUZZY_LEN = 3

DEFAULT_FUZZY_THRESHOLD = 0.82

# Longest split-up domain an address entry is matched against ("lee a trio").
_ADDRESS_MAX_WORDS = 4

# Words beside a phrase that mark it as part of an address. Phrases that
# contain one of these are never joined up, so "lia trio dot" can't
# swallow the "dot".
_ADDRESS_NEIGHBOURS = frozenset({"at", "dot"})


#: The entry a phrase stands for, and what to write after its term ("'s").
type _Match = tuple[DictionaryEntry, str]


def _joined(candidate: str) -> str:
    return "".join(candidate.split()).lower()


def _tokenize(text: str) -> list[tuple[bool, str]]:
    tokens: list[tuple[bool, str]] = []
    for m in _TOKEN_RE.finditer(text):
        word = m.group("word")
        if word is not None:
            tokens.append((True, word))
        else:
            tokens.append((False, m.group("sep")))
    return tokens


def _letter_mask(text: str) -> int:
    mask = 0
    for c in text:
        mask |= 1 << (ord(c) & 63)
    return mask


class _Candidates:
    """Texts to compare a phrase with by spelling. Most are ruled out by
    their length and letters alone, which can't change the result: it only
    skips a comparison that could not reach the threshold."""

    def __init__(self) -> None:
        self._items: list[tuple[str, int, int, DictionaryEntry]] = []

    def add(self, text: str, entry: DictionaryEntry) -> None:
        self._items.append((text, len(text), _letter_mask(text), entry))

    def closest(self, phrase: str, threshold: float) -> DictionaryEntry | None:
        best_entry, best_ratio = None, threshold
        size, mask = len(phrase), _letter_mask(phrase)
        for text, length, letters, entry in self._items:
            shared = min(size - (mask & ~letters).bit_count(),
                         length - (letters & ~mask).bit_count())
            if 2 * shared <= best_ratio * (size + length):
                continue
            ratio = SequenceMatcher(None, phrase, text).ratio()
            if ratio > best_ratio:
                best_entry, best_ratio = entry, ratio
        return best_entry


class _Index:
    """The enabled entries, arranged for looking phrases up."""

    def __init__(self, entries: list[DictionaryEntry], match_by_sound: bool):
        self.exact: dict[str, DictionaryEntry] = {}
        self.joined: dict[str, DictionaryEntry] = {}
        self.by_words: dict[int, _Candidates] = {}
        self.address_by_words: dict[int, _Candidates] = {}
        self.address_joined = _Candidates()
        self.by_sound: dict[str, list[DictionaryEntry]] = {}
        self.max_words = 0
        for entry in entries:
            for candidate in (entry.term, *entry.variants):
                lowered, joined = candidate.lower(), _joined(candidate)
                words = len(candidate.split())
                self.max_words = max(self.max_words, words)
                self.exact.setdefault(lowered, entry)
                self.joined.setdefault(joined, entry)
                self.by_words.setdefault(words, _Candidates()).add(lowered, entry)
                if entry.address:
                    self.address_by_words.setdefault(
                        words, _Candidates()).add(lowered, entry)
                    self.address_joined.add(joined, entry)
            if entry.address:
                self.max_words = max(self.max_words, _ADDRESS_MAX_WORDS)
            if match_by_sound and entry.by_sound:
                key = sounds.term_key(entry.term)
                if key:
                    self.by_sound.setdefault(key, []).append(entry)


class DictionaryCorrector:
    """Runs transcribed text through a `DictionaryStore` and returns the
    corrected text. See MCC-54 for the store this reads from."""

    def __init__(
        self,
        store: DictionaryStore,
        fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
        match_by_sound: bool = True,
    ) -> None:
        self._store = store
        self._threshold = fuzzy_threshold
        self._match_by_sound = match_by_sound
        self._memo: dict[tuple, _Match | None] | None = None
        # The index and the entries it was built from, replaced together:
        # an edit in the dictionary window counts from the next dictation.
        self._indexed: tuple[tuple, _Index] | None = None

    def for_one_dictation(self) -> DictionaryCorrector:
        """A corrector that remembers each phrase's match, for live typing,
        which corrects the same words many times over (MCC-256). Drop it
        with the dictation: it holds dictated words, and it doesn't see
        entries edited meanwhile."""
        corrector = DictionaryCorrector(self._store, self._threshold,
                                        self._match_by_sound)
        corrector._memo = {}
        return corrector

    def correct(self, text: str) -> str:
        entries = [e for e in self._store.entries if e.enabled]
        if not entries or not text:
            return text

        index = self._index(entries)
        max_phrase_words = index.max_words

        tokens = _tokenize(text)
        word_idx = [i for i, (is_word, _) in enumerate(tokens) if is_word]

        i = 0
        while i < len(word_idx):
            max_n = min(max_phrase_words, len(word_idx) - i)
            for n in range(max_n, 0, -1):
                if n > 1 and not self._is_contiguous_phrase(tokens, word_idx, i, n):
                    continue
                start = word_idx[i]
                end = word_idx[i + n - 1]
                words = [tokens[j][1] for j in word_idx[i : i + n]]
                in_address = self._in_address_context(tokens, start, end)
                match = self._best_match(words, index, in_address)
                if match is not None:
                    entry, ending = match
                    tokens[start : end + 1] = [
                        (True, self._written(entry, in_address) + ending)
                    ]
                    word_idx = [
                        k for k, (is_word, _) in enumerate(tokens) if is_word
                    ]
                    i += 1
                    break
            else:
                i += 1

        return "".join(t for _, t in tokens)

    @staticmethod
    def _written(entry: DictionaryEntry, in_address: bool) -> str:
        if in_address and entry.address:
            return "".join(entry.term.split()).lower()
        return entry.term

    def _index(self, entries: list[DictionaryEntry]) -> _Index:
        state = tuple((e.term, tuple(e.variants), e.address, e.sound)
                      for e in entries)
        indexed = self._indexed
        if indexed is None or indexed[0] != state:
            indexed = self._indexed = (state, _Index(entries, self._match_by_sound))
        return indexed[1]

    def _best_match(
        self, words: list[str], index: _Index, in_address: bool
    ) -> _Match | None:
        if self._memo is None:
            return self._find_match(words, index, in_address)
        key = (*words, in_address)
        if key not in self._memo:
            self._memo[key] = self._find_match(words, index, in_address)
        return self._memo[key]

    def _find_match(
        self, words: list[str], index: _Index, in_address: bool
    ) -> _Match | None:
        lowered = " ".join(words).lower()
        entry = index.exact.get(lowered)
        if entry is not None:
            return entry, ""

        joinable = len(words) > 1 and not any(
            w.lower() in _ADDRESS_NEIGHBOURS for w in words
        )
        joined = "".join(words).lower()
        if joinable:
            entry = index.joined.get(joined)
            if entry is not None:
                return entry, ""

        if len(lowered) < _MIN_FUZZY_LEN:
            return None
        common = len(words) == 1 and sounds.is_common(lowered)
        # A term with an ending keeps it: "kaeden's" is "Kaeden's". An
        # ordinary plural ("swifts") isn't the term Swift.
        for base, ending in sounds.split_ending(lowered)[1:]:
            entry = index.exact.get(base)
            if entry is not None and (ending == "'s" or not common):
                return entry, ending
        if common:
            return None

        if in_address:
            # Address terms win next to an address; elsewhere every entry is
            # weighed the same.
            entry = self._closest(index.address_by_words, lowered, len(words))
            if entry is None and joinable:
                entry = index.address_joined.closest(joined, self._threshold)
        if entry is None:
            entry = self._closest(index.by_words, lowered, len(words))
        if entry is not None:
            # Close enough with the "'s" still on: it isn't part of the term.
            possessive = (lowered.endswith("'s")
                          and not entry.term.lower().endswith("'s"))
            return entry, "'s" if possessive else ""
        return self._sounds_like(words[0], index) if len(words) == 1 else None

    def _closest(
        self, by_words: dict[int, _Candidates], lowered: str, word_count: int
    ) -> DictionaryEntry | None:
        candidates = by_words.get(word_count)
        return candidates and candidates.closest(lowered, self._threshold)

    @staticmethod
    def _sounds_like(word: str, index: _Index) -> _Match | None:
        """The term that sounds like ``word``, and the "'s" or "s" to put
        back after it."""
        if not index.by_sound:
            return None
        for base, ending in sounds.split_ending(word):
            if len(base) < _MIN_FUZZY_LEN or (ending and sounds.is_common(base)):
                continue
            same = index.by_sound.get(sounds.sound_key(base), ())
            best = max(same, default=None,
                       key=lambda e: sounds.closeness(base, e.term))
            if best is not None and sounds.closeness(base, best.term):
                return best, ending
        return None

    @staticmethod
    def _in_address_context(
        tokens: list[tuple[bool, str]], start: int, end: int
    ) -> bool:
        """True when the phrase at tokens[start..end] sits in an address:
        an "at" before it, an "at" or "dot" after it, or a "." or "@"
        joining it to the next or previous word ("treo.com")."""
        before = tokens[start - 1][1] if start >= 1 else ""
        after = tokens[end + 1][1] if end + 1 < len(tokens) else ""
        if (before in (".", "@") and start >= 2) or (
            after in (".", "@") and end + 2 < len(tokens)
        ):
            return True
        prev_word = tokens[start - 2][1].lower() if start >= 2 else ""
        next_word = tokens[end + 2][1].lower() if end + 2 < len(tokens) else ""
        return prev_word == "at" or next_word in _ADDRESS_NEIGHBOURS

    @staticmethod
    def _is_contiguous_phrase(
        tokens: list[tuple[bool, str]], word_idx: list[int], i: int, n: int
    ) -> bool:
        """True when the n words starting at word_idx[i] are separated only
        by whitespace — a comma, period, or newline between them means
        they're not one phrase and shouldn't be merged into a match."""
        for k in range(i, i + n - 1):
            sep_index = word_idx[k] + 1
            if not tokens[sep_index][1].isspace():
                return False
        return True
