"""Matching dictionary names by sound (MCC-262)."""

import json
import os
import random
import time
from difflib import SequenceMatcher
from pathlib import Path

import pytest

from verbal_code import sounds
from verbal_code.address_itn import AddressNormalizer
from verbal_code.dictionary import DictionaryEntry, DictionaryStore
from verbal_code.dictionary_corrector import DictionaryCorrector
from verbal_code.dictionary_editor import _sound_hint

COMMON = (Path(sounds.__file__).parent / "common_words.txt").read_text().split()
#: Must stay as they are, whatever is in the dictionary.
KEPT = ["cloud", "cold", "glad", "collide", "Clyde", "charm", "gap", "kitten",
        "Eden", "Aiden", "Jaden", "Hayden", "Karen", "laden", "keen"]


@pytest.fixture
def store(tmp_path):
    """Terms like those the issue was found with."""
    store = DictionaryStore(str(tmp_path / "dictionary.json"))
    store.add("Kaeden")
    for term in ("claude", "chrome", "GPU", "Kubernetes"):
        store.add(term)
    store.add("liatrio", address=True)
    return store


class TestCorrection:
    @pytest.mark.parametrize(
        "heard", ["Caden", "caden", "Cayden", "Caiden", "Kaden", "Kayden"])
    def test_the_name_however_it_is_spelled(self, store, heard):
        assert DictionaryCorrector(store).correct(heard) == "Kaeden"

    @pytest.mark.parametrize("said, typed", [
        ("Caden's", "Kaeden's"), ("Cadens", "Kaedens"), ("Kaden's", "Kaeden's"),
        ("the Cadens' car", "the Kaedens' car"), ("Caden\u2019s", "Kaeden\u2019s"),
        # Written right, the ending used to be lost.
        ("Kaeden's", "Kaeden's"), ("Kaedens", "Kaedens"), ("GPUs", "GPUs"),
        ("I told Caden to call me.", "I told Kaeden to call me."),
    ])
    def test_endings_and_sentences(self, store, said, typed):
        assert DictionaryCorrector(store).correct(said) == typed

    @pytest.mark.parametrize("word", KEPT)
    def test_other_words_stay(self, store, word):
        assert DictionaryCorrector(store).correct(word) == word

    def test_a_name_in_s_is_not_a_plural(self, tmp_path):
        store = DictionaryStore(str(tmp_path / "d.json"))
        store.add("Jaime")
        text = "James met Jamie"
        assert DictionaryCorrector(store).correct(text) == "James met Jaime"

    def test_a_common_plural_is_not_the_term(self, tmp_path):
        store = DictionaryStore(str(tmp_path / "d.json"))
        store.add("Swift")
        corrector = DictionaryCorrector(store)
        assert corrector.correct("swifts use swift's rules") == (
            "swifts use Swift's rules")

    def test_in_an_address(self, store):
        def typed(text):
            return AddressNormalizer().normalize(
                DictionaryCorrector(store).correct(text))

        assert typed("mail caden at example dot com").lower() == (
            "mail kaeden@example.com")
        store.update("Kaeden", address=True)
        assert typed("mail caden at example dot com") == "mail kaeden@example.com"

    def test_an_exact_variant_wins(self, store):
        store.add("Cade N", variants=["Caden"])
        assert DictionaryCorrector(store).correct("Caden") == "Cade N"

    def test_a_disabled_term_never_matches(self, store):
        store.update("Kaeden", enabled=False)
        assert DictionaryCorrector(store).correct("Caden's Caden") == "Caden's Caden"

    def test_the_closest_of_two_that_sound_alike(self, tmp_path):
        store = DictionaryStore(str(tmp_path / "d.json"))
        store.add("Kaeden")
        store.add("Caydenn")
        assert DictionaryCorrector(store).correct("Caiden Cayden") == "Caydenn Caydenn"

    def test_off_for_one_term_and_for_all(self, store):
        assert DictionaryCorrector(store, match_by_sound=False).correct(
            "Caden Kaden") == "Caden Kaeden"  # the fuzzy match still works
        corrector = DictionaryCorrector(store)
        assert corrector.correct("Caden") == "Kaeden"
        store.update("Kaeden", sound=False)  # counts at once
        assert corrector.correct("Caden") == "Caden"


class TestNoFalseCorrections:
    """No ordinary word may change, over the whole list."""

    def _changed(self, store, **kwargs):
        corrector = DictionaryCorrector(store, **kwargs)
        return [w for w in COMMON if store.lookup(w) is None
                and corrector.correct(w) != w]

    def test_common_words(self, store):
        assert len(COMMON) >= 20_000
        assert self._changed(store) == []

    def test_even_with_every_term_by_sound_and_a_loose_threshold(self, store):
        for entry in store.entries:
            store.update(entry.term, sound=True)
        assert self._changed(store, fuzzy_threshold=0.6) == []

    @pytest.mark.skipif("VERBAL_CODE_CHECK_DICTIONARY" not in os.environ,
                        reason="set it to a dictionary.json to check that one")
    def test_a_real_dictionary(self, tmp_path):
        copy = tmp_path / "dictionary.json"
        copy.write_text(Path(os.environ["VERBAL_CODE_CHECK_DICTIONARY"]).read_text())
        changed = self._changed(DictionaryStore(str(copy)))
        assert not changed, f"would change {changed}"


class TestIndex:
    """The shortcuts only skip work: same result as comparing everything."""

    def test_closest_equals_the_plain_loop(self, tmp_path):
        from verbal_code.dictionary_corrector import _Candidates

        rng = random.Random(262)
        words = rng.sample(COMMON, 160)
        candidates = _Candidates()
        entries = [DictionaryEntry(w) for w in words[:120]]
        for entry in entries:
            candidates.add(entry.term, entry)
        heard = words[100:] + [w[:-1] + rng.choice("aest") for w in words[:60]]
        for word in heard:
            for threshold in (0.4, 0.82):
                best, best_ratio = None, threshold
                for entry in entries:
                    ratio = SequenceMatcher(None, word, entry.term).ratio()
                    if ratio > best_ratio:
                        best, best_ratio = entry, ratio
                assert candidates.closest(word, threshold) is best

    def test_500_terms_are_fast(self, tmp_path):
        rng = random.Random(1)
        path = tmp_path / "dictionary.json"
        path.write_text(json.dumps({"entries": [
            {"term": w.capitalize() + "o"} for w in rng.sample(COMMON, 500)]}))
        corrector = DictionaryCorrector(DictionaryStore(str(path)))
        text = " ".join(rng.sample(COMMON, 190) + ["Caden", "zorblat"] * 5)
        times = []
        for _ in range(5):
            start = time.perf_counter()
            corrector.correct(text)
            times.append(time.perf_counter() - start)
        # About 3 ms on the reference machine, 530 ms before MCC-262. The
        # limit leaves room for a slow CI machine.
        assert min(times) < 0.03


class TestSoundKey:
    @pytest.mark.parametrize("words", [
        "Kaeden Caden Cayden Caiden Kaden Kayden", "Stephen Steven Stefan",
        "Philip Filip", "Geoffrey Jeffrey", "Kristian Christian",
        "Catherine Katherine Kathryn", "Leigh Lee", "Zoë Zoe", "Knox Nox",
    ])
    def test_alike(self, words):
        assert len({sounds.sound_key(w) for w in words.split()}) == 1

    def test_different(self):
        words = "Kaeden Aiden Jaden Hayden Eden Karen Chad"
        assert len({sounds.sound_key(w) for w in words.split()}) == 7

    @pytest.mark.parametrize("word", ["", "42", "a_b", "Анна", "@"])
    def test_nothing_to_go_by(self, word):
        assert sounds.sound_key(word) == ""

    @pytest.mark.parametrize("term, on", [
        ("Kaeden", True), ("EnGen", True), ("claude", False), ("GPU", False),
        ("RoadRunner Team", False), ("", False)])
    def test_default(self, term, on):
        assert sounds.by_default(term) is on


class TestSetting:
    def test_an_old_file_loads_and_a_choice_is_kept(self, tmp_path):
        path = tmp_path / "dictionary.json"
        path.write_text(json.dumps({"entries": [
            {"term": "Kaeden", "variants": []}, {"term": "claude"}]}))
        store = DictionaryStore(str(path))
        assert store.lookup("Kaeden").by_sound
        assert not store.lookup("claude").by_sound
        store.update("Kaeden", sound=False)
        store.update("claude", sound=False)
        again = DictionaryStore(str(path))
        assert again.lookup("Kaeden").sound is False
        assert again.lookup("claude").sound is None  # just the default
        again.update("Kaeden", sound=True)
        assert again.lookup("Kaeden").by_sound

    def test_the_window_shows_what_a_term_catches(self):
        hint = _sound_hint("Kaeden", True)
        assert "Caden" in hint and "Cayden" in hint
        assert _sound_hint("Kaeden", False) == ""
        assert "single word" in _sound_hint("Kai", True)

    def test_examples_are_true(self, tmp_path):
        for i, term in enumerate(("Kaeden", "Kaitlyn", "Philip", "Kubernetes")):
            store = DictionaryStore(str(tmp_path / f"{i}.json"))
            store.add(term)
            corrector = DictionaryCorrector(store)
            assert sounds.examples(term)
            for word in sounds.examples(term):
                assert corrector.correct(word) == term
