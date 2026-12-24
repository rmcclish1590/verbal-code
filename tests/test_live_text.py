"""Live typing's text (MCC-256): whatever way the engine cuts the committed
text into pieces, what gets typed must equal the batch text, and typed text
is only ever added to."""

import json
import os
import random

import pytest

from tests.test_address_detection import FALSE_POSITIVE_PROSE
from verbal_code.address_itn import AddressNormalizer
from verbal_code.dictionary import DictionaryStore
from verbal_code.dictionary_corrector import DictionaryCorrector
from verbal_code.injector import TextProcessor
from verbal_code.live_text import LiveText, text_after

PROMPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "scripts", "dictation_prompts.json")
with open(PROMPTS, encoding="utf-8") as f:
    SAID = [p["say"] for p in json.load(f)["prompts"]]

#: As an engine writes them, with marks of its own around the commands.
WRITTEN = [
    "The code base. Comma. Run a test. New line. Then stop.",
    "Hello, comma, world period new paragraph next one",
    "We need milk. Bullet point eggs. Bullet point, bread. New paragraph done.",
    "mail me at ryan dot smith at example dot com slash docs please",
    "email alex underscore smith at example dot net comma then copy me period",
    "visit https colon slash slash example dot com slash foo dot html now",
    "begin address r y a n at foo dash bar dot io finish address thanks",
    "version 3.5 is out. Is it good question mark yes exclamation point",
    "the new thing and a full day, mark my words",
    "ask lee at treo dot com about the verbal code release",
    "we met the road runner team and road runners new line",
    "I told Caden to call. Caden's phone, not the Cadens. Cade and cadence stay",
]


@pytest.fixture
def store(tmp_path):
    store = DictionaryStore(str(tmp_path / "dictionary.json"))
    store.add("Liatrio", variants=["lee at treo"], address=True)
    store.add("Verbal-Code", variants=["verbal code"])
    store.add("RoadRunner Team", variants=["road runner team"])
    store.add("Kaeden")
    return store


def _live(store):
    corrector = DictionaryCorrector(store).for_one_dictation()
    address = AddressNormalizer().without_suggestions()

    def correct(text):
        return address.normalize(corrector.correct(text))

    phrases = [p for e in store.entries for p in (e.term, *e.variants)]
    return LiveText(correct, TextProcessor(), phrases, address.trigger_phrases)


def _batch(store, text):
    return TextProcessor().process(
        AddressNormalizer().normalize(DictionaryCorrector(store).correct(text)))


def _type(live, text, cuts):
    out, last = "", 0
    for cut in [*cuts, len(text)]:
        new = live.add(text[last:cut])
        live.typed(new)
        out, last = out + new, cut
    return out + live.finish()


@pytest.mark.parametrize("seed", range(2))
def test_any_split_types_the_batch_text(store, seed):
    rng = random.Random(seed)
    for text in [*SAID, *WRITTEN, *FALSE_POSITIVE_PROSE[:10]]:
        cuts, at = [], 0
        while (at := at + rng.randint(1, 40)) < len(text):
            cuts.append(at)
        assert _type(_live(store), text, cuts) == _batch(store, text), (text, cuts)


def test_every_single_split_of_a_command(store):
    text = "First item. Comma. Then more new line and done."
    for cut in range(1, len(text)):
        assert _type(_live(store), text, [cut]) == _batch(store, text)


def test_a_long_dictation_is_settled_and_still_the_same(store):
    text = " ".join([*WRITTEN, *SAID[:15]])
    live = _live(store)
    assert _type(live, text, range(20, len(text), 20)) == _batch(store, text)
    assert live._window > len(text) / 2  # old text isn't processed again


def test_plain_words_come_with_the_next_word(store):
    live = _live(store)
    assert live.add("please") == ""  # may still grow: "pleased"
    # A sentence's first word waits for one more: "please@..." would be
    # written without the capital.
    assert live.add(" send") == ""
    assert live.add(" the") == "Please send"
    live.typed("Please send")
    assert live.add(" report") == " the"


@pytest.mark.parametrize("said, held", [
    ("write this new thing", "Write this"),  # "new line"?
    ("stop here. comma now", "Stop here"),  # the mark is the command's
    ("mail alex dot smith", "Mail alex"),
    ("please run verbal co", "Please run"),  # a dictionary term
])
def test_what_may_change_is_held_back(store, said, held):
    # The last word may still grow, so it is never typed yet.
    assert _live(store).add(said) == held


def test_untyped_text_comes_again(store):
    """A failed injection isn't marked as typed."""
    live = _live(store)
    assert live.add("Please send the") == "Please send"
    assert live.add(" report") == "Please send the"
    assert live.finish() == "Please send the report "


def test_digits_wait_for_what_they_belong_to(store):
    """They could be the start of an address ("12@example.com")."""
    live = _live(store)
    assert live.add("call one two three") == "Call"
    assert live.add(" times today") == "Call one two three times"


def test_a_surprise_repeats_rather_than_loses(store):
    live = _live(store)
    live.raw = "we met"
    live.typed("We saw")
    assert live.finish(" them").split() == ["met", "them"]


def test_nothing_said(store):
    assert _live(store).finish() == ""


class TestTextAfter:
    @pytest.mark.parametrize("done, full, rest", [
        ("", "all of it", "all of it"),
        ("one two", "One, two, three four.", "three four."),
        ("one too", "one two three", "three"),  # the last word differs
        ("one two three", "one two three", ""),
        ("the cat and the", "The cat and the dog and the bird", "dog and the bird"),
        ("uh one two", "one two three", "three"),
    ])
    def test_cases(self, done, full, rest):
        assert text_after(done, full) == rest

    def test_replace_rest_keeps_what_was_committed(self, store):
        live = _live(store)
        live.typed(live.add("send the report to the te"))
        live.replace_rest("Send the report to the team today.")
        assert live.raw == "send the report to the team today."
