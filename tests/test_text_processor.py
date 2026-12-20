import pytest

from verbal_code.injector import TextProcessor


class TestTextProcessor:
    def test_capitalizes_first_word(self):
        tp = TextProcessor()
        assert tp.process("hello") == "Hello "

    def test_adds_trailing_space(self):
        tp = TextProcessor()
        assert tp.process("Hello").endswith(" ")

    def test_does_not_double_space(self):
        tp = TextProcessor()
        assert tp.process("hello ") == "Hello "

    def test_second_call_no_capitalize(self):
        tp = TextProcessor()
        tp.process("hello")
        assert tp.process("world") == "world "

    def test_reset_re_enables_capitalize(self):
        tp = TextProcessor()
        tp.process("hello")
        tp.reset()
        assert tp.process("world") == "World "

    def test_empty_string_returns_empty(self):
        tp = TextProcessor()
        assert tp.process("") == ""

    def test_single_char(self):
        tp = TextProcessor()
        assert tp.process("a") == "A "

    def test_already_capitalized(self):
        tp = TextProcessor()
        assert tp.process("Hello") == "Hello "


class TestPunctuationCommands:
    def test_period_attaches_and_capitalizes_next(self):
        tp = TextProcessor()
        assert tp.process("hello period how are you") == "Hello. How are you "

    def test_full_stop_alias(self):
        tp = TextProcessor()
        assert tp.process("hello full stop") == "Hello. "

    def test_comma(self):
        tp = TextProcessor()
        assert tp.process("first comma second") == "First, second "

    def test_question_mark(self):
        tp = TextProcessor()
        assert tp.process("ready question mark") == "Ready? "

    def test_exclamation_variants(self):
        tp = TextProcessor()
        assert tp.process("wow exclamation mark") == "Wow! "
        tp.reset()
        assert tp.process("wow exclamation point") == "Wow! "

    def test_colon_semicolon_ellipsis(self):
        tp = TextProcessor()
        assert tp.process("note colon items semicolon more ellipsis") == (
            "Note: items; more... "
        )

    def test_new_line(self):
        tp = TextProcessor()
        assert tp.process("first line new line second line") == (
            "First line\nSecond line "
        )

    def test_newline_single_word_alias(self):
        tp = TextProcessor()
        assert tp.process("alpha newline beta") == "Alpha\nBeta "

    def test_new_paragraph(self):
        tp = TextProcessor()
        assert tp.process("one new paragraph two") == "One\n\nTwo "

    def test_segment_ending_in_newline_gets_no_trailing_space(self):
        tp = TextProcessor()
        assert tp.process("hello new line") == "Hello\n"

    def test_capitalizes_across_segments_after_sentence_end(self):
        tp = TextProcessor()
        assert tp.process("first sentence period") == "First sentence. "
        assert tp.process("second sentence") == "Second sentence "

    def test_no_cross_segment_capitalize_mid_sentence(self):
        tp = TextProcessor()
        tp.process("hello")
        assert tp.process("world") == "world "

    def test_stt_punctuation_on_command_word_not_doubled(self):
        tp = TextProcessor()
        # Whisper often emits "period." with its own punctuation attached.
        assert tp.process("hello period.") == "Hello. "

    def test_commands_case_insensitive(self):
        tp = TextProcessor()
        assert tp.process("hello Period next") == "Hello. Next "

    def test_disabled_commands_type_literally(self):
        tp = TextProcessor(punctuation_commands=False)
        assert tp.process("hello period how") == "Hello period how "

    def test_command_only_segment(self):
        tp = TextProcessor()
        tp.process("hello")
        assert tp.process("period") == ". "


class TestMarksAroundCommands:
    """Engines that punctuate write their own marks around a spoken command
    ("base, comma, run"); the command types exactly one mark (MCC-245)."""

    @staticmethod
    def _typed(text: str) -> str:
        return TextProcessor().process(text).rstrip(" ")

    @pytest.mark.parametrize("raw, typed", [
        ("code base, comma, run a test", "Code base, run a test"),
        ("code base, comma run a test", "Code base, run a test"),
        ("code base comma, run a test", "Code base, run a test"),
        ("check in, period.", "Check in."),
        ("is that right, question mark?", "Is that right?"),
        ("wait, exclamation point.", "Wait!"),
        ("note, colon. Items, semicolon, more", "Note: items; more"),
    ])
    def test_one_mark_per_command(self, raw, typed):
        assert self._typed(raw) == typed

    def test_the_commands_mark_wins(self):
        # The engine's comma before "period" and its period after it are
        # both replaced by the command's single period.
        assert self._typed("done, period, next") == "Done. Next"
        assert self._typed("really. Question mark.") == "Really?"

    @pytest.mark.parametrize("raw, typed", [
        ("first, new line, second", "First\nSecond"),
        ("first. New line. Second", "First\nSecond"),
        ("one, new paragraph, two", "One\n\nTwo"),
        ("one. New paragraph two", "One\n\nTwo"),
    ])
    def test_no_stray_marks_around_a_break(self, raw, typed):
        assert self._typed(raw) == typed

    def test_ellipsis_command_and_the_engines_own_ellipsis(self):
        assert self._typed("wait, ellipsis") == "Wait..."
        assert self._typed("wait ellipsis.") == "Wait..."
        assert self._typed("well... then comma ok") == "Well... Then, ok"
        assert self._typed("so... comma ok") == "So..., ok"

    @pytest.mark.parametrize("text", [
        "pi is 3.5 at 10:30",
        "bring snacks, e.g. chips",
        "write to ryan@example.com today",
        "see example.com/path for details",
        "yes, no, maybe. Okay? Fine! Done; next: end",
    ])
    def test_text_without_commands_is_unchanged(self, text):
        # The command pass leaves it exactly as it was. (Capitalising after
        # "e.g." is the separate sentence-start rule, older than MCC-245.)
        from verbal_code.injector import _apply_punctuation_commands

        assert _apply_punctuation_commands(text) == text

    def test_report_regressions(self):
        # The two dictations from the MCC-245 report, as transcribe_cpp
        # wrote them.
        assert self._typed(
            "Okay, I want you to first check the code base, comma, run a test, "
            "comma, if everything is validated, comma, check in, period."
        ) == ("Okay, I want you to first check the code base, run a test, "
              "if everything is validated, check in.")
        assert self._typed(
            "First check the code base, comma, run tests, comma, validate "
            "acceptance criteria, comma, check-in, period."
        ) == ("First check the code base, run tests, validate acceptance "
              "criteria, check-in.")

    @pytest.mark.parametrize("raw, typed", [
        # The engine's period after the command capitalised the next word.
        ("New line, first, comma. Finish the notes", "\nFirst, finish the notes"),
        ("works for you, comma. Otherwise, Friday", "Works for you, otherwise, Friday"),
        ("plan, colon. Book a room", "Plan: book a room"),
        # Kept: "I", acronyms and names, days and months, addresses.
        ("wait, comma. I think so", "Wait, I think so"),
        ("list, colon. NASA and McClish", "List: NASA and McClish"),
        ("today, comma. Thursday works", "Today, Thursday works"),
        ("send, comma. Info@example.com now", "Send, Info@example.com now"),
        # No engine period after the command: the capital is the speaker's.
        ("hello comma World", "Hello, World"),
    ])
    def test_the_engines_capital_after_a_dropped_period(self, raw, typed):
        assert self._typed(raw) == typed

    def test_a_dotted_abbreviation_keeps_its_dot(self):
        assert self._typed("snacks e.g. comma chips") == "Snacks e.g., chips"
        assert self._typed("in the U.S. period") == "In the U.S."

    def test_address_words_are_not_commands(self):
        # Address rules run before the text processor (MCC-188): "period"
        # inside a spoken address is already gone.
        from verbal_code.address_itn import AddressNormalizer

        spoken = "send it to begin address jane period doe at example period com " \
                 "finish address period"
        text = AddressNormalizer().normalize(spoken)
        assert self._typed(text) == "Send it to jane.doe@example.com."

    def test_disabled_commands_keep_the_engines_marks(self):
        tp = TextProcessor(punctuation_commands=False)
        assert tp.process("base, comma, run") == "Base, comma, run "


class TestLiveChunks:
    """A command split across two streamed segments (MCC-245)."""

    def test_mark_then_leading_mark_is_not_doubled(self):
        tp = TextProcessor()
        assert tp.process("code base, comma") == "Code base, "
        assert tp.process(", run a test") == "run a test "

    def test_command_word_opening_the_next_segment(self):
        tp = TextProcessor()
        assert tp.process("code base,") == "Code base, "
        assert tp.process("comma, run a test") == "run a test "

    def test_period_after_a_period(self):
        tp = TextProcessor()
        assert tp.process("check in, period") == "Check in. "
        assert tp.process(". Next step") == "Next step "

    def test_a_segment_after_plain_text_keeps_its_mark(self):
        tp = TextProcessor()
        tp.process("hello")
        assert tp.process("period") == ". "

    def test_reset_forgets_the_mark(self):
        tp = TextProcessor()
        tp.process("hello comma")
        tp.reset()
        assert tp.process("period") == ". "
