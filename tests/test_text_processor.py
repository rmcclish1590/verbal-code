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


class TestBulletPoints:
    """"bullet point" starts a new bulleted line (MCC-250)."""

    @staticmethod
    def _typed(text: str, **options) -> str:
        return TextProcessor(**options).process(text).rstrip(" ")

    def test_the_issues_example(self):
        assert self._typed(
            "here is the plan bullet point buy milk bullet point call Sam"
        ) == "Here is the plan\n- Buy milk\n- Call Sam"

    def test_engine_punctuation_around_the_command(self):
        assert self._typed(
            "Bullet point, buy milk. Bullet point, call Sam."
        ) == "- Buy milk\n- Call Sam"

    @pytest.mark.parametrize("command", [
        "bullet point", "Bullet Point", "BULLET POINT", "bullet-point",
        "Bullet-point", "bulletpoint", "Bulletpoint",
    ])
    def test_spellings(self, command):
        assert self._typed(f"plan {command} milk") == "Plan\n- Milk"

    @pytest.mark.parametrize("text", [
        "Two bullet points here", "Two bullet-points here",
        "Dodge the bullet", "The point is a bullet",
    ])
    def test_not_commands(self, text):
        assert self._typed(text) == text

    @pytest.mark.parametrize("raw, typed", [
        ("bullet point milk new line thanks.", "- Milk\nThanks."),
        ("bullet point milk. New paragraph. Thanks.", "- Milk\n\nThanks."),
        ("bullet point is it done? New line, thanks", "- Is it done?\nThanks"),
    ])
    def test_a_break_ends_the_list(self, raw, typed):
        assert self._typed(raw) == typed

    def test_a_bullet_after_a_break_adds_no_second_break(self):
        assert self._typed("plan colon new line bullet point milk") == (
            "Plan:\n- Milk")
        assert self._typed("plan. New paragraph. Bullet point, milk") == (
            "Plan\n\n- Milk")

    @pytest.mark.parametrize("raw, typed", [
        ("Bullet point, is it done? Bullet point, wow!", "- Is it done?\n- Wow!"),
        ("What do we need? Bullet point, milk.", "What do we need?\n- Milk"),
        # Only the period that ends the item goes.
        ("Bullet point, buy milk. It's cheap. Bullet point, go.",
         "- Buy milk. It's cheap\n- Go"),
        # Not part of a run or an abbreviation.
        ("bullet point and so on...", "- And so on..."),
        ("bullet point in the U.S. bullet point 9 a.m.",
         "- In the U.S.\n- 9 a.m."),
    ])
    def test_marks_at_the_end_of_an_item(self, raw, typed):
        assert self._typed(raw) == typed

    def test_a_spoken_period_is_kept(self):
        assert self._typed(
            "bullet point buy milk, period. Bullet point call Sam period"
        ) == "- Buy milk.\n- Call Sam."

    def test_other_commands_inside_an_item(self):
        assert self._typed(
            "list colon bullet point milk comma eggs question mark bullet point tea"
        ) == "List:\n- Milk, eggs?\n- Tea"

    def test_a_period_outside_a_list_is_kept(self):
        assert self._typed("Buy milk.") == "Buy milk."

    def test_an_address_item_keeps_its_case(self):
        assert self._typed("bullet point ryan@example.com. Bullet point, x") == (
            "- ryan@example.com\n- X")

    def test_spoken_addresses_in_items(self):
        from verbal_code.address_itn import AddressNormalizer

        text = AddressNormalizer().normalize(
            "bullet point jane at example dot com bullet point call Sam")
        assert self._typed(text) == "- jane@example.com\n- Call Sam"

    @pytest.mark.parametrize("marker", ["-", "\u2022", "*"])
    def test_marker(self, marker):
        assert self._typed("a bullet point b", bullet_marker=marker) == (
            f"A\n{marker} B")

    def test_disabled_with_the_other_commands(self):
        assert self._typed("plan bullet point milk.", punctuation_commands=False) \
            == "Plan bullet point milk."

    def test_a_dictation_that_is_only_the_command(self):
        assert TextProcessor().process("Bullet point.") == "- "

    def test_streamed_segments(self):
        tp = TextProcessor()
        assert tp.process("here is the plan") == "Here is the plan "
        assert tp.process("bullet point buy milk.") == "\n- Buy milk "
        assert tp.process("and eggs.") == "and eggs "
        assert tp.process("Bullet point, call Sam") == "\n- Call Sam "
        assert tp.process("new line") == "\n"
        assert tp.process("bullet point tea") == "- Tea "
        assert tp.process("new paragraph all done.") == "\n\nAll done. "

    def test_command_alone_in_a_streamed_segment(self):
        tp = TextProcessor()
        tp.process("plan")
        assert tp.process("bullet point") == "\n- "
        assert tp.process(", buy milk") == "Buy milk "

    def test_reset_starts_a_new_dictation(self):
        tp = TextProcessor()
        tp.process("bullet point buy milk")
        tp.reset()
        assert tp.process("bullet point call Sam") == "- Call Sam "
        tp.reset()
        assert tp.process("All done.") == "All done. "
