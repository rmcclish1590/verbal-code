import subprocess
from unittest.mock import patch

import pytest

from verbal_code.injector import (
    ClipboardInjector,
    HybridInjector,
    InjectionError,
    XdotoolInjector,
    YdotoolInjector,
    _build_candidate_list,
    create_injector,
    ydotool_socket,
)


class TestBuildCandidateList:
    def test_default_order_xdotool_first(self):
        candidates = _build_candidate_list("auto", 0)
        assert isinstance(candidates[0], XdotoolInjector)
        assert isinstance(candidates[1], ClipboardInjector)
        assert isinstance(candidates[2], YdotoolInjector)

    def test_clipboard_preferred(self):
        candidates = _build_candidate_list("clipboard", 0)
        assert isinstance(candidates[0], ClipboardInjector)

    def test_ydotool_preferred(self):
        candidates = _build_candidate_list("ydotool", 0)
        assert isinstance(candidates[0], YdotoolInjector)

    def test_xdotool_preferred(self):
        candidates = _build_candidate_list("xdotool", 50)
        assert isinstance(candidates[0], XdotoolInjector)
        assert candidates[0].typing_delay_ms == 50

    def test_unknown_method_falls_back_to_default(self):
        candidates = _build_candidate_list("unknown_tool", 0)
        assert isinstance(candidates[0], XdotoolInjector)


class TestCreateInjector:
    @patch("verbal_code.injector.shutil.which")
    def test_selects_xdotool_when_available(self, mock_which):
        mock_which.side_effect = (
            lambda cmd: "/usr/bin/xdotool" if cmd == "xdotool" else None
        )
        injector = create_injector({"injection": {"method": "auto"}})
        assert isinstance(injector, XdotoolInjector)

    @patch("verbal_code.injector.shutil.which")
    def test_falls_back_when_nothing_available(self, mock_which):
        mock_which.return_value = None
        injector = create_injector({})
        assert isinstance(injector, XdotoolInjector)

    @patch("verbal_code.injector.shutil.which")
    def test_respects_delay_ms(self, mock_which):
        mock_which.return_value = "/usr/bin/xdotool"
        injector = create_injector(
            {"injection": {"method": "xdotool", "delay_ms": 100}}
        )
        assert isinstance(injector, XdotoolInjector)
        assert injector.typing_delay_ms == 100


class TestWaylandAutoOrder:
    @patch("verbal_code.injector.shutil.which")
    def test_auto_prefers_ydotool_on_wayland(self, mock_which, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        socket = tmp_path / "ydotool.sock"
        socket.touch()
        monkeypatch.setenv("YDOTOOL_SOCKET", str(socket))
        mock_which.return_value = "/usr/bin/anything"  # everything available
        injector = create_injector({"injection": {"method": "auto"}})
        assert isinstance(injector, YdotoolInjector)

    @patch("verbal_code.injector.shutil.which")
    def test_ydotool_is_chosen_before_its_daemon_runs(
        self, mock_which, monkeypatch, tmp_path
    ):
        """The daemon is often started after the app; xdotool would type
        nothing into native Wayland windows for the whole session."""
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        monkeypatch.setenv("YDOTOOL_SOCKET", str(tmp_path / "missing.sock"))
        mock_which.return_value = "/usr/bin/anything"
        injector = create_injector({"injection": {"method": "auto"}})
        assert isinstance(injector, YdotoolInjector)

    @patch("verbal_code.injector.shutil.which")
    def test_auto_prefers_xdotool_on_x11(self, mock_which, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        mock_which.return_value = "/usr/bin/anything"
        injector = create_injector({"injection": {"method": "auto"}})
        # auto on X11 wraps xdotool typing with clipboard paste for long text
        assert isinstance(injector, HybridInjector)
        assert isinstance(injector._typing, XdotoolInjector)

    @patch("verbal_code.injector.shutil.which")
    def test_explicit_method_overrides_session(self, mock_which, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        mock_which.return_value = "/usr/bin/anything"
        injector = create_injector({"injection": {"method": "xdotool"}})
        assert isinstance(injector, XdotoolInjector)


class _SpyInjector:
    def __init__(self, available=True, fail=False):
        self.available = available
        self.fail = fail
        self.injected: list[str] = []
        self.returned: list[str] = []

    def type_then_return(self, text):
        self.returned.append(text)

    def inject(self, text):
        if self.fail:
            raise InjectionError("spy failure")
        self.injected.append(text)

    def is_available(self):
        return self.available


def _completed(returncode=0, stderr="", stdout=""):
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=stderr
    )


class TestInjectionFailuresRaise:
    """MCC-39: a failed injection must raise, never silently succeed."""

    @patch("verbal_code.injector.subprocess.run")
    def test_xdotool_nonzero_exit_raises(self, mock_run):
        mock_run.return_value = _completed(returncode=1, stderr="no display")
        with pytest.raises(InjectionError, match="no display"):
            XdotoolInjector().inject("hello")

    @patch("verbal_code.injector.subprocess.run")
    def test_xdotool_timeout_raises(self, mock_run):
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="xdotool", timeout=10)
        with pytest.raises(InjectionError, match="timed out"):
            XdotoolInjector().inject("hello")

    @patch("verbal_code.injector.subprocess.run")
    def test_ydotool_nonzero_exit_raises(self, mock_run, ydotoold):
        mock_run.return_value = _completed(returncode=1, stderr="no uinput")
        with pytest.raises(InjectionError, match="no uinput"):
            YdotoolInjector().inject("hello")

    @patch("verbal_code.injector.subprocess.run")
    def test_ydotool_missing_binary_raises(self, mock_run, ydotoold):
        mock_run.side_effect = FileNotFoundError("ydotool")
        with pytest.raises(InjectionError, match="not installed"):
            YdotoolInjector().inject("hello")

    @patch("verbal_code.injector.subprocess.run")
    def test_clipboard_write_failure_raises(self, mock_run):
        mock_run.side_effect = [
            _completed(stdout="UTF8_STRING"),  # TARGETS query
            _completed(stdout="previous"),  # read of existing clipboard
            _completed(returncode=1),  # xclip write fails
        ]
        with pytest.raises(InjectionError, match="xclip write failed"):
            ClipboardInjector().inject("hello")

    @patch("verbal_code.injector.time.sleep")
    @patch("verbal_code.injector.subprocess.run")
    def test_clipboard_paste_failure_skips_restore_and_raises(
        self, mock_run, _sleep
    ):
        mock_run.side_effect = [
            _completed(stdout="UTF8_STRING"),  # TARGETS query
            _completed(stdout="previous"),  # read of existing clipboard
            _completed(),  # xclip write succeeds
            _completed(returncode=1, stderr="keystroke lost"),  # paste fails
        ]
        with pytest.raises(InjectionError, match="paste keystroke failed"):
            ClipboardInjector().inject("hello")
        # No further call: the clipboard is NOT restored, so the dictated
        # text stays recoverable via manual paste.
        assert mock_run.call_count == 4

    @patch("verbal_code.injector.time.sleep")
    @patch("verbal_code.injector.subprocess.run")
    def test_clipboard_success_restores_clipboard(self, mock_run, _sleep):
        mock_run.side_effect = [
            _completed(stdout="UTF8_STRING"),  # TARGETS query
            _completed(stdout="previous"),  # read of existing clipboard
            _completed(),  # xclip write
            _completed(),  # paste keystroke
            _completed(stdout="hello"),  # race check: still our text
            _completed(),  # restore write
        ]
        ClipboardInjector().inject("hello")
        assert mock_run.call_count == 6

    def test_hybrid_falls_back_to_typing_when_paste_raises(self):
        typing = _SpyInjector()
        clipboard = _SpyInjector(fail=True)
        long_text = "x" * 500
        HybridInjector(typing, clipboard, threshold=100).inject(long_text)
        assert typing.injected == [long_text]


class TestClipboardSafety:
    """MCC-43: never clobber the clipboard with an empty or stale restore."""

    @patch("verbal_code.injector.time.sleep")
    @patch("verbal_code.injector.subprocess.run")
    def test_nontext_clipboard_is_not_restored(self, mock_run, _sleep):
        mock_run.side_effect = [
            _completed(stdout="image/png\nTARGETS"),  # non-text content
            _completed(),  # xclip write
            _completed(),  # paste keystroke
        ]
        ClipboardInjector().inject("hello")
        # No read, no restore: an image cannot be round-tripped, so the
        # dictated text stays on the clipboard instead of an empty string.
        assert mock_run.call_count == 3

    @patch("verbal_code.injector.time.sleep")
    @patch("verbal_code.injector.subprocess.run")
    def test_unreadable_clipboard_skips_restore(self, mock_run, _sleep):
        mock_run.side_effect = [
            subprocess.TimeoutExpired(cmd="xclip", timeout=10),  # TARGETS
            _completed(),  # xclip write
            _completed(),  # paste keystroke
        ]
        ClipboardInjector().inject("hello")
        assert mock_run.call_count == 3

    @patch("verbal_code.injector.time.sleep")
    @patch("verbal_code.injector.subprocess.run")
    def test_empty_clipboard_skips_restore(self, mock_run, _sleep):
        mock_run.side_effect = [
            _completed(returncode=1),  # TARGETS: no clipboard owner
            _completed(),  # xclip write
            _completed(),  # paste keystroke
        ]
        ClipboardInjector().inject("hello")
        assert mock_run.call_count == 3

    @patch("verbal_code.injector.time.sleep")
    @patch("verbal_code.injector.subprocess.run")
    def test_user_copy_during_settle_window_wins(self, mock_run, _sleep):
        mock_run.side_effect = [
            _completed(stdout="UTF8_STRING"),  # TARGETS query
            _completed(stdout="previous"),  # read of existing clipboard
            _completed(),  # xclip write
            _completed(),  # paste keystroke
            _completed(stdout="user copied this"),  # race check: changed
        ]
        ClipboardInjector().inject("hello")
        # The user's copy wins: no restore write happens.
        assert mock_run.call_count == 5


class TestHybridInjector:
    def test_short_text_is_typed(self):
        typing, clipboard = _SpyInjector(), _SpyInjector()
        HybridInjector(typing, clipboard, threshold=100).inject("short")
        assert typing.injected == ["short"]
        assert clipboard.injected == []

    def test_long_text_is_pasted(self):
        typing, clipboard = _SpyInjector(), _SpyInjector()
        long_text = "x" * 100
        HybridInjector(typing, clipboard, threshold=100).inject(long_text)
        assert clipboard.injected == [long_text]
        assert typing.injected == []

    def test_falls_back_to_typing_when_clipboard_unavailable(self):
        typing, clipboard = _SpyInjector(), _SpyInjector(available=False)
        long_text = "x" * 500
        HybridInjector(typing, clipboard, threshold=100).inject(long_text)
        assert typing.injected == [long_text]

    @patch("verbal_code.injector.shutil.which")
    def test_auto_on_x11_returns_hybrid(self, mock_which, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        mock_which.return_value = "/usr/bin/anything"
        injector = create_injector({"injection": {"method": "auto"}})
        assert isinstance(injector, HybridInjector)
        assert injector.threshold == 100

    @patch("verbal_code.injector.shutil.which")
    def test_zero_threshold_disables_hybrid(self, mock_which, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        mock_which.return_value = "/usr/bin/anything"
        injector = create_injector(
            {"injection": {"method": "auto", "clipboard_threshold": 0}}
        )
        assert isinstance(injector, XdotoolInjector)

    @patch("verbal_code.injector.shutil.which")
    def test_explicit_method_never_wrapped(self, mock_which, monkeypatch):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        mock_which.return_value = "/usr/bin/anything"
        injector = create_injector({"injection": {"method": "xdotool"}})
        assert isinstance(injector, XdotoolInjector)


class TestMultiline:
    """A typed line break is the Enter key: it sends chat messages and
    doubles bullets, so text with one inside is pasted (MCC-251)."""

    BULLETS = "- Buy milk\n- Call Sam\n- Water plants "

    @staticmethod
    def _inject(text, multiline="paste", clipboard=None):
        typing = _SpyInjector()
        clipboard = clipboard or _SpyInjector()
        HybridInjector(typing, clipboard, 100, multiline).inject(text)
        return typing, clipboard

    @pytest.mark.parametrize("text", [
        BULLETS, "First\nSecond ", "One\n\nTwo ",
        "\n- Buy milk ",  # a bullet that opens a streamed segment
        "First\nSecond\n",
    ])
    def test_a_break_inside_is_pasted_whatever_the_length(self, text):
        typing, clipboard = self._inject(text)
        assert clipboard.injected == [text]
        assert typing.injected == typing.returned == []

    @pytest.mark.parametrize("text", ["Hello\n", "Hello\n\n", "\n"])
    def test_a_break_only_at_the_end_is_the_return_key(self, text):
        typing, clipboard = self._inject(text)
        assert typing.returned == [text]
        assert typing.injected == clipboard.injected == []

    def test_long_text_ending_in_a_break_is_pasted_as_before(self):
        text = "x" * 100 + "\n"
        typing, clipboard = self._inject(text)
        assert clipboard.injected == [text]

    @pytest.mark.parametrize("text", [BULLETS, "Hello\n", "Hello "])
    def test_type_mode_types_everything(self, text):
        typing, clipboard = self._inject(text, multiline="type")
        assert typing.injected == [text]
        assert typing.returned == clipboard.injected == []

    def test_single_line_is_typed(self):
        typing, clipboard = self._inject("Hello ")
        assert typing.injected == ["Hello "]
        assert clipboard.injected == []

    def test_failed_paste_falls_back_to_typing_with_a_warning(self, caplog):
        with caplog.at_level("WARNING"):
            typing, _ = self._inject(
                self.BULLETS, clipboard=_SpyInjector(fail=True))
        assert typing.injected == [self.BULLETS]
        assert "falling back to typing" in caplog.text
        assert "milk" not in caplog.text

    def test_no_clipboard_tool_types(self):
        typing, _ = self._inject(
            self.BULLETS, clipboard=_SpyInjector(available=False))
        assert typing.injected == [self.BULLETS]

    @patch("verbal_code.injector.time.sleep")
    @patch("verbal_code.injector.subprocess.run")
    def test_the_clipboard_is_saved_and_restored(self, mock_run, _sleep):
        mock_run.side_effect = [
            _completed(stdout="UTF8_STRING"),  # TARGETS query
            _completed(stdout="previous"),  # read of existing clipboard
            _completed(),  # xclip write
            _completed(),  # paste keystroke
            _completed(stdout=self.BULLETS),  # race check: still our text
            _completed(),  # restore write
        ]
        with patch("verbal_code.injector.shutil.which", return_value="/x"):
            HybridInjector(
                XdotoolInjector(), ClipboardInjector(), 100
            ).inject(self.BULLETS)
        calls = mock_run.call_args_list
        assert calls[2].kwargs["input"] == self.BULLETS
        assert calls[3].args[0][-1] == "ctrl+v"
        assert calls[5].kwargs["input"] == "previous"

    @patch("verbal_code.injector.subprocess.run")
    def test_return_key_after_the_text(self, mock_run):
        mock_run.return_value = _completed()
        XdotoolInjector(typing_delay_ms=5).type_then_return("Hello\n\n")
        assert [c.args[0] for c in mock_run.call_args_list] == [
            ["xdotool", "type", "--clearmodifiers", "--delay", "5", "--", "Hello"],
            ["xdotool", "key", "--clearmodifiers", "Return", "Return"],
        ]

    @patch("verbal_code.injector.subprocess.run")
    def test_only_a_break_types_no_text(self, mock_run):
        mock_run.return_value = _completed()
        XdotoolInjector().type_then_return("\n")
        mock_run.assert_called_once()
        assert mock_run.call_args.args[0][-1] == "Return"

    @pytest.mark.parametrize("failure, message", [
        (_completed(returncode=1, stderr="no display"), "no display"),
        (subprocess.TimeoutExpired(cmd="xdotool", timeout=10), "timed out"),
        (FileNotFoundError("xdotool"), "not installed"),
    ])
    @patch("verbal_code.injector.subprocess.run")
    def test_a_failed_return_key_raises(self, mock_run, failure, message):
        mock_run.side_effect = [_completed(), failure]
        with pytest.raises(InjectionError, match=message):
            XdotoolInjector().type_then_return("Hello\n")

    @pytest.mark.parametrize("options, expected", [
        ({}, "paste"), ({"multiline": "paste"}, "paste"),
        ({"multiline": "type"}, "type"),
    ])
    @patch("verbal_code.injector.shutil.which", return_value="/usr/bin/x")
    def test_create_injector_reads_the_setting(
        self, _which, options, expected, monkeypatch
    ):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        injector = create_injector({"injection": {"method": "auto", **options}})
        assert isinstance(injector, HybridInjector)
        assert injector.multiline == expected

    @pytest.mark.parametrize("method, cls", [
        ("xdotool", XdotoolInjector), ("ydotool", YdotoolInjector),
        ("clipboard", ClipboardInjector),
    ])
    @patch("verbal_code.injector.shutil.which", return_value="/usr/bin/x")
    def test_explicit_methods_are_never_wrapped(
        self, _which, method, cls, monkeypatch
    ):
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        injector = create_injector(
            {"injection": {"method": method, "multiline": "paste"}})
        assert type(injector) is cls


class TestYdotoolSocket:
    def test_explicit_socket_wins(self):
        assert ydotool_socket({"YDOTOOL_SOCKET": "/x/s",
                               "XDG_RUNTIME_DIR": "/run/user/1"}) == "/x/s"

    def test_runtime_dir(self):
        assert ydotool_socket({"XDG_RUNTIME_DIR": "/run/user/1"}) == \
            "/run/user/1/.ydotool_socket"

    def test_tmp_fallback(self):
        assert ydotool_socket({}) == "/tmp/.ydotool_socket"


@pytest.fixture
def ydotoold(monkeypatch, tmp_path):
    """A listening ydotool daemon, as far as the injector can tell."""
    socket = tmp_path / "ydotool.sock"
    socket.touch()
    monkeypatch.setenv("YDOTOOL_SOCKET", str(socket))
    return socket


class TestYdotoolDaemon:
    """ydotool's daemon is checked on every dictation (MCC-219)."""

    @patch("verbal_code.injector.subprocess.run")
    def test_no_daemon_raises_with_the_fix(self, mock_run, monkeypatch, tmp_path):
        monkeypatch.setenv("YDOTOOL_SOCKET", str(tmp_path / "missing.sock"))
        fix = "systemctl --user enable --now ydotool"
        with pytest.raises(InjectionError, match=fix):
            YdotoolInjector().inject("hello")
        mock_run.assert_not_called()

    @patch("verbal_code.injector.subprocess.run")
    def test_types_once_the_daemon_starts(self, mock_run, monkeypatch, tmp_path):
        socket = tmp_path / "ydotool.sock"
        monkeypatch.setenv("YDOTOOL_SOCKET", str(socket))
        injector = YdotoolInjector()
        with pytest.raises(InjectionError):
            injector.inject("hello")
        socket.touch()  # systemctl --user enable --now ydotool
        mock_run.return_value = _completed()
        injector.inject("hello")
        assert mock_run.call_args.args[0] == ["ydotool", "type", "--", "hello"]
