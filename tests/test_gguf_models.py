"""Allow-listed, verified GGUF downloads (MCC-230). Every download is fake:
an opener that serves bytes from memory."""

from __future__ import annotations

import hashlib
import io
import os
import re

import pytest

from verbal_code import doctor, gguf_models
from verbal_code.gguf_models import GgufModel, GgufVerificationError

PAYLOAD = b"GGUF" + bytes(range(256)) * 64
NAME = "tiny-test-model"


def _entry(payload: bytes = PAYLOAD, **overrides) -> GgufModel:
    fields = {"repo": "example/tiny-gguf", "revision": "a" * 40,
              "filename": "tiny-Q8_0.gguf", "size": len(payload),
              "sha256": hashlib.sha256(payload).hexdigest()}
    fields.update(overrides)
    return GgufModel(**fields)


@pytest.fixture
def tiny(monkeypatch):
    """A one-model allow-list with a 16 KB payload."""
    monkeypatch.setattr(gguf_models, "GGUF_MODELS", {NAME: _entry()})
    return gguf_models.GGUF_MODELS[NAME]


class FakeOpener:
    """Serves ``payload`` for any URL and records the URLs asked for."""

    def __init__(self, payload: bytes = PAYLOAD, fail_after: int | None = None):
        self.payload = payload
        self.fail_after = fail_after
        self.urls: list[str] = []

    def __call__(self, url: str):
        self.urls.append(url)
        opener = self

        class Response(io.BytesIO):
            def read(self, n=-1):
                if opener.fail_after is not None and self.tell() >= opener.fail_after:
                    raise ConnectionResetError("connection dropped")
                return super().read(n)

        return Response(self.payload)


def _files(directory) -> list[str]:
    return sorted(os.listdir(directory)) if os.path.isdir(directory) else []


class TestAllowList:
    def test_first_entry_is_the_gate_0_parakeet_file(self):
        name, entry = next(iter(gguf_models.GGUF_MODELS.items()))
        assert name == "parakeet-tdt-0.6b-v2"
        assert entry.filename == "parakeet-tdt-0.6b-v2-Q8_0.gguf"
        assert entry.repo == "handy-computer/parakeet-tdt-0.6b-v2-gguf"
        assert entry.size == 729_574_912
        assert entry.sha256 == ("f0d0e99cebb6d3b83f1f7069b82b5d3c2e39a54545b0"
                                "da039cb4bafd9c4e5caa")

    def test_every_entry_is_fully_pinned(self):
        for entry in gguf_models.GGUF_MODELS.values():
            assert re.fullmatch(r"[0-9a-f]{40}", entry.revision)
            assert re.fullmatch(r"[0-9a-f]{64}", entry.sha256)
            assert entry.size > 0 and entry.filename.endswith(".gguf")
            assert entry.url == (f"https://huggingface.co/{entry.repo}/resolve/"
                                 f"{entry.revision}/{entry.filename}")

    def test_cache_is_under_the_apps_cache_dir(self):
        default = os.path.expanduser("~/.cache/verbal-code/gguf")
        with open(gguf_models.__file__) as f:
            source = f.read()
        assert 'os.path.expanduser("~/.cache/verbal-code/gguf")' in source
        assert default.startswith(os.path.expanduser("~/.cache/verbal-code/"))


class TestDownload:
    def test_good_download_is_saved_and_verified(self, tiny, tmp_path):
        opener = FakeOpener()
        path = gguf_models.ensure_downloaded(NAME, str(tmp_path), opener=opener)
        assert path == str(tmp_path / tiny.filename)
        with open(path, "rb") as f:
            assert f.read() == PAYLOAD
        assert opener.urls == [tiny.url]
        # Only the file and its verification record: no .part left behind.
        assert _files(tmp_path) == [tiny.filename, tiny.filename + ".verified"]
        assert gguf_models.is_downloaded(NAME, str(tmp_path))

    def test_wrong_size_is_refused_and_nothing_is_kept(self, tiny, tmp_path):
        with pytest.raises(GgufVerificationError, match="failed its check"):
            gguf_models.ensure_downloaded(NAME, str(tmp_path),
                                          opener=FakeOpener(PAYLOAD[:-1]))
        assert _files(tmp_path) == []

    def test_wrong_hash_is_refused_and_nothing_is_kept(self, tiny, tmp_path):
        tampered = PAYLOAD[:-1] + b"\x00"
        assert len(tampered) == tiny.size
        with pytest.raises(GgufVerificationError, match="SHA-256"):
            gguf_models.ensure_downloaded(NAME, str(tmp_path),
                                          opener=FakeOpener(tampered))
        assert _files(tmp_path) == []

    def test_interrupted_download_leaves_nothing_that_looks_cached(
            self, tiny, tmp_path):
        with pytest.raises(ConnectionResetError):
            gguf_models.ensure_downloaded(NAME, str(tmp_path),
                                          opener=FakeOpener(fail_after=4096))
        assert _files(tmp_path) == []
        assert not gguf_models.is_downloaded(NAME, str(tmp_path))

    def test_nothing_outside_the_allow_list_is_fetched(self, tiny, tmp_path):
        opener = FakeOpener()
        with pytest.raises(ValueError, match="Unknown transcribe.cpp model"):
            gguf_models.ensure_downloaded("not-allowed", str(tmp_path),
                                          opener=opener)
        assert opener.urls == []
        assert _files(tmp_path) == []

    def test_a_cached_good_file_is_not_downloaded_again(self, tiny, tmp_path):
        gguf_models.ensure_downloaded(NAME, str(tmp_path), opener=FakeOpener())
        opener = FakeOpener()
        gguf_models.ensure_downloaded(NAME, str(tmp_path), opener=opener)
        assert opener.urls == []

    def test_stale_part_files_are_cleaned_before_a_download(self, tiny, tmp_path):
        (tmp_path / f".{tiny.filename}.x1.part").write_bytes(b"half")
        gguf_models.ensure_downloaded(NAME, str(tmp_path), opener=FakeOpener())
        assert not [f for f in _files(tmp_path) if f.endswith(".part")]

    def test_default_cache_dir_is_read_at_call_time(self, tiny, tmp_path,
                                                    monkeypatch):
        monkeypatch.setattr(gguf_models, "DEFAULT_GGUF_CACHE_DIR", str(tmp_path))
        gguf_models.ensure_downloaded(NAME, opener=FakeOpener())
        assert (tmp_path / tiny.filename).exists()


class TestVerifyBeforeLoad:
    def _cache(self, tmp_path, payload=PAYLOAD) -> str:
        path = tmp_path / gguf_models.GGUF_MODELS[NAME].filename
        path.write_bytes(payload)
        return str(path)

    def test_good_file_passes_and_is_recorded(self, tiny, tmp_path):
        path = self._cache(tmp_path)
        assert gguf_models.verified_path(NAME, str(tmp_path)) == path
        assert os.path.exists(path + ".verified")

    def test_later_loads_skip_the_hash(self, tiny, tmp_path, monkeypatch):
        self._cache(tmp_path)
        gguf_models.verified_path(NAME, str(tmp_path))

        def no_hashing(path):
            raise AssertionError("hashed a file already verified")

        monkeypatch.setattr(gguf_models, "_sha256_file", no_hashing)
        gguf_models.verified_path(NAME, str(tmp_path))

    def test_a_changed_file_is_hashed_again_and_refused(self, tiny, tmp_path):
        path = self._cache(tmp_path)
        gguf_models.verified_path(NAME, str(tmp_path))
        with open(path, "r+b") as f:  # same size, new content and mtime
            f.write(b"XXXX")
        os.utime(path, ns=(1, 1))
        with pytest.raises(GgufVerificationError, match="was removed"):
            gguf_models.verified_path(NAME, str(tmp_path))
        assert _files(tmp_path) == []

    def test_truncated_file_is_removed_and_downloaded_again(self, tiny, tmp_path):
        self._cache(tmp_path, PAYLOAD[:100])
        assert not gguf_models.is_downloaded(NAME, str(tmp_path))
        with pytest.raises(GgufVerificationError, match="size is 100 bytes"):
            gguf_models.verified_path(NAME, str(tmp_path))
        assert _files(tmp_path) == []
        opener = FakeOpener()
        gguf_models.ensure_downloaded(NAME, str(tmp_path), opener=opener)
        assert opener.urls == [gguf_models.GGUF_MODELS[NAME].url]

    def test_ensure_downloaded_refuses_a_bad_cached_file(self, tiny, tmp_path):
        self._cache(tmp_path, b"Z" * len(PAYLOAD))
        opener = FakeOpener()
        with pytest.raises(GgufVerificationError):
            gguf_models.ensure_downloaded(NAME, str(tmp_path), opener=opener)
        assert opener.urls == []  # reported first; the next call downloads

    def test_missing_file_is_not_found(self, tiny, tmp_path):
        with pytest.raises(FileNotFoundError):
            gguf_models.verified_path(NAME, str(tmp_path))

    def test_check_file_reports_without_removing(self, tiny, tmp_path):
        path = self._cache(tmp_path, b"Z" * len(PAYLOAD))
        assert "SHA-256" in gguf_models.check_file(NAME, str(tmp_path))
        assert os.path.exists(path)


class TestDoctor:
    def _report(self, monkeypatch, tmp_path) -> str:
        out = io.StringIO()
        monkeypatch.setattr(gguf_models, "DEFAULT_GGUF_CACHE_DIR", str(tmp_path))
        doctor._print_gguf_models(
            lambda label, value: print(f"  {label:<26}{value}", file=out), out)
        return out.getvalue()

    def test_not_downloaded(self, tiny, monkeypatch, tmp_path):
        assert "tiny-test-model" in self._report(monkeypatch, tmp_path)
        assert "not downloaded" in self._report(monkeypatch, tmp_path)

    def test_verified(self, tiny, monkeypatch, tmp_path):
        (tmp_path / tiny.filename).write_bytes(PAYLOAD)
        assert "verified (size and SHA-256)" in self._report(monkeypatch, tmp_path)

    def test_failed_check_is_reported(self, tiny, monkeypatch, tmp_path):
        (tmp_path / tiny.filename).write_bytes(PAYLOAD[:10])
        report = self._report(monkeypatch, tmp_path)
        assert "FAILED its check: size is 10 bytes" in report
        assert (tmp_path / tiny.filename).exists()  # the doctor only reports
