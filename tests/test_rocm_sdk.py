"""AMD's own ROCm libraries for RDNA4 on Ubuntu's ROCm (MCC-223)."""

from __future__ import annotations

import ctypes
import hashlib
import io
import os
import re
import sys
import zipfile
from dataclasses import replace

import pytest

from verbal_code import ct2_backend, gpu, rocm_sdk

FAMILY = rocm_sdk.FAMILIES[0]


def _report(target="gfx1200", backend="rocm", hipblaslt=False) -> gpu.GpuReport:
    device = gpu.GpuDevice(vendor="amd", name="AMD Radeon RX 9060 XT",
                           pci_id="1002:7590", target=target, index=0,
                           supported=True)
    return gpu.GpuReport(vendor="amd", devices=[device], runtime_ok=True,
                         recommended_backend=backend, chosen=device,
                         rocblas_hipblaslt=hipblaslt)


def _wheel_bytes(libs: dict[str, list[str]], extra: dict[str, bytes] | None = None
                 ) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for lib_dir, names in libs.items():
            for name in names:
                archive.writestr(f"{lib_dir}/{name}", b"\x7fELF fake")
        archive.writestr("rocm_sdk_core/__init__.py", "")
        for name, data in (extra or {}).items():
            archive.writestr(name, data)
    return buf.getvalue()


@pytest.fixture
def fake_family():
    """FAMILY with two small wheels whose real bytes and hashes are known."""
    core = _wheel_bytes({"_rocm_sdk_core/lib": ["libamdhip64.so.7"]})
    libs = _wheel_bytes({"_rocm_sdk_libraries_gfx120X_all/lib": [
        "libhipblaslt.so.1", "librocblas.so.5", "libhipblas.so.3",
        "libhiprand.so.1"]})
    blobs = {}
    wheels = []
    for wheel, data in zip(FAMILY.wheels, (core, libs), strict=True):
        blobs[wheel.filename] = data
        wheels.append(rocm_sdk.SdkWheel(wheel.filename, len(data),
                                        hashlib.sha256(data).hexdigest()))
    family = replace(FAMILY, wheels=tuple(wheels))

    def fetch(fam, wheel, dest_dir):
        path = os.path.join(dest_dir, wheel.filename)
        with open(path, "wb") as f:
            f.write(blobs[wheel.filename])
        return path

    return family, fetch, blobs


def _install(family, fetch, root, check=lambda path: (True, "")):
    return rocm_sdk.install(family, root=str(root), fetch=fetch, check=check,
                            disk_free=lambda p: 10**12)


class TestPins:
    def test_wheels_are_pinned_by_size_and_sha256(self):
        for family in rocm_sdk.FAMILIES:
            assert len(family.wheels) == 2
            for wheel in family.wheels:
                assert re.fullmatch(r"[0-9a-f]{64}", wheel.sha256)
                assert wheel.size > 100_000_000
                assert f"-{rocm_sdk.VERSION}-" in wheel.filename
                assert wheel.filename.endswith("linux_x86_64.whl")

    def test_preloads_everything_the_ctranslate2_wheel_links(self):
        assert set(ct2_backend.ROCM_WHEEL_NEEDS) <= set(rocm_sdk.PRELOAD)
        # The HIP runtime first: every other library links it.
        assert rocm_sdk.PRELOAD[0] == "libamdhip64.so.7"

    def test_families_only_cover_targets_the_ctranslate2_wheel_runs(self):
        for family in rocm_sdk.FAMILIES:
            assert family.targets <= set(gpu.ROCM_BUILT_TARGETS)

    def test_rdna4_family(self):
        assert rocm_sdk.family_for("gfx1200") is FAMILY
        assert rocm_sdk.family_for("gfx1201") is FAMILY
        assert rocm_sdk.family_for("gfx1100") is None


class TestWanted:
    def test_rdna4_on_rocblas_without_hipblaslt(self):
        assert rocm_sdk.wanted(_report()) is FAMILY

    @pytest.mark.parametrize("kwargs", [
        {"hipblaslt": True},  # AMD's ROCm 7.2 (Mint 22)
        {"hipblaslt": None},  # no rocBLAS checked
        {"backend": "cpu"},
        {"target": "gfx1100"},  # Ubuntu's rocBLAS has tuned kernels for it
    ])
    def test_not_wanted(self, kwargs):
        assert rocm_sdk.wanted(_report(**kwargs)) is None

    def test_not_for_nvidia(self):
        report = _report()
        report.chosen = replace(report.chosen, vendor="nvidia")
        assert rocm_sdk.wanted(report) is None


class TestInstall:
    def test_installs_complete_and_findable(self, fake_family, tmp_path):
        family, fetch, _ = fake_family
        sdk = _install(family, fetch, tmp_path)
        assert sdk.path == rocm_sdk.install_dir(family, str(tmp_path))
        assert rocm_sdk.installed(str(tmp_path)) is None  # FAMILY's real pins
        for lib_dir in sdk.lib_dirs():
            assert os.listdir(lib_dir)
        # Only the library directories, not the wheels' Python packages.
        assert sorted(os.listdir(sdk.path)) == [
            ".verbal-code-complete", "_rocm_sdk_core",
            "_rocm_sdk_libraries_gfx120X_all"]
        # No wheels or partial directories left behind.
        assert os.listdir(tmp_path) == [os.path.basename(sdk.path)]

    def test_found_by_installed_with_the_real_pins(self, fake_family, tmp_path,
                                                   monkeypatch):
        family, fetch, _ = fake_family
        monkeypatch.setattr(rocm_sdk, "FAMILIES", (family,))
        sdk = _install(family, fetch, tmp_path)
        assert rocm_sdk.installed(str(tmp_path)) == sdk

    def test_failed_check_leaves_nothing(self, fake_family, tmp_path):
        family, fetch, _ = fake_family
        with pytest.raises(rocm_sdk.SdkError, match="sees no GPU"):
            _install(family, fetch, tmp_path,
                     check=lambda path: (False, "ctranslate2 sees no GPU"))
        assert os.listdir(tmp_path) == []

    def test_replaces_an_older_pin_only_once_the_new_one_works(
            self, fake_family, tmp_path, monkeypatch):
        family, fetch, _ = fake_family
        old = tmp_path / "7.12.0-gfx120X-all"
        old.mkdir()
        (old / "marker").write_text("old")
        with pytest.raises(rocm_sdk.SdkError):
            _install(family, fetch, tmp_path, check=lambda p: (False, "no"))
        assert old.exists()
        _install(family, fetch, tmp_path)
        assert not old.exists()

    def test_needs_free_space(self, fake_family, tmp_path):
        family, fetch, _ = fake_family
        with pytest.raises(rocm_sdk.SdkError, match="GB free"):
            rocm_sdk.install(family, root=str(tmp_path), fetch=fetch,
                             check=lambda p: (True, ""), disk_free=lambda p: 10**9)
        assert os.listdir(tmp_path) == []

    def test_unpack_refuses_paths_outside_the_target(self, tmp_path):
        wheel = tmp_path / "evil.whl"
        wheel.write_bytes(_wheel_bytes({}, {"_rocm_sdk_core/../../escape": b"x"}))
        dest = tmp_path / "dest"
        dest.mkdir()
        with pytest.raises(rocm_sdk.SdkError, match="unsafe path"):
            rocm_sdk.unpack_wheel(str(wheel), str(dest))
        assert not (tmp_path / "escape").exists()


class TestFetch:
    def _opener(self, data: bytes):
        def opener(url, timeout):
            opener.url = url
            return io.BytesIO(data)
        return opener

    def test_verified_download(self, tmp_path):
        data = b"wheel bytes"
        wheel = rocm_sdk.SdkWheel("w.whl", len(data), hashlib.sha256(data).hexdigest())
        opener = self._opener(data)
        path = rocm_sdk.fetch_wheel(FAMILY, wheel, str(tmp_path), opener)
        with open(path, "rb") as f:
            assert f.read() == data
        assert opener.url == "https://repo.amd.com/rocm/whl/gfx120X-all/w.whl"

    def test_wrong_bytes_are_deleted(self, tmp_path):
        wheel = rocm_sdk.SdkWheel("w.whl", 3, "0" * 64)
        with pytest.raises(rocm_sdk.SdkError, match="SHA-256 mismatch"):
            rocm_sdk.fetch_wheel(FAMILY, wheel, str(tmp_path), self._opener(b"abc"))
        assert os.listdir(tmp_path) == []

    def test_network_error(self, tmp_path):
        def opener(url, timeout):
            raise OSError("no route to host")
        with pytest.raises(rocm_sdk.SdkError, match="download failed"):
            rocm_sdk.fetch_wheel(FAMILY, FAMILY.wheels[0], str(tmp_path), opener)
        assert os.listdir(tmp_path) == []


class TestPreload:
    @pytest.fixture
    def sdk(self, fake_family, tmp_path, monkeypatch):
        family, fetch, _ = fake_family
        monkeypatch.setattr(rocm_sdk, "FAMILIES", (family,))
        monkeypatch.setattr(rocm_sdk, "SDK_ROOT", str(tmp_path))
        monkeypatch.delitem(sys.modules, "ctranslate2", raising=False)
        return _install(family, fetch, tmp_path)

    def test_loads_every_library_globally_in_order(self, sdk):
        loaded = []
        result = rocm_sdk.preload(env={}, loader=lambda p, mode: loaded.append(
            (os.path.basename(p), mode)))
        assert result == sdk
        assert loaded == [(name, ctypes.RTLD_GLOBAL) for name in rocm_sdk.PRELOAD]

    def test_once_per_process(self, sdk):
        loaded = []
        rocm_sdk.preload(env={}, loader=lambda p, mode: loaded.append(p))
        assert rocm_sdk.preload(env={}, loader=lambda p, mode: loaded.append(p)) == sdk
        assert len(loaded) == len(rocm_sdk.PRELOAD)

    def test_disabled_by_environment(self, sdk):
        assert rocm_sdk.preload(env={"VERBAL_CODE_ROCM_SDK": "0"},
                                loader=pytest.fail) is None

    def test_nothing_installed(self, monkeypatch, tmp_path):
        monkeypatch.setattr(rocm_sdk, "SDK_ROOT", str(tmp_path))
        assert rocm_sdk.preload(env={}, loader=pytest.fail) is None

    def test_a_library_that_fails_to_load_falls_back(self, sdk, caplog):
        def loader(path, mode):
            raise OSError(f"{os.path.basename(path)}: invalid ELF header")
        assert rocm_sdk.preload(env={}, loader=loader) is None
        assert "falling back to the system's ROCm" in caplog.text

    def test_too_late_once_ctranslate2_is_imported(self, sdk, monkeypatch, caplog):
        monkeypatch.setitem(sys.modules, "ctranslate2", object())
        assert rocm_sdk.preload(env={}, loader=pytest.fail) is None
        assert "imported first" in caplog.text


class TestEnsure:
    def test_installs_when_wanted(self, tmp_path):
        calls = []

        def do_install(family, root):
            calls.append(family)
            return rocm_sdk.Installed(family, root)
        code, message = rocm_sdk.ensure(_report(), root=str(tmp_path), env={},
                                        do_install=do_install)
        assert (code, calls) == (rocm_sdk.EXIT_OK, [FAMILY])
        assert "installed AMD ROCm" in message

    def test_failure_keeps_the_system_rocm(self, tmp_path):
        def do_install(family, root):
            raise rocm_sdk.SdkError("download failed (timed out)")
        code, message = rocm_sdk.ensure(_report(), root=str(tmp_path), env={},
                                        do_install=do_install)
        assert code == rocm_sdk.EXIT_SKIPPED
        assert "download failed" in message and "system's slower ROCm" in message

    def test_keeps_a_current_install(self, fake_family, tmp_path, monkeypatch):
        family, fetch, _ = fake_family
        monkeypatch.setattr(rocm_sdk, "FAMILIES", (family,))
        _install(family, fetch, tmp_path)
        code, message = rocm_sdk.ensure(_report(), root=str(tmp_path), env={},
                                        do_install=pytest.fail)
        assert code == rocm_sdk.EXIT_OK and "already installed" in message
        assert rocm_sdk.plan(_report(), root=str(tmp_path), env={}) == "keep"

    def test_removes_an_install_nobody_needs(self, fake_family, tmp_path, monkeypatch):
        family, fetch, _ = fake_family
        monkeypatch.setattr(rocm_sdk, "FAMILIES", (family,))
        _install(family, fetch, tmp_path / "sdk")
        report = _report(hipblaslt=True)
        assert rocm_sdk.plan(report, root=str(tmp_path / "sdk"), env={}) == "remove"
        code, message = rocm_sdk.ensure(report, root=str(tmp_path / "sdk"), env={},
                                        do_install=pytest.fail)
        assert code == rocm_sdk.EXIT_OK and "removed" in message
        assert not (tmp_path / "sdk").exists()

    def test_disabled(self, tmp_path):
        env = {"VERBAL_CODE_ROCM_SDK": "0"}
        code, _ = rocm_sdk.ensure(_report(), root=str(tmp_path), env=env,
                                  do_install=pytest.fail)
        assert code == rocm_sdk.EXIT_SKIPPED
        assert rocm_sdk.plan(_report(), root=str(tmp_path), env=env) == \
            "none (disabled)"

    def test_plan_names_the_download(self, tmp_path):
        assert rocm_sdk.plan(_report(), root=str(tmp_path), env={}) == \
            f"download {FAMILY.download_size // 1_000_000} MB"
        assert rocm_sdk.plan(_report(hipblaslt=True), root=str(tmp_path),
                             env={}) == "none"


class TestVerify:
    def _run(self, stdout, returncode=0, stderr=""):
        def run(cmd, **kwargs):
            run.kwargs = kwargs
            return type("R", (), {"stdout": stdout, "stderr": stderr,
                                  "returncode": returncode})()
        return run

    def test_loaded_and_sees_a_gpu(self):
        run = self._run("/sdk/7.13.0-gfx120X-all\n1\n")
        assert rocm_sdk.verify("/sdk/7.13.0-gfx120X-all", run=run) == (True, "")
        assert run.kwargs["cwd"] == "/"
        assert "VERBAL_CODE_ROCM_SDK" not in run.kwargs["env"]

    def test_not_loaded(self):
        ok, why = rocm_sdk.verify("/sdk/x", run=self._run("\n1\n"))
        assert not ok and "did not load" in why

    def test_no_gpu(self):
        ok, why = rocm_sdk.verify("/sdk/x", run=self._run("/sdk/x\n0\n"))
        assert not ok and "no GPU" in why

    def test_import_error(self):
        ok, why = rocm_sdk.verify("/sdk/x", run=self._run(
            "", 1, "Traceback\nImportError: libfoo.so: cannot open"))
        assert not ok and why == "ImportError: libfoo.so: cannot open"


class TestDetectionNote:
    def test_offers_the_libraries_for_rdna4(self):
        note = gpu._hipblaslt_note(_report().chosen)
        assert "only generic kernels for gfx1200" in note
        assert "about 2x slower" in note and "--doctor --fix" in note

    def test_says_they_are_in_use(self, fake_family, tmp_path, monkeypatch):
        family, fetch, _ = fake_family
        monkeypatch.setattr(rocm_sdk, "FAMILIES", (family,))
        monkeypatch.setattr(rocm_sdk, "SDK_ROOT", str(tmp_path))
        sdk = _install(family, fetch, tmp_path)
        note = gpu._hipblaslt_note(_report().chosen)
        assert f"uses AMD's ROCm {rocm_sdk.VERSION} libraries" in note
        assert sdk.path in note

    def test_other_gpus_get_no_offer(self):
        note = gpu._hipblaslt_note(_report(target="gfx1100").chosen)
        assert "may be slower" in note and "--doctor --fix" not in note
