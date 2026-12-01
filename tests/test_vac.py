from contextlib import nullcontext
from hashlib import sha256
import io
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import os

import pytest

from voxdesk import vac


def device(name, ins, outs, api="Windows WASAPI"):
    return SimpleNamespace(name=name, inputs=ins, outputs=outs, api=api)


def test_vac_device_pair_excludes_other_cables_and_uses_direction():
    rows = {
        "out": device("Line 1 (2- Virtual Audio Cable)", 0, 2),
        "in": device("Line 1(Virtual Audio Cable)", 2, 0),
        "line2": device("Line 2 (Virtual Audio Cable)", 2, 0),
        "vb": device("CABLE Output (VB-Audio Virtual Cable)", 2, 0),
        "mme": device("Line 1 (Virtual Audio Cable)", 2, 0, "MME"),
    }
    render, capture = vac.endpoints(rows)
    assert (render, capture) == (["out"], ["in"])
    assert vac.endpoint_state(render, capture) == "ready"
    assert vac.endpoint_state(render, []) == "registered"
    assert vac.endpoint_state([], [], registered=True) == "registered"
    assert vac.endpoint_state([], []) == "missing"
    assert vac.is_ks_render(device("Line Out (Virtual Cable 1)", 0, 2, "Windows WDM-KS"))
    assert not vac.is_ks_render(device("Output (VB-Audio Point)", 0, 16, "Windows WDM-KS"))


def archive(*names):
    data = io.BytesIO()
    with ZipFile(data, "w") as z:
        for name in names:
            z.writestr(name, "test")
    return data.getvalue()


@pytest.fixture
def pinned(monkeypatch):
    from voxdesk import audio_defaults
    monkeypatch.setattr(audio_defaults, 'preserve_defaults', lambda: nullcontext(lambda: None))
    data = archive(vac.INSTALLER, "driver.inf")
    monkeypatch.setattr(vac, "supported", lambda: True)
    monkeypatch.setattr(vac, "PACK_BYTES", len(data))
    monkeypatch.setattr(vac, "PACK_SHA256", sha256(data).hexdigest())
    return data


@pytest.mark.parametrize("bad", ["../x.dll", "C:/driver.exe", "SETUP64.EXE", "x64/../setup64.exe", "tools/CON.txt", "x64/shared.dll:evil", "nul.exe", "driver.inf."])
def test_extract_rejects_unsafe_names_and_duplicates(tmp_path, bad):
    with pytest.raises(ValueError):
        vac.extract(archive(vac.INSTALLER, bad), tmp_path)
    assert not list(tmp_path.iterdir())


def test_install_order_keep_files_until_exit(pinned):
    trace = []
    def verify(path):
        trace.append("verify")
        assert path.is_file()
    def run(path, hwnd):
        trace.append("run")
        assert hwnd == 14
        assert path.is_absolute() and path.name == vac.INSTALLER
        assert (path.parent / "driver.inf").is_file()
        trace.append(path)
        return 3010
    def probe():
        trace.append("probe")
        return False
    assert vac.install(14, registered=probe, fetch=lambda **k: pinned, verify=verify, launch=run, settle=lambda _: None) == "reboot"
    assert trace[:4] == ["probe", "verify", "probe", "run"]
    assert not trace[4].parent.exists()


def test_existing_installation_performs_no_download(pinned):
    assert vac.install(0, registered=lambda: True,
                      fetch=lambda **k: pytest.fail("installed; would download")) == "present"


def test_detect_concurrent_install_before_elevation(pinned):
    seen = iter([False, True])
    assert vac.install(0, registered=lambda: next(seen), fetch=lambda **k: pinned,
                      verify=lambda _: None, launch=lambda *a: pytest.fail("would elevate")) == "present"


def test_corrupt_zip_signature_failure_and_cancel_never_elevate(pinned):
    def forbidden(*args, **kwargs):
        pytest.fail("must not elevate")
    with pytest.raises(RuntimeError, match="검증본"):
        vac.install(0, registered=lambda: False, fetch=lambda **k: b"other", verify=forbidden, launch=forbidden)
    def invalid(_):
        raise RuntimeError("untrusted signature")
    with pytest.raises(RuntimeError, match="untrusted"):
        vac.install(0, registered=lambda: False, fetch=lambda **k: pinned, verify=invalid, launch=forbidden)
    with pytest.raises(vac.Cancelled):
        vac.install(0, registered=lambda: False, fetch=forbidden, verify=forbidden, launch=forbidden,
                   cancel=lambda: True)


def test_cancelled_elevation_and_nonzero_result(pinned):
    kwargs = dict(registered=lambda: False, fetch=lambda **k: pinned, verify=lambda _: None)
    with pytest.raises(vac.Cancelled):
        vac.install(0, **kwargs, launch=lambda *a: 1223)
    with pytest.raises(RuntimeError, match="5"):
        vac.install(0, **kwargs, launch=lambda *a: 5)


def test_official_package_can_be_staged(tmp_path):
    path = os.environ.get("VOXDESK_TEST_VAC_ZIP")
    if not path:
        pytest.skip("set VOXDESK_TEST_VAC_ZIP to the downloaded official ZIP")
    payload = Path(path).read_bytes()
    assert len(payload) == vac.PACK_BYTES and sha256(payload).hexdigest() == vac.PACK_SHA256
    exe = vac.extract(payload, tmp_path)
    assert exe.read_bytes()[:2] == b"MZ"
    with ZipFile(io.BytesIO(payload)) as z:
        for name in z.namelist():
            if not name.endswith("/"):
                assert (tmp_path / name).read_bytes() == z.read(name)
    assert (tmp_path / "x64/vrtaucbl.sys").is_file()


def test_setup_only_calls_bundled_driver_helper_through_normal_elevation(monkeypatch, tmp_path):
    calls = []
    exe = tmp_path / vac.INSTALLER
    helper = tmp_path / 'VoxDesk-VAC-Setup.exe'
    helper.touch()
    monkeypatch.setattr(vac, '_driver_helper', lambda: helper)
    hwnd = 11
    def execute(ptr):
        entry = ptr._obj
        assert entry.lpVerb == "runas"
        assert entry.lpFile == str(helper)
        assert entry.hwnd == hwnd
        assert entry.lpParameters == vac.subprocess.list2cmdline([str(tmp_path)]) and entry.nShow == 0
        assert entry.lpDirectory == str(tmp_path)
        entry.hProcess = 42
        calls.append("execute")
        return 1
    def status(handle, ptr):
        assert handle == 42
        ptr._obj.value = 3010
        return 1
    callbacks = {
        "CoInitializeEx": lambda *a: 0,
        "CoUninitialize": lambda: calls.append("uninit"),
        "ShellExecuteExW": execute,
        "WaitForSingleObject": lambda handle, ms: 0,
        "GetExitCodeProcess": status,
        "CloseHandle": lambda handle: calls.append("close"),
    }
    monkeypatch.setattr(vac.c, "WinDLL", lambda *args, **kw: object(), raising=False)
    monkeypatch.setattr(vac, "_fn", lambda dll, name, *args: callbacks[name])
    assert vac._elevated_setup(exe, hwnd) == 3010
    assert calls == ["execute", "close", "uninit"]


def test_zero_exit_is_not_success_without_endpoints_or_pnp(pinned):
    base = dict(fetch=lambda **kw: pinned, verify=lambda _: None, launch=lambda *a: 0,
                settle=lambda _: None)
    assert vac.install(0, registered=lambda: False, **base) == "not_detected"
    pnp = iter((False, False, True))
    assert vac.install(0, registered=lambda: next(pnp), **base) == "registered"
    audio = iter((False, False, False, True))
    assert vac.install(0, registered=lambda: False, endpoint_ready=lambda: next(audio), **base) == "ready"


def test_existing_active_pair_short_circuits_before_download(pinned):
    assert vac.install(0, endpoint_ready=lambda: True, registered=lambda: pytest.fail("not needed"),
                      fetch=lambda **kw: pytest.fail("not needed")) == "present"

def test_audio_roles_restore_only_defaults_taken_by_vac():
    from voxdesk.audio_defaults import displaced

    before = {(0, 0): ("speakers", False), (0, 1): ("headphones", False),
              (0, 2): ("calls", False), (1, 0): None, (1, 1): ("mic", False)}
    current = {(0, 0): ("vac-out", True), (0, 1): ("headphones", False),
               (0, 2): ("new-headset", False), (1, 0): ("vac-in", True), (1, 1): ("vac-in", True)}
    assert displaced(before, current) == {(0, 0): "speakers", (1, 1): "mic"}


def test_defaults_restored_when_driver_setup_fails(monkeypatch):
    from voxdesk import audio_defaults

    roles = {(0, 0): ("speakers", False), (1, 2): ("headset", False)}

    def set_role(key, identifier):
        roles[key] = identifier, False

    monkeypatch.setattr(audio_defaults, "audio_roles", lambda: nullcontext((roles.copy, set_role)))
    monkeypatch.setattr(audio_defaults.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="driver failed"):
        with audio_defaults.preserve_defaults():
            roles[(0, 0)] = ("vac-out", True)
            roles[(1, 2)] = ("user-selected mic", False)
            raise RuntimeError("driver failed")
    assert roles == {(0, 0): ("speakers", False), (1, 2): ("user-selected mic", False)}
