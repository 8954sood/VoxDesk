from hashlib import sha256
import io
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import os

import pytest

from voxdesk import vbcable as vb


def device(name, ins, outs, api="Windows WASAPI"):
    return SimpleNamespace(name=name, inputs=ins, outputs=outs, api=api)


def test_ks_render_pin_requires_the_base_cable_recording_endpoint():
    assert vb.is_ks_render(device("Output (VB-Audio Point)", 0, 16, "Windows WDM-KS"))
    assert not vb.is_ks_render(device("Input (VB-Audio Point)", 16, 0, "Windows WDM-KS"))
    assert not vb.is_ks_render(device("Line Out (Virtual Cable 1)", 0, 2, "Windows WDM-KS"))


def test_detect_only_base_wasapi_pair():
    rows = {
        "target": device("CABLE Input (2- VB-Audio Virtual Cable)", 0, 2),
        "recording": device("CABLE Output (VB-Audio Virtual Cable)", 2, 0),
        "a": device("CABLE-A Input (VB-Audio Cable A)", 0, 2),
        "bad": device("CABLE Input (Lookalike)", 0, 2),
        "16ch": device("CABLE In 16 Ch (VB-Audio Virtual Cable)", 0, 16),
        "otherhost": device("CABLE Input (VB-Audio Virtual Cable)", 0, 2, "MME"),
        "dir": device("CABLE Input (VB-Audio Virtual Cable)", 2, 0),
    }
    r, c = vb.endpoints(rows)
    assert r == ["target"] and c == ["recording"]
    assert vb.endpoint_state(r, c) == "ready"
    assert vb.endpoint_state(r, []) == "registered"
    assert vb.endpoint_state(r * 2, c) == "registered"
    assert vb.endpoint_state([], [], registered=True) == "registered"
    assert vb.endpoint_state([], []) == "missing"


def archive(*names):
    data = io.BytesIO()
    with ZipFile(data, "w") as z:
        for name in names:
            z.writestr(name, "test")
    return data.getvalue()


@pytest.fixture
def pinned(monkeypatch):
    data = archive(vb.INSTALLER, "driver.inf")
    monkeypatch.setattr(vb, "supported", lambda: True)
    monkeypatch.setattr(vb, "PACK_BYTES", len(data))
    monkeypatch.setattr(vb, "PACK_SHA256", sha256(data).hexdigest())
    return data


@pytest.mark.parametrize("bad", ["../x.dll", "C:/driver.exe", "vbcable_setup_X64.EXE", "nul.exe", "driver.inf."])
def test_extract_rejects_unsafe_names_and_duplicates(tmp_path, bad):
    with pytest.raises(ValueError):
        vb.extract(archive(vb.INSTALLER, bad), tmp_path)
    assert not list(tmp_path.iterdir())


def test_install_order_keep_files_until_exit(pinned):
    trace = []
    def verify(path):
        trace.append("verify")
        assert path.is_file()
    def run(path, hwnd):
        trace.append("run")
        assert hwnd == 14
        assert path.is_absolute() and path.name == vb.INSTALLER
        assert (path.parent / "driver.inf").is_file()
        trace.append(path)
        return 3010
    def probe():
        trace.append("probe")
        return False
    assert vb.install(14, registered=probe, fetch=lambda **k: pinned, verify=verify, launch=run, settle=lambda _: None) == "reboot"
    assert trace[:4] == ["probe", "verify", "probe", "run"]
    assert not trace[4].parent.exists()


def test_existing_installation_performs_no_download(pinned):
    assert vb.install(0, registered=lambda: True,
                      fetch=lambda **k: pytest.fail("installed; would download")) == "present"


def test_detect_concurrent_install_before_elevation(pinned):
    seen = iter([False, True])
    assert vb.install(0, registered=lambda: next(seen), fetch=lambda **k: pinned,
                      verify=lambda _: None, launch=lambda *a: pytest.fail("would elevate")) == "present"


def test_corrupt_zip_signature_failure_and_cancel_never_elevate(pinned):
    def forbidden(*args, **kwargs):
        pytest.fail("must not elevate")
    with pytest.raises(RuntimeError, match="검증본"):
        vb.install(0, registered=lambda: False, fetch=lambda **k: b"other", verify=forbidden, launch=forbidden)
    def invalid(_):
        raise RuntimeError("untrusted signature")
    with pytest.raises(RuntimeError, match="untrusted"):
        vb.install(0, registered=lambda: False, fetch=lambda **k: pinned, verify=invalid, launch=forbidden)
    with pytest.raises(vb.Cancelled):
        vb.install(0, registered=lambda: False, fetch=forbidden, verify=forbidden, launch=forbidden,
                   cancel=lambda: True)


def test_cancelled_elevation_and_nonzero_result(pinned):
    kwargs = dict(registered=lambda: False, fetch=lambda **k: pinned, verify=lambda _: None)
    with pytest.raises(vb.Cancelled):
        vb.install(0, **kwargs, launch=lambda *a: 1223)
    with pytest.raises(RuntimeError, match="5"):
        vb.install(0, **kwargs, launch=lambda *a: 5)


def test_official_package_can_be_staged(tmp_path):
    path = os.environ.get("VOXDESK_TEST_VBCABLE_ZIP")
    if not path:
        pytest.skip("set VOXDESK_TEST_VBCABLE_ZIP to the downloaded official ZIP")
    payload = Path(path).read_bytes()
    assert len(payload) == vb.PACK_BYTES and sha256(payload).hexdigest() == vb.PACK_SHA256
    exe = vb.extract(payload, tmp_path)
    assert exe.read_bytes()[:2] == b"MZ"
    assert len(list(tmp_path.iterdir())) == 31
    assert b'HardwareId="VBAudioVACWDM"' in (tmp_path / "vbMmeCable64_win10.inf").read_bytes()


def test_auto_setup_only_calls_signed_vendor_through_normal_elevation(monkeypatch, tmp_path):
    calls = []
    exe = tmp_path / vb.INSTALLER
    hwnd = 11
    def execute(ptr):
        entry = ptr._obj
        assert entry.lpVerb == "runas"
        assert entry.lpFile == str(exe)
        assert entry.hwnd == hwnd
        assert entry.lpParameters.split() == ["-i", "-h"]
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
    monkeypatch.setattr(vb.c, "WinDLL", lambda *args, **kw: object(), raising=False)
    monkeypatch.setattr(vb, "_fn", lambda dll, name, *args: callbacks[name])
    assert vb._elevated_setup(exe, hwnd) == 3010
    assert calls == ["execute", "close", "uninit"]


def test_zero_exit_is_not_success_without_endpoints_or_pnp(pinned):
    base = dict(fetch=lambda **kw: pinned, verify=lambda _: None, launch=lambda *a: 0,
                settle=lambda _: None)
    assert vb.install(0, registered=lambda: False, **base) == "not_detected"
    pnp = iter((False, False, True))
    assert vb.install(0, registered=lambda: next(pnp), **base) == "reboot"
    audio = iter((False, False, False, True))
    assert vb.install(0, registered=lambda: False, endpoint_ready=lambda: next(audio), **base) == "ready"


def test_existing_active_pair_short_circuits_before_download(pinned):
    assert vb.install(0, endpoint_ready=lambda: True, registered=lambda: pytest.fail("not needed"),
                      fetch=lambda **kw: pytest.fail("not needed")) == "present"


@pytest.mark.parametrize("state", ["present", "not_detected"])
def test_tuning_only_follows_a_new_install(monkeypatch, state):
    monkeypatch.setattr(vb, "install", lambda *a, **kw: state)
    monkeypatch.setattr(vb, "_save_driver_defaults", lambda *_: pytest.fail("unexpected settings change"))
    assert vb.install_with_settings(0) == (state, "")


@pytest.mark.parametrize("state", ["ready", "reboot"])
@pytest.mark.parametrize("result,note", [(0, "3,072"), (2, "유지"), (1, "저장하지 못")])
def test_post_install_readback_is_independent_of_driver_state(monkeypatch, state, result, note):
    monkeypatch.setattr(vb, "install", lambda *a, **kw: state)
    monkeypatch.setattr(vb, "_save_driver_defaults", lambda hwnd: result)
    actual, message = vb.install_with_settings(0)
    assert actual == state and note in message


def test_declining_settings_uac_keeps_successful_install(monkeypatch):
    monkeypatch.setattr(vb, "install", lambda *a, **kw: "ready")
    def decline(hwnd):
        raise vb.Cancelled()
    monkeypatch.setattr(vb, "_save_driver_defaults", decline)
    state, note = vb.install_with_settings(0)
    assert state == "ready" and "건너뛰" in note


@pytest.mark.skipif(os.name != "nt", reason="Windows registry integration")
def test_actual_windows_settings_command_in_isolated_user_key(monkeypatch):
    import subprocess
    import uuid
    import winreg

    key = "Software\\VoxDesk-test-" + uuid.uuid4().hex
    access = winreg.KEY_READ | winreg.KEY_WRITE | winreg.KEY_WOW64_64KEY
    registry = winreg.HKEY_CURRENT_USER
    def execute(path, hwnd, args, *, show):
        assert path.is_absolute() and path.name == "powershell.exe" and not show
        assert "'LocalMachine', 'Registry64'" in args
        assert r"'SOFTWARE\VB-Audio\Cable'" in args
        args = args.replace("'LocalMachine'", "'CurrentUser'").replace(r"SOFTWARE\VB-Audio\Cable", key)
        return subprocess.run(subprocess.list2cmdline([str(path)]) + " " + args,
                              executable=path, timeout=20, check=False).returncode
    monkeypatch.setattr(vb, "_run_elevated", execute)
    with winreg.CreateKeyEx(registry, key, 0, access) as h:
        winreg.SetValueEx(h, "VBAudioCableWDM_Latency", 0, winreg.REG_DWORD, 7168)
    try:
        assert vb._save_driver_defaults(0) == 0
        assert vb._save_driver_defaults(0) == 0  # retry is idempotent
        with winreg.OpenKey(registry, key, 0, access) as h:
            assert winreg.QueryValueEx(h, "VBAudioCableWDM_Latency") == (3072, winreg.REG_DWORD)
            assert winreg.QueryValueEx(h, "VBAudioCableWDM_SR") == (48000, winreg.REG_DWORD)
            winreg.SetValueEx(h, "VBAudioCableWDM_Latency", 0, winreg.REG_DWORD, 2304)
            winreg.DeleteValue(h, "VBAudioCableWDM_SR")
            assert vb._save_driver_defaults(0) == 2
            assert winreg.QueryValueEx(h, "VBAudioCableWDM_Latency")[0] == 2304
            with pytest.raises(FileNotFoundError):
                winreg.QueryValueEx(h, "VBAudioCableWDM_SR")
    finally:
        winreg.DeleteKeyEx(registry, key, winreg.KEY_WOW64_64KEY)
