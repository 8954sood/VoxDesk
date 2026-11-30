"""Opt-in VAC Lite setup; callback code runs outside the GUI thread."""
from __future__ import annotations

import ctypes as c
from ctypes import wintypes as w
from hashlib import sha256
import io
from pathlib import Path
import re
import stat
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile

PRODUCT = "https://vac.muzychenko.net/en/download.htm"
LICENSING = "https://vac.muzychenko.net/en/license.txt"
DOWNLOAD = "https://software.muzychenko.net/freeware/vac471lite.zip"
PACK_BYTES = 1_385_091
PACK_SHA256 = "1ed42a7e763bf6237438fb62191ae88b2922f014b37658b29d7801d72c9d5357"
INSTALLER = "setup64.exe"
_RESERVED = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", re.I)
_LINE = re.compile(r"^line 1\s*\(\s*(?:\d+\s*-\s*)?virtual audio cable\s*\)$", re.I)


class Cancelled(Exception):
    pass


def supported():
    return sys.platform == "win32" and c.sizeof(c.c_void_p) == 8


def is_ks_render(device):
    return ("WDM-KS" in device.api.upper() and device.outputs >= 2 and
            device.name.casefold().endswith("(virtual cable 1)"))


def endpoints(devices):
    """Match the first VAC line in each WASAPI direction."""
    render, capture = [], []
    for key, dev in devices.items():
        if "WASAPI" not in dev.api.upper():
            continue
        name = dev.name.strip()
        if dev.outputs > 0 and _LINE.fullmatch(name):
            render.append(key)
        if dev.inputs > 0 and _LINE.fullmatch(name):
            capture.append(key)
    return render, capture


def endpoint_state(render, capture, registered=False):
    if len(render) == len(capture) == 1:
        return "ready"
    if render or capture or registered:
        return "registered"
    return "missing"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("VAC Lite 공식 다운로드 주소가 변경됐어요. 공식 페이지를 이용해 주세요.")


def _check(cancel):
    if cancel():
        raise Cancelled()


def download(*, cancel=lambda: False):
    req = Request(DOWNLOAD, headers={"User-Agent": "VoxDesk-VAC/1", "Accept-Encoding": "identity"})
    chunks = bytearray()
    try:
        with build_opener(_NoRedirect()).open(req, timeout=12) as source:
            while len(chunks) <= PACK_BYTES:
                _check(cancel)
                block = source.read(min(64 * 1024, PACK_BYTES + 1 - len(chunks)))
                if not block:
                    break
                chunks.extend(block)
    except (URLError, OSError):
        raise RuntimeError("VAC Lite를 내려받지 못했어요. 연결을 확인하거나 공식 페이지를 이용해 주세요.") from None
    payload = bytes(chunks)
    if len(payload) != PACK_BYTES or sha256(payload).hexdigest() != PACK_SHA256:
        raise RuntimeError("VAC Lite 패키지가 검증본과 일치하지 않아요. 설치하지 않았어요.")
    return payload


def extract(payload, target):
    """Validate the original directory layout before staging the pinned package."""
    with ZipFile(io.BytesIO(payload)) as z:
        members = z.infolist()
        if len(members) > 64 or sum(x.file_size for x in members) > 8_000_000:
            raise ValueError("VAC Lite 압축 파일 구조가 올바르지 않아요.")
        folders = {"arm64", "tools", "x64", "x86"}
        names = set()
        files = set()
        for member in members:
            name = member.filename.removesuffix("/")
            parts = name.split("/")
            mode = stat.S_IFMT(member.external_attr >> 16)
            valid = (len(parts) == 1 or len(parts) == 2 and parts[0] in folders)
            if (not valid or name.casefold() in names
                    or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", part)
                           or part.endswith(".") or _RESERVED.fullmatch(part) for part in parts)
                    or (member.is_dir() and (name not in folders or mode not in (0, stat.S_IFDIR)))
                    or (not member.is_dir() and (name.casefold() in folders or mode not in (0, stat.S_IFREG)))):
                raise ValueError("VAC Lite 압축 파일에 예상하지 못한 경로가 있어요.")
            names.add(name.casefold())
            if not member.is_dir():
                files.add(name)
        if INSTALLER not in files:
            raise ValueError("VAC Lite 64비트 설치 파일을 찾지 못했어요.")
        for member in members:
            dest = target / member.filename
            if member.is_dir():
                dest.mkdir(exist_ok=True)
            else:
                dest.parent.mkdir(exist_ok=True)
                with dest.open("xb") as file:
                    file.write(z.read(member))
    return target / INSTALLER


class _GUID(c.Structure):
    _fields_ = [("a", c.c_uint32), ("b", c.c_uint16), ("c", c.c_uint16), ("d", c.c_ubyte * 8)]


def _guid(value):
    from uuid import UUID
    return _GUID.from_buffer_copy(UUID(value).bytes_le)


class _SP_DEVINFO_DATA(c.Structure):
    _fields_ = [("cbSize", w.DWORD), ("ClassGuid", _GUID),
                ("DevInst", w.DWORD), ("Reserved", c.c_size_t)]


def _fn(dll, name, restype, *args):
    fn = getattr(dll, name)
    fn.restype = restype
    fn.argtypes = args
    return fn


def driver_registered():
    """Enumerate present MEDIA-class PnP nodes; disabled cable counts as installed."""
    if not supported():
        return False
    setup = c.WinDLL("setupapi", use_last_error=True)
    devices = _fn(setup, "SetupDiGetClassDevsW", w.HANDLE, c.POINTER(_GUID),
                  w.LPCWSTR, w.HWND, w.DWORD)
    enum = _fn(setup, "SetupDiEnumDeviceInfo", w.BOOL, w.HANDLE, w.DWORD,
               c.POINTER(_SP_DEVINFO_DATA))
    prop = _fn(setup, "SetupDiGetDeviceRegistryPropertyW", w.BOOL, w.HANDLE,
               c.POINTER(_SP_DEVINFO_DATA), w.DWORD, c.POINTER(w.DWORD),
               c.c_void_p, w.DWORD, c.POINTER(w.DWORD))
    destroy = _fn(setup, "SetupDiDestroyDeviceInfoList", w.BOOL, w.HANDLE)
    media = _guid("4d36e96c-e325-11ce-bfc1-08002be10318")
    handle = devices(c.byref(media), None, None, 0x02)  # DIGCF_PRESENT
    if handle is None or handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        index = 0
        while True:
            row = _SP_DEVINFO_DATA()
            row.cbSize = c.sizeof(row)
            if not enum(handle, index, c.byref(row)):
                error = c.get_last_error()
                if error == 259:  # ERROR_NO_MORE_ITEMS
                    return False
                raise c.WinError(error)
            index += 1
            buf = c.create_unicode_buffer(4096)
            regtype = w.DWORD()
            size = w.DWORD()
            if prop(handle, c.byref(row), 1, c.byref(regtype), buf, c.sizeof(buf), c.byref(size)):
                for hwid in buf[:size.value // 2].split("\x00"):
                    if hwid.casefold() in {"virtualaudiocable_83ed7f0e", r"root\virtualaudiocable_83ed7f0e"}:
                        return True
            else:
                error = c.get_last_error()
                if error not in (13, 2):  # Device has no hardware ID property.
                    raise c.WinError(error)
    finally:
        destroy(handle)


class _TRUST_FILE(c.Structure):
    _fields_ = [("cbStruct", w.DWORD), ("pcwszFilePath", w.LPCWSTR),
                ("hFile", w.HANDLE), ("pgKnownSubject", c.c_void_p)]


class _TRUST_DATA(c.Structure):
    _fields_ = [("cbStruct", w.DWORD), ("pPolicyCallbackData", c.c_void_p),
                ("pSIPClientData", c.c_void_p), ("dwUIChoice", w.DWORD),
                ("fdwRevocationChecks", w.DWORD), ("dwUnionChoice", w.DWORD),
                ("pFile", c.POINTER(_TRUST_FILE)), ("dwStateAction", w.DWORD),
                ("hWVTStateData", w.HANDLE), ("pwszURLReference", w.LPCWSTR),
                ("dwProvFlags", w.DWORD), ("dwUIContext", w.DWORD),
                ("pSignatureSettings", c.c_void_p)]


def _verify_signature(path):
    action = _guid("00aac56b-cd44-11d0-8cc2-00c04fc295ee")
    dll = c.WinDLL("wintrust", use_last_error=True)
    verify = _fn(dll, "WinVerifyTrust", w.LONG, w.HWND, c.POINTER(_GUID),
                 c.POINTER(_TRUST_DATA))
    file = _TRUST_FILE(c.sizeof(_TRUST_FILE), str(path), None, None)
    data = _TRUST_DATA()
    data.cbStruct = c.sizeof(data)
    data.dwUIChoice = 2  # WTD_UI_NONE
    data.dwUnionChoice = 1  # WTD_CHOICE_FILE
    data.pFile = c.pointer(file)
    data.dwStateAction = 1  # WTD_STATEACTION_VERIFY
    data.fdwRevocationChecks = 1  # WTD_REVOKE_WHOLECHAIN
    data.dwProvFlags = 0x80  # WTD_REVOCATION_CHECK_CHAIN_EXCLUDE_ROOT
    try:
        status = verify(w.HWND(-1), c.byref(action), c.byref(data))
        if status != 0:
            raise RuntimeError(f"Windows에서 VAC Lite 디지털 서명을 확인하지 못했어요 (0x{status & 0xffffffff:08X}).")
    finally:
        data.dwStateAction = 2  # WTD_STATEACTION_CLOSE
        verify(w.HWND(-1), c.byref(action), c.byref(data))


class _SHELLEXECUTEINFOW(c.Structure):
    _fields_ = [("cbSize", w.DWORD), ("fMask", w.ULONG), ("hwnd", w.HWND),
                ("lpVerb", w.LPCWSTR), ("lpFile", w.LPCWSTR), ("lpParameters", w.LPCWSTR),
                ("lpDirectory", w.LPCWSTR), ("nShow", c.c_int), ("hInstApp", w.HINSTANCE),
                ("lpIDList", c.c_void_p), ("lpClass", w.LPCWSTR), ("hkeyClass", w.HKEY),
                ("dwHotKey", w.DWORD), ("hIconOrMonitor", w.HANDLE), ("hProcess", w.HANDLE)]


def _elevated_setup(path, hwnd):
    shell = c.WinDLL("shell32", use_last_error=True)
    kernel = c.WinDLL("kernel32", use_last_error=True)
    ole = c.WinDLL("ole32", use_last_error=True)
    init = _fn(ole, "CoInitializeEx", w.LONG, c.c_void_p, w.DWORD)
    uninit = _fn(ole, "CoUninitialize", None)
    execute = _fn(shell, "ShellExecuteExW", w.BOOL, c.POINTER(_SHELLEXECUTEINFOW))
    wait = _fn(kernel, "WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)
    get_exit = _fn(kernel, "GetExitCodeProcess", w.BOOL, w.HANDLE, c.POINTER(w.DWORD))
    close = _fn(kernel, "CloseHandle", w.BOOL, w.HANDLE)
    entry = _SHELLEXECUTEINFOW()
    entry.cbSize = c.sizeof(entry)
    entry.fMask = 0x40 | 0x100 | 0x400  # Keep process handle, synchronous shell, no shell error UI.
    entry.hwnd = hwnd
    entry.lpVerb = "runas"
    entry.lpFile = str(path)
    entry.lpDirectory = str(path.parent)
    entry.nShow = 1
    rc = init(None, 0x2 | 0x4)  # COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE
    if rc < 0:
        raise RuntimeError("Windows 설치 창을 초기화하지 못했어요.")
    try:
        if not execute(c.byref(entry)):
            error = c.get_last_error()
            if error == 1223:
                raise Cancelled()
            raise RuntimeError(f"VAC Lite 공식 설치 프로그램을 열지 못했어요 (Windows 오류 {error}).")
        if not entry.hProcess:
            raise RuntimeError("설치 프로그램을 추적하지 못했어요. 설치 후 장치를 새로고침하세요.")
        try:
            if wait(entry.hProcess, 0xffffffff) != 0:
                raise RuntimeError("설치 완료를 확인하지 못했어요. 설치 후 장치를 새로고침하세요.")
            code = w.DWORD()
            if not get_exit(entry.hProcess, c.byref(code)):
                raise RuntimeError("설치 결과를 읽지 못했어요.")
            return code.value
        finally:
            close(entry.hProcess)
    finally:
        uninit()


def install(hwnd, *, status=lambda _: None, cancel=lambda: False,
            registered=None, fetch=None, verify=None, launch=None, endpoint_ready=None,
            settle=time.sleep):
    """Download in user context; run only the verified vendor setup elevated."""
    if not supported():
        raise RuntimeError("VAC Lite 설치는 Windows x64용 VoxDesk에서만 지원해요.")
    registered = registered or driver_registered
    endpoint_ready = endpoint_ready or (lambda: False)
    fetch, verify, launch = fetch or download, verify or _verify_signature, launch or _elevated_setup
    if endpoint_ready() or registered():
        return "present"
    _check(cancel)
    status("공식 서버에서 VAC Lite 패키지를 내려받는 중…")
    payload = fetch(cancel=cancel)
    if len(payload) != PACK_BYTES or sha256(payload).hexdigest() != PACK_SHA256:
        raise RuntimeError("VAC Lite 패키지가 검증본과 일치하지 않아요. 설치하지 않았어요.")
    _check(cancel)
    with tempfile.TemporaryDirectory(prefix="VoxDesk-VAC-") as tmp:
        exe = extract(payload, Path(tmp)).resolve()
        status("Windows 디지털 서명을 확인하는 중…")
        verify(exe)
        _check(cancel)
        if endpoint_ready() or registered():
            return "present"
        status("Windows 관리자 승인을 거쳐 VAC Lite 설치 창에서 라이선스와 Install을 확인해 주세요.")
        code = launch(exe, hwnd)
    if code == 1223:
        raise Cancelled()
    if code not in (0, 1641, 3010):
        raise RuntimeError(f"VAC Lite 설치가 완료되지 않았어요 (종료 코드 {code}).")
    status("설치 프로그램이 종료됐어요. Windows에서 가상 오디오 장치를 확인하는 중…")
    for attempt in range(8):
        _check(cancel)
        if endpoint_ready():
            return "ready"
        if attempt < 7:
            settle(.75)
    if registered() or code in (1641, 3010):
        return "reboot"
    return "not_detected"
