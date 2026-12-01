"""Preserve the interactive user's audio endpoint roles across a PnP install."""
import ctypes as c
from ctypes import wintypes as w
from contextlib import contextmanager
import time

import uuid

GUID = c.c_ubyte * 16

def _guid(value):
    return GUID.from_buffer_copy(uuid.UUID(value).bytes_le)


def _method(pointer, index, result, *args):
    table = c.cast(pointer, c.POINTER(c.POINTER(c.c_void_p))).contents
    return c.WINFUNCTYPE(result, c.c_void_p, *args)(table[index])


def _check(hr, operation):
    if hr < 0:
        raise OSError(f"{operation}: HRESULT 0x{hr & 0xFFFFFFFF:08x}")


def _release(pointer):
    if pointer:
        _method(pointer, 2, w.ULONG)(pointer)


class _Key(c.Structure):
    _fields_ = [("guid", GUID), ("pid", w.DWORD)]


class _Value(c.Structure):
    _fields_ = [("vt", w.WORD), ("reserved", w.WORD * 3), ("value", c.c_void_p), ("extra", c.c_void_p)]


def _create(clsid, iid):
    ptr = c.c_void_p()
    _check(c.windll.ole32.CoCreateInstance(c.byref(_guid(clsid)), None, 1,
           c.byref(_guid(iid)), c.byref(ptr)), "CoCreateInstance")
    return ptr


def _role(enum, flow, role):
    from .vac import _LINE
    device, store, identifier = c.c_void_p(), c.c_void_p(), c.c_void_p()
    try:
        hr = _method(enum, 4, c.c_long, c.c_int, c.c_int, c.POINTER(c.c_void_p))(
            enum, flow, role, c.byref(device))
        if hr == -2147023728:  # E_NOTFOUND: this direction has no default
            return None
        _check(hr, "GetDefaultAudioEndpoint")
        _check(_method(device, 5, c.c_long, c.POINTER(c.c_void_p))(device, c.byref(identifier)), "GetId")
        _check(_method(device, 4, c.c_long, w.DWORD, c.POINTER(c.c_void_p))(device, 0, c.byref(store)), "OpenPropertyStore")
        key = _Key(_guid("a45c254e-df1c-4efd-8020-67d146a850e0"), 14)
        val = _Value()
        _check(_method(store, 5, c.c_long, c.POINTER(_Key), c.POINTER(_Value))(
            store, c.byref(key), c.byref(val)), "GetValue")
        try:
            name = c.wstring_at(val.value) if val.vt == 31 and val.value else ""
            return c.wstring_at(identifier), bool(_LINE.fullmatch(name.strip()))
        finally:
            c.windll.ole32.PropVariantClear(c.byref(val))
    finally:
        c.windll.ole32.CoTaskMemFree(identifier)
        _release(store)
        _release(device)


@contextmanager
def audio_roles():
    ole = c.windll.ole32
    hr = ole.CoInitializeEx(None, 2)
    if hr != -2147417850:  # RPC_E_CHANGED_MODE: caller already initialized an MTA
        _check(hr, "CoInitializeEx")
    enum = policy = None
    try:
        enum = _create("bcde0395-e52f-467c-8e3d-c4579291692e", "a95664d2-9614-4f35-a746-de8db63617e6")
        def snapshot():
            return {(flow, role): _role(enum, flow, role) for flow in (0, 1) for role in (0, 1, 2)}

        def set_role(key, identifier):
            nonlocal policy
            if not policy:
                policy = _create("870af99c-171d-4f9e-af0d-e63df40c2bc9", "f8679f50-850a-41cf-9c72-430f290290c8")
            _check(_method(policy, 13, c.c_long, w.LPCWSTR, c.c_int)(policy, identifier, key[1]), "SetDefaultEndpoint")
        yield snapshot, set_role
    finally:
        _release(policy)
        _release(enum)
        if hr >= 0:
            ole.CoUninitialize()


def displaced(before, current):
    return {key: previous[0] for key, previous in before.items()
            if previous and current[key] and current[key][1] and current[key][0] != previous[0]}


@contextmanager
def preserve_defaults():
    with audio_roles() as (snapshot, set_role):
        before = snapshot()
        def restore():
            for key, identifier in displaced(before, snapshot()).items():
                set_role(key, identifier)

        try:
            yield restore
        finally:
            # The endpoint builder and default-role notifications can arrive after
            # the PnP API returns. Only undo selection of the newly added VAC.
            for _ in range(8):
                restore()
                time.sleep(.25)
            if displaced(before, snapshot()):
                raise RuntimeError("VAC 설치 후 Windows 기본 장치를 복원하지 못했어요. 소리 설정을 확인하세요.")
