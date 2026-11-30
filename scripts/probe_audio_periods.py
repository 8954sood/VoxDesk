"""Read Windows adapter order and WASAPI shared-period capabilities. Opens no streams."""
from __future__ import annotations
import argparse
import ctypes as c
from ctypes import wintypes as w
import json
from pathlib import Path
import sys
import uuid

GUID = c.c_ubyte * 16


def guid(text):
    return GUID.from_buffer_copy(uuid.UUID(text).bytes_le)


def method(pointer, index, result, *args):
    table = c.cast(pointer, c.POINTER(c.POINTER(c.c_void_p))).contents
    return c.WINFUNCTYPE(result, c.c_void_p, *args)(table[index])


def check(hr):
    if hr < 0:
        raise OSError(f'HRESULT 0x{hr & 0xffffffff:08x}')


def release(pointer):
    if pointer:
        method(pointer, 2, w.ULONG)(pointer)


class PropertyKey(c.Structure):
    _fields_ = [('fmtid', GUID), ('pid', w.DWORD)]


class PropertyValue(c.Structure):
    _fields_ = [('vt', w.WORD), ('reserved', w.WORD*3),
               ('value', c.c_void_p), ('extra', c.c_void_p)]


class AdapterDesc(c.Structure):
    _fields_ = [('name', w.WCHAR*128), ('vendor', w.UINT), ('device', w.UINT),
               ('subsystem', w.UINT), ('revision', w.UINT),
               ('video_memory', c.c_size_t), ('system_memory', c.c_size_t),
               ('shared_memory', c.c_size_t), ('luid_low', w.DWORD),
               ('luid_high', w.LONG), ('flags', w.UINT)]


def adapters():
    factory = c.c_void_p()
    check(c.windll.dxgi.CreateDXGIFactory1(
        c.byref(guid('770aae78-f26f-4dba-a829-253c83d1b387')), c.byref(factory)))
    rows = []
    try:
        for index in range(32):
            adapter = c.c_void_p()
            hr = method(factory,12,c.c_long,w.UINT,c.POINTER(c.c_void_p))(factory,index,c.byref(adapter))
            if hr & 0xffffffff == 0x887a0002:  # DXGI_ERROR_NOT_FOUND
                break
            check(hr)
            try:
                desc = AdapterDesc()
                check(method(adapter,10,c.c_long,c.POINTER(AdapterDesc))(adapter,c.byref(desc)))
                rows.append(dict(index=index,name=desc.name,vendor=hex(desc.vendor),
                                 video_memory_bytes=desc.video_memory,
                                 luid=f'{desc.luid_high & 0xffffffff:08x}:{desc.luid_low:08x}'))
            finally:
                release(adapter)
    finally:
        release(factory)
    return rows


def shared_periods():
    ole = c.windll.ole32
    check(ole.CoInitializeEx(None,0))
    enumerator, collection = c.c_void_p(), c.c_void_p()
    rows = []
    try:
        check(ole.CoCreateInstance(c.byref(guid('BCDE0395-E52F-467C-8E3D-C4579291692E')),
            None,23,c.byref(guid('A95664D2-9614-4F35-A746-DE8DB63617E6')),c.byref(enumerator)))
        check(method(enumerator,3,c.c_long,c.c_int,w.DWORD,c.POINTER(c.c_void_p))(
            enumerator,2,1,c.byref(collection)))
        count = w.UINT()
        check(method(collection,3,c.c_long,c.POINTER(w.UINT))(collection,c.byref(count)))
        for index in range(count.value):
            device, store, client, fmt = (c.c_void_p() for _ in range(4))
            row = dict(index=index)
            rows.append(row)
            try:
                check(method(collection,4,c.c_long,w.UINT,c.POINTER(c.c_void_p))(collection,index,c.byref(device)))
                check(method(device,4,c.c_long,w.DWORD,c.POINTER(c.c_void_p))(device,0,c.byref(store)))
                key = PropertyKey(guid('a45c254e-df1c-4efd-8020-67d146a850e0'),14)
                value = PropertyValue()
                check(method(store,5,c.c_long,c.POINTER(PropertyKey),c.POINTER(PropertyValue))(
                    store,c.byref(key),c.byref(value)))
                try:
                    row['name'] = c.wstring_at(value.value)
                finally:
                    ole.PropVariantClear(c.byref(value))
                check(method(device,3,c.c_long,c.POINTER(GUID),w.DWORD,c.c_void_p,c.POINTER(c.c_void_p))(
                    device,c.byref(guid('7ED4EE07-8E67-4CD4-8C1A-2B7A5987AD42')),23,None,c.byref(client)))
                check(method(client,8,c.c_long,c.POINTER(c.c_void_p))(client,c.byref(fmt)))
                rate = c.cast(fmt.value+4,c.POINTER(w.DWORD)).contents.value
                periods = [w.UINT() for _ in range(4)]
                check(method(client,18,c.c_long,c.c_void_p,*([c.POINTER(w.UINT)]*4))(
                    client,fmt,*(c.byref(v) for v in periods)))
                row['mix_rate'] = rate
                for name, value in zip(('default','fundamental','min','max'),periods):
                    row[name+'_frames'] = value.value
                    row[name+'_ms'] = 1000*value.value/rate
            except OSError as exc:
                row['error'] = str(exc)
            finally:
                if fmt:
                    ole.CoTaskMemFree(fmt)
                release(client)
                release(store)
                release(device)
    finally:
        release(collection)
        release(enumerator)
        ole.CoUninitialize()
    return rows


if __name__ == '__main__':
    if sys.platform != 'win32' or c.sizeof(c.c_void_p) != 8:
        raise SystemExit('Windows x64 is required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path, default=Path('diagnostics.json'))
    args = parser.parse_args()
    result = dict(dxgi_adapters=adapters(),wasapi_shared_periods=shared_periods())
    args.json.parent.mkdir(parents=True,exist_ok=True)
    args.json.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2))
