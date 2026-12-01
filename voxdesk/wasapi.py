"""Event-driven IAudioClient3 shared-mode output, without changing audio DSP.

COM objects and the render buffer belong to one dedicated audio thread. The
callback receives float32 samples and correlated device/QPC timing, like the
PortAudio callback. No exclusive access or system device settings are changed.
"""

from __future__ import annotations
import ctypes as c
from ctypes import wintypes as w
import math
import sys
import threading
import time
from types import SimpleNamespace
import uuid
import numpy as np

GUID = c.c_ubyte * 16
_gil_lock = threading.Lock()
_gil_users = 0
_gil_previous = None


def _audio_gil(enter):
    """Bound Python callback contention while native audio streams are alive."""
    global _gil_users, _gil_previous
    with _gil_lock:
        if enter:
            if not _gil_users:
                _gil_previous = sys.getswitchinterval()
                if _gil_previous > 0.001:
                    sys.setswitchinterval(0.001)
            _gil_users += 1
        else:
            _gil_users -= 1
            if not _gil_users and _gil_previous is not None and sys.getswitchinterval() == 0.001:
                sys.setswitchinterval(_gil_previous)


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


def _endpoint(enumerator, name, direction=0):
    collection = c.c_void_p()
    found = []
    try:
        _check(
            _method(enumerator, 3, c.c_long, c.c_int, w.DWORD, c.POINTER(c.c_void_p))(
                enumerator, direction, 1, c.byref(collection)
            ),
            "EnumAudioEndpoints",
        )
        count = w.UINT()
        _check(_method(collection, 3, c.c_long, c.POINTER(w.UINT))(collection, c.byref(count)), "GetCount")
        for i in range(count.value):
            device, store = c.c_void_p(), c.c_void_p()
            try:
                _check(
                    _method(collection, 4, c.c_long, w.UINT, c.POINTER(c.c_void_p))(
                        collection, i, c.byref(device)
                    ),
                    "Item",
                )
                _check(
                    _method(device, 4, c.c_long, w.DWORD, c.POINTER(c.c_void_p))(device, 0, c.byref(store)),
                    "OpenPropertyStore",
                )
                key = _Key(_guid("a45c254e-df1c-4efd-8020-67d146a850e0"), 14)
                value = _Value()
                _check(
                    _method(store, 5, c.c_long, c.POINTER(_Key), c.POINTER(_Value))(
                        store, c.byref(key), c.byref(value)
                    ),
                    "GetValue",
                )
                try:
                    matches = value.vt == 31 and c.wstring_at(value.value) == name
                finally:
                    c.windll.ole32.PropVariantClear(c.byref(value))
                if matches:
                    found.append(device)
                    device = c.c_void_p()
            finally:
                _release(store)
                _release(device)
        if len(found) != 1:
            raise OSError("WASAPI endpoint name is missing or ambiguous")
        return found.pop()
    finally:
        for device in found:
            _release(device)
        _release(collection)


def choose_period(minimum, fundamental, maximum, requested=0):
    if not 0 < minimum <= maximum or fundamental <= 0 or requested < 0:
        raise ValueError("Invalid shared engine period")
    value = math.ceil(max(minimum, requested) / fundamental) * fundamental
    if value > maximum:
        raise ValueError("Requested shared engine period is unsupported")
    return value


def _render_timestamp(now, correlated, padding, capacity, rate, latency):
    """Estimate the first writable frame's DAC time if the device clock drifts off the queue."""
    # Shared-mode padding is the number of already-queued render frames. A
    # virtual clock can count frames at a different rate from the writer.
    if now <= correlated <= now + capacity / rate + latency:
        return correlated, False
    return now + padding / rate, True


class SharedOutput:
    def __init__(
        self,
        *,
        name,
        callback,
        channels=2,
        samplerate=48000,
        period_frames=0,
        target_periods=2,
        on_error=lambda reason: None,
        **unused,
    ):
        if sys.platform != "win32" or c.sizeof(c.c_void_p) != 8:
            raise OSError("IAudioClient3 output requires Windows x64")
        self.name, self.callback, self.channels, self.rate = name, callback, channels, samplerate
        self.requested_period = period_frames
        self.target_periods = target_periods
        self.on_error = on_error
        self.latency = None
        self.info = {}
        self.error = None
        self._stop, self._start, self._prepared, self._running = (threading.Event() for _ in range(4))
        self._thread = threading.Thread(target=self._run, name="VoxDesk WASAPI render", daemon=True)
        self._thread.start()
        if not self._prepared.wait(5.0):
            self.close()
            raise TimeoutError("IAudioClient3 initialization timed out")
        if self.error:
            self.close()
            raise self.error

    def start(self):
        self._start.set()
        if not self._running.wait(3.0):
            self.close()
            raise TimeoutError("IAudioClient3 start timed out")
        if self.error:
            raise self.error

    def abort(self, **unused):
        self._stop.set()
        self._start.set()

    def close(self, **unused):
        self.abort()
        if threading.current_thread() is not self._thread:
            self._thread.join(2.0)

    def _run(self):
        ole, kernel = c.windll.ole32, c.windll.kernel32
        enum, device, client, render, clock, fmt = (c.c_void_p() for _ in range(6))
        event = mmcss = None
        initialized = started = gil_active = False
        try:
            _check(ole.CoInitializeEx(None, 0), "CoInitializeEx")
            initialized = True
            _check(
                ole.CoCreateInstance(
                    c.byref(_guid("BCDE0395-E52F-467C-8E3D-C4579291692E")),
                    None,
                    23,
                    c.byref(_guid("A95664D2-9614-4F35-A746-DE8DB63617E6")),
                    c.byref(enum),
                ),
                "CoCreateInstance",
            )
            device = _endpoint(enum, self.name)
            _check(
                _method(device, 3, c.c_long, c.POINTER(GUID), w.DWORD, c.c_void_p, c.POINTER(c.c_void_p))(
                    device, c.byref(_guid("7ED4EE07-8E67-4CD4-8C1A-2B7A5987AD42")), 23, None, c.byref(client)
                ),
                "Activate",
            )
            _check(_method(client, 8, c.c_long, c.POINTER(c.c_void_p))(client, c.byref(fmt)), "GetMixFormat")
            data = c.string_at(fmt, 18)
            if int.from_bytes(data[:2], "little") == 65534 and int.from_bytes(data[16:18], "little") >= 22:
                data = c.string_at(fmt, 40)
            tag, channels = int.from_bytes(data[:2], "little"), int.from_bytes(data[2:4], "little")
            rate, bits = int.from_bytes(data[4:8], "little"), int.from_bytes(data[14:16], "little")
            floating = tag == 3 or (
                tag == 65534 and data[24:40] == bytes(_guid("00000003-0000-0010-8000-00aa00389b71"))
            )
            if not floating or bits != 32 or rate != self.rate or channels != self.channels:
                raise OSError(
                    "Shared output requires the selected endpoint mix format to be 48k float32 stereo"
                )
            periods = [w.UINT() for _ in range(4)]
            _check(
                _method(client, 18, c.c_long, c.c_void_p, *([c.POINTER(w.UINT)] * 4))(
                    client, fmt, *(c.byref(v) for v in periods)
                ),
                "GetSharedModeEnginePeriod",
            )
            default, fundamental, minimum, maximum = (v.value for v in periods)
            period = choose_period(minimum, fundamental, maximum, self.requested_period)
            _check(
                _method(client, 20, c.c_long, w.DWORD, w.UINT, c.c_void_p, c.c_void_p)(
                    client, 0x40000, period, fmt, None
                ),
                "InitializeSharedAudioStream",
            )
            kernel.CreateEventW.argtypes = [c.c_void_p, w.BOOL, w.BOOL, w.LPCWSTR]
            kernel.CreateEventW.restype = w.HANDLE
            kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
            kernel.WaitForSingleObject.restype = w.DWORD
            kernel.CloseHandle.argtypes = [w.HANDLE]
            event = kernel.CreateEventW(None, False, False, None)
            if not event:
                raise c.WinError()
            _check(_method(client, 13, c.c_long, w.HANDLE)(client, event), "SetEventHandle")
            buffer_frames = w.UINT()
            _check(
                _method(client, 4, c.c_long, c.POINTER(w.UINT))(client, c.byref(buffer_frames)),
                "GetBufferSize",
            )
            latency = c.c_longlong()
            _check(
                _method(client, 5, c.c_long, c.POINTER(c.c_longlong))(client, c.byref(latency)),
                "GetStreamLatency",
            )
            service = _method(client, 14, c.c_long, c.POINTER(GUID), c.POINTER(c.c_void_p))
            _check(
                service(client, c.byref(_guid("F294ACFC-3146-4483-A7BF-ADDCA7C260E2")), c.byref(render)),
                "GetRenderClient",
            )
            _check(
                service(client, c.byref(_guid("CD63314F-3FBA-4a1b-812c-EF96358728E7")), c.byref(clock)),
                "GetAudioClock",
            )
            frequency = c.c_ulonglong()
            _check(
                _method(clock, 3, c.c_long, c.POINTER(c.c_ulonglong))(clock, c.byref(frequency)),
                "GetFrequency",
            )
            if not frequency.value:
                raise OSError("Invalid audio clock frequency")
            qpc, qpf = c.c_longlong(), c.c_longlong()
            kernel.QueryPerformanceFrequency(c.byref(qpf))
            before = time.perf_counter()
            kernel.QueryPerformanceCounter(c.byref(qpc))
            qpc_offset = (before + time.perf_counter()) / 2 - qpc.value / qpf.value
            self.latency = latency.value / 1e7
            # VAC can report two free periods after a single interrupt. Refilling
            # both consumes separated audio faster than the input clock.
            target_frames = min(buffer_frames.value, self.target_periods * period)
            self.info = dict(
                backend="IAudioClient3",
                period_frames=period,
                buffer_frames=buffer_frames.value,
                target_queue_frames=target_frames,
                default_period_frames=default,
                stream_latency_s=self.latency,
                clock="IAudioClock/QPC",
                padding_clock_callbacks=0,
            )
            self._prepared.set()
            while not self._start.wait(0.1):
                if self._stop.is_set():
                    return
            if self._stop.is_set():
                return
            _audio_gil(True)
            gil_active = True
            try:
                avrt = c.windll.avrt
                avrt.AvSetMmThreadCharacteristicsW.argtypes = [w.LPCWSTR, c.POINTER(w.DWORD)]
                avrt.AvSetMmThreadCharacteristicsW.restype = w.HANDLE
                avrt.AvRevertMmThreadCharacteristics.argtypes = [w.HANDLE]
                task = w.DWORD()
                mmcss = avrt.AvSetMmThreadCharacteristicsW("Pro Audio", c.byref(task))
                self.info["mmcss"] = bool(mmcss)
            except OSError:
                self.info["mmcss"] = False
            get_buffer = _method(render, 3, c.c_long, w.UINT, c.POINTER(c.c_void_p))
            release_buffer = _method(render, 4, c.c_long, w.UINT, w.DWORD)
            padding_fn = _method(client, 6, c.c_long, c.POINTER(w.UINT))
            position_fn = _method(clock, 4, c.c_long, c.POINTER(c.c_ulonglong), c.POINTER(c.c_ulonglong))
            pointer = c.c_void_p()
            _check(get_buffer(render, target_frames, c.byref(pointer)), "Prime GetBuffer")
            _check(release_buffer(render, target_frames, 2), "Prime ReleaseBuffer")  # silence
            written = target_frames
            _check(_method(client, 10, c.c_long)(client), "Start")
            started = True
            self._running.set()
            last_event = time.perf_counter()
            while not self._stop.is_set():
                signalled = kernel.WaitForSingleObject(event, 100)
                if self._stop.is_set():
                    break
                if signalled == 258:
                    if time.perf_counter() - last_event > 1.0:
                        raise TimeoutError("WASAPI render event stopped")
                    continue
                if signalled != 0:
                    raise c.WinError()
                last_event = time.perf_counter()
                padding = w.UINT()
                _check(padding_fn(client, c.byref(padding)), "GetCurrentPadding")
                n = target_frames - padding.value
                if n <= 0:
                    continue
                pos, stamp = c.c_ulonglong(), c.c_ulonglong()
                _check(position_fn(clock, c.byref(pos), c.byref(stamp)), "GetPosition")
                # GetPosition uses audio-clock units, not necessarily frames.
                # Its correlated QPC time is in 100 ns units.
                played = pos.value / frequency.value * self.rate
                underflow = played > written + 1
                if underflow:
                    written = math.ceil(played)
                now = time.perf_counter()
                dac = stamp.value / 1e7 + qpc_offset + (written - played) / self.rate
                dac, estimated = _render_timestamp(now, dac, padding.value, buffer_frames.value,
                                                   self.rate, self.latency)
                if estimated:
                    self.info["padding_clock_callbacks"] += 1
                timing = SimpleNamespace(currentTime=now, outputBufferDacTime=dac)
                _check(get_buffer(render, n, c.byref(pointer)), "GetBuffer")
                try:
                    view = np.ctypeslib.as_array(
                        c.cast(pointer, c.POINTER(c.c_float)), shape=(n * channels,)
                    ).reshape(n, channels)
                    view.fill(0)
                    self.callback(view, n, timing, SimpleNamespace(output_underflow=underflow))
                except BaseException:
                    release_buffer(render, n, 2)
                    raise
                _check(release_buffer(render, n, 0), "ReleaseBuffer")
                written += n
        except Exception as exc:
            self.error = exc
            if started and not self._stop.is_set():
                self.on_error(f"WASAPI 출력 오류: {exc}")
        finally:
            self._prepared.set()
            self._running.set()
            if started:
                _method(client, 11, c.c_long)(client)
            if mmcss:
                c.windll.avrt.AvRevertMmThreadCharacteristics(mmcss)
            if fmt:
                ole.CoTaskMemFree(fmt)
            for pointer in (clock, render, client, device, enum):
                _release(pointer)
            if event:
                kernel.CloseHandle(event)
            if initialized:
                ole.CoUninitialize()
            if gil_active:
                _audio_gil(False)
