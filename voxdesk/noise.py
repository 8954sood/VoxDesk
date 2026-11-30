"""Optional, local RNNoise post-filter. The dry signal is already voice-separated."""
from __future__ import annotations

import ctypes as c
from pathlib import Path
import sys
from threading import Lock

import numpy as np

FRAME = 480  # RNNoise v0.1: 10 ms at 48 kHz, with one frame of look-ahead.
_FLOAT = c.POINTER(c.c_float)
_lock = Lock()
_cached = None


def _ptr(x):
    return x.ctypes.data_as(_FLOAT)


def _library():
    global _cached
    with _lock:
        if _cached is not None:
            return _cached
        here = Path(__file__).resolve().parent
        name = "rnnoise_voxdesk.dll" if sys.platform == "win32" else "librnnoise_voxdesk.so"
        path = here / name
        if sys.platform != "win32" and not path.is_file():
            path = here.parent / "build" / name
        try:
            lib = c.CDLL(str(path))
            lib.rnnoise_create.argtypes, lib.rnnoise_create.restype = [], c.c_void_p
            lib.rnnoise_destroy.argtypes, lib.rnnoise_destroy.restype = [c.c_void_p], None
            lib.rnnoise_process_frame.argtypes = [c.c_void_p, _FLOAT, _FLOAT]
            lib.rnnoise_process_frame.restype = c.c_float
        except (OSError, AttributeError) as exc:
            raise RuntimeError("소음 억제 모듈을 불러오지 못했어요. 업데이트를 다시 풀거나 주변 소음 억제를 꺼 주세요.") from exc
        # v0.1 initializes shared FFT/window tables on its first process call.
        st = lib.rnnoise_create()
        if not st:
            raise MemoryError("RNNoise state allocation failed")
        try:
            zero, out = np.zeros(FRAME, np.float32), np.empty(FRAME, np.float32)
            lib.rnnoise_process_frame(st, _ptr(out), _ptr(zero))
        finally:
            lib.rnnoise_destroy(st)
        _cached = lib
        return lib


class NoiseSuppressor:
    def __init__(self):
        self.lib = _library()
        self.state = self.lib.rnnoise_create()
        if not self.state:
            raise MemoryError("RNNoise state allocation failed")
        self.tail = np.empty(0, np.float32)
        self.last = None
        self.finished = False
        self.tmp_in = np.empty(FRAME, np.float32)
        self.tmp_out = np.empty(FRAME, np.float32)
        self.in_ptr, self.out_ptr = _ptr(self.tmp_in), _ptr(self.tmp_out)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.state:
            self.lib.rnnoise_destroy(self.state)
            self.state = None

    def _frame(self, frame):
        np.multiply(frame, 32768., out=self.tmp_in)
        speech = self.lib.rnnoise_process_frame(self.state, self.out_ptr, self.in_ptr)
        dry, self.last = self.last, frame.copy()
        if dry is None:
            return None
        # Keep a little separated speech for quiet consonants. Raise the dry
        # contribution on speech-like frames instead of hard-gating the signal.
        wet = .75 - .20 * float(np.clip((speech - .2) / .6, 0., 1.))
        return self.tmp_out * np.float32(wet / 32768.) + dry * np.float32(1. - wet)

    def process(self, x):
        if not self.state:
            raise RuntimeError("RNNoise is closed")
        if self.finished:
            raise RuntimeError("RNNoise segment is already flushed")
        data = np.concatenate((self.tail, np.asarray(x, dtype=np.float32).reshape(-1)))
        end = len(data) // FRAME * FRAME
        self.tail = data[end:].copy()
        blocks = [self._frame(data[i:i+FRAME]) for i in range(0, end, FRAME)]
        blocks = [b for b in blocks if b is not None]
        return np.concatenate(blocks) if blocks else np.empty(0, np.float32)

    def flush(self):
        if self.finished:
            return np.empty(0, np.float32)
        remaining = len(self.tail) + (FRAME if self.last is not None else 0)
        pad = (-len(self.tail)) % FRAME + FRAME
        result = self.process(np.zeros(pad, np.float32))[:remaining] if remaining else np.empty(0, np.float32)
        self.finished = True
        return result
