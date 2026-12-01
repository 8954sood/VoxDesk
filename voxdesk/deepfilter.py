"""Stateful 48 kHz DeepFilterNet3 front end for file and live audio."""
import ctypes as ct
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from .model_store import DeepFilterStore
from .settings import data_dir

HOP = 480
DELAY = 1440
DELAYS = {"standard": DELAY, "low_latency": 480}
# Fast synthesis uses the already enhanced half-window only with the low-latency model.
FAST_ADVANCE = 264


def synthesis_advance(variant, fast_synthesis):
    return FAST_ADVANCE if fast_synthesis and variant == "low_latency" else 0


_EMPTY = np.frombuffer(b"", dtype=np.float32)


@lru_cache(maxsize=1)
def library():
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    lib = ct.CDLL(str(Path(__file__).with_name("vox_df3" + suffix)))
    lib.vox_df3_create_stream.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_size_t, ct.c_size_t]
    lib.vox_df3_create_stream.restype = ct.c_void_p
    for name, args, result in (
        ("vox_df3_frame", [ct.c_void_p, ct.c_void_p, ct.c_void_p], ct.c_bool),
        ("vox_df3_reset", [ct.c_void_p], ct.c_bool),
        ("vox_df3_free", [ct.c_void_p], None),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


class DeepFilterNet3:
    def __init__(self, variant="standard", *, fast_synthesis=False):
        advance = synthesis_advance(variant, fast_synthesis)
        self.delay = DELAYS[variant] - advance
        blob = DeepFilterStore(data_dir()).weights(variant)
        self.lib = library()
        self.state = self.lib.vox_df3_create_stream(blob, len(blob), DELAYS[variant], advance)
        if not self.state:
            raise RuntimeError("DeepFilterNet3 모델을 초기화하지 못했습니다.")
        self._partial = np.empty(HOP, np.float32)
        self._clear()

    def _clear(self):
        self._filled = 0
        self.skip = self.delay
        self.pending_samples = 0
        self.finished = False

    def reset(self):
        if not self.lib.vox_df3_reset(self.state):
            raise RuntimeError("DeepFilterNet3 상태 초기화 실패")
        self._clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.state:
            self.lib.vox_df3_free(self.state)
            self.state = None

    def process(self, samples):
        if self.finished or not self.state:
            raise RuntimeError("DeepFilterNet3 stream is closed")
        x = np.ascontiguousarray(samples, dtype=np.float32)
        self.pending_samples += len(x)
        end = (self._filled + len(x)) // HOP * HOP
        if not end:
            self._partial[self._filled:self._filled + len(x)] = x
            self._filled += len(x)
            return _EMPTY
        out = np.empty(end, np.float32)
        dest = out.ctypes.data
        read = written = 0
        if self._filled:
            read = HOP - self._filled
            self._partial[self._filled:] = x[:read]
            if not self.lib.vox_df3_frame(self.state, self._partial.ctypes.data, dest):
                raise RuntimeError("DeepFilterNet3 프레임 처리 실패")
            written = HOP
        # Both float32 arrays remain alive until all synchronous native calls return.
        source = x.ctypes.data + read * x.itemsize
        for position in range(written, end, HOP):
            if not self.lib.vox_df3_frame(self.state, source, dest + position * out.itemsize):
                raise RuntimeError("DeepFilterNet3 프레임 처리 실패")
            source += HOP * x.itemsize
        read += end - written
        self._filled = len(x) - read
        if self._filled:
            self._partial[:self._filled] = x[read:]
        skip = min(self.skip, end)
        self.skip -= skip
        out = out[skip:]
        self.pending_samples -= len(out)
        return out

    def flush(self):
        if self.finished:
            return np.empty(0, np.float32)
        remaining = self.pending_samples
        padding = ((self.delay + HOP - 1) // HOP) * HOP + (-self._filled % HOP)
        final = self.process(np.zeros(padding, np.float32))[:remaining]
        self.finished = True
        self.pending_samples = 0
        return final
