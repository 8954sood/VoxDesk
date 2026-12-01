"""Bounded, sample-aligned building blocks with no look-ahead beyond the model."""
from __future__ import annotations
from collections import deque
import time
import math
import numpy as np

RATE = 48000
MODEL_RATE = 16000
FIR_TAPS = 63

# A 31-sample (0.65 ms) group delay in either direction. Cutoff 7 kHz.
_ix = np.arange(FIR_TAPS, dtype=np.float64) - (FIR_TAPS - 1) / 2
_FIR = (2 * 7000 / RATE * np.sinc(2 * 7000 / RATE * _ix) * np.kaiser(FIR_TAPS, 7))
_FIR = (_FIR / _FIR.sum()).astype(np.float32)


# A/B clip 05: same symmetric Kaiser-windowed low-pass in both directions.
# Nyquist of the separator remains 8 kHz. No mic bypass or synthesized highs.
_WIDE_TAPS = 161
_WIDE_CUTOFF = 7350
_wix = np.arange(_WIDE_TAPS, dtype=np.float64) - (_WIDE_TAPS - 1) / 2
_WIDE_FIR = (2 * _WIDE_CUTOFF / RATE * np.sinc(2 * _WIDE_CUTOFF / RATE * _wix)
             * np.kaiser(_WIDE_TAPS, 7))
_WIDE_FIR = (_WIDE_FIR / _WIDE_FIR.sum()).astype(np.float32)
for _kernel in (_FIR, _WIDE_FIR):
    _kernel.setflags(write=False)


class Resample3:
    """Fixed 48k <-> 16k windowed-sinc resampler; invariant to arbitrary blocks."""
    def __init__(self, up: bool, *, clarity: bool = False):
        self.up = up
        self.fir = _WIDE_FIR if clarity else _FIR
        self.delay = (len(self.fir) - 1) // 2  # measured at 48 kHz
        self.history = np.zeros(len(self.fir) - 1, np.float32)
        self.phase = 0

    def process(self, data):
        x = np.asarray(data, dtype=np.float32).reshape(-1)
        if not len(x):
            return x
        if self.up:
            z = np.zeros(len(x) * 3, np.float32)
            z[::3] = x * 3.0
            x = z
        padded = np.concatenate((self.history, x))
        y = np.convolve(padded, self.fir, mode='valid')
        self.history[:] = padded[-len(self.history):]
        if self.up:
            return y
        offset = (-self.phase) % 3
        self.phase = (self.phase + len(x)) % 3
        return y[offset::3]


class SampleBlocks:
    """Bounded queue of already separated samples carrying input ADC time."""
    def __init__(self, capacity):
        self.capacity = capacity
        self._blocks = deque()
        self.size = 0

    def clear(self):
        self._blocks.clear()
        self.size = 0

    def append(self, x, capture_time, ready_time=None):
        if not len(x):
            return 0
        self._blocks.append((x, capture_time, ready_time))
        self.size += len(x)
        return self.discard(max(0, self.size - self.capacity))

    def discard(self, n):
        before = self.size
        n = min(n, self.size)
        while n:
            x, stamp, ready = self._blocks.popleft()
            k = min(n, len(x))
            self.size -= k
            n -= k
            if k < len(x):
                self._blocks.appendleft((x[k:], stamp + k / RATE, ready))
        return before - self.size

    def oldest(self):
        return self._blocks[0][1] if self._blocks else None

    def oldest_ready(self):
        return self._blocks[0][2] if self._blocks else None

    def read(self, out, n):
        k = 0
        while k < n and self._blocks:
            x, stamp, ready = self._blocks.popleft()
            l = min(n - k, len(x))
            out[k:k+l] = x[:l]
            self.size -= l
            k += l
            if l < len(x):
                self._blocks.appendleft((x[l:], stamp + l / RATE, ready))
        return k


class MicTest:
    """Two preallocated buffers indexed by capture time, safe to copy after detaching."""
    def __init__(self, seconds):
        if not isinstance(seconds, (int,float)) or not 1 <= seconds <= 20:
            raise ValueError("테스트 길이는 1~20초여야 합니다.")
        self.t0 = time.perf_counter()
        self.raw = np.zeros(int(seconds * RATE), np.float32)
        self.proc = np.zeros_like(self.raw)
        self.raw_end = self.proc_end = 0

    def write(self, kind, samples, t):
        dest = self.raw if kind == 'raw' else self.proc
        start = round((t - self.t0) * RATE)
        a, b = max(0, start), min(len(dest), start + len(samples))
        if b > a:
            dest[a:b] = samples[a-start:b-start]
            if kind == 'raw':
                self.raw_end = max(self.raw_end, b)
            else:
                self.proc_end = max(self.proc_end, b)

    def arrays(self):
        n = max(self.raw_end, self.proc_end)
        return self.raw[:n].copy(), self.proc[:n].copy()


class ResidualReducer:
    """Light, zero-lookahead downward expansion of low residuals, not a speaker gate."""
    def __init__(self):
        self.gain = 1.0

    def process(self, x):
        if not len(x):
            return x
        rms = float(np.sqrt(np.mean(x * x)))
        # At/below -60 dBFS taper to -9 dB; >= -48 dBFS left alone.
        desired = 0.355 + .645 * np.clip((rms - .001) / .003, 0., 1.)
        smoothing = .75 if desired > self.gain else .24
        end = self.gain + smoothing * (desired - self.gain)
        out = x * np.linspace(self.gain, end, len(x), dtype=np.float32)
        self.gain = end
        return out


def meter_energy(samples):
    energy = float(np.dot(samples, samples))
    db = 10 * math.log10(energy / max(len(samples), 1) + 1e-12)
    return max(-90.0, db), energy


def meter_db(samples):
    return meter_energy(samples)[0]
