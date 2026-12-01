"""Portable model rates and the validated 48 kHz polyphase filter coefficients."""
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


def fir_coefficients(clarity):
    return _WIDE_FIR if clarity else _FIR
