"""Compare VoxDesk-compatible DeepFilterNet libraries with the same local audio and weights."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voxdesk.deepfilter import DELAYS, HOP, synthesis_advance
from voxdesk.engine import RATE, read_audio
from voxdesk.model_store import DeepFilterStore
from voxdesk.settings import data_dir


def run_frames(path, weights, variant, audio):
    lib = ct.CDLL(str(path.resolve()))
    create = lib.vox_df3_create_stream
    create.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_size_t, ct.c_size_t]
    create.restype = ct.c_void_p
    frame = lib.vox_df3_frame
    frame.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
    frame.restype = ct.c_bool
    free = lib.vox_df3_free
    free.argtypes = [ct.c_void_p]
    free.restype = None
    output = np.empty_like(audio)
    elapsed = np.empty(len(audio), np.float64)
    state = create(weights, len(weights), DELAYS[variant], synthesis_advance(variant, True))
    if not state:
        raise RuntimeError(f"Cannot initialize {variant} with {path}")
    try:
        for i, (src, dst) in enumerate(zip(audio, output)):
            source, target = src.ctypes.data, dst.ctypes.data
            start = time.perf_counter_ns()
            ok = frame(state, source, target)
            elapsed[i] = (time.perf_counter_ns() - start) / 1e6
            if not ok:
                raise RuntimeError(f"{path} failed at frame {i}")
    finally:
        free(state)
    if not np.isfinite(output).all():
        raise ValueError(f"Non-finite output from {path}")
    return output, np.percentile(elapsed[10:], [50, 95, 99]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, action="append", required=True,
                        help="Local audio to concatenate at 48 kHz and repeat to the requested frame count")
    parser.add_argument("--frames", type=int, default=1400, help="Number of 10 ms frames per model")
    parser.add_argument("libraries", type=Path, nargs="+", help="First library supplies the reference waveform")
    args = parser.parse_args()
    if args.frames <= 10:
        parser.error("At least 11 frames are required to exclude 10 warmup frames from timings")
    source = np.concatenate([read_audio(path, RATE) for path in args.audio])
    if not len(source):
        parser.error("Input must contain audio samples")
    audio = np.ascontiguousarray(np.resize(source, HOP * args.frames), dtype=np.float32).reshape(-1, HOP)
    store = DeepFilterStore(data_dir())
    results = {}
    for variant in DELAYS:
        weights = store.weights(variant)
        baseline = None
        rows = []
        for path in args.libraries:
            wave, timing = run_frames(path, weights, variant, audio)
            if baseline is None:
                baseline = wave
            diff = wave - baseline
            norm = float(np.linalg.norm(baseline))
            rows.append(dict(library=str(path), ms=timing, max_abs_error=float(np.max(np.abs(diff))),
                             rms_relative=float(np.linalg.norm(diff)) / norm if norm else None))
        results[variant] = rows
    print(json.dumps(dict(frames=len(audio), input_sha256=hashlib.sha256(audio).hexdigest(),
                          percentiles=[50, 95, 99], results=results), indent=2))


if __name__ == "__main__":
    main()
