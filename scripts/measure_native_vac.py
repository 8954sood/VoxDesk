"""Measure the native Fast stream from a WASAPI microphone callback to the VAC Line 1 reader."""
import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import sounddevice as sd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voxdesk.measurements import RATE, detect, probe_signal, trace_marker
from voxdesk import engine, native_vac, vac


def percentiles(values):
    if len(values) == 0:
        return None
    return dict(zip(("p50", "p95", "p99"), np.percentile(values, [50, 95, 99]).tolist()))


def measure(args, directory):
    rows = {d.index: d for d in engine.devices()}
    if args.reader not in vac.endpoints(rows)[1]:
        raise ValueError("Select the WASAPI recording endpoint of VAC Line 1.")
    raw, markers = probe_signal(args.speech, [engine.read_audio(p, RATE) for p in args.speech], args.repeat)
    cfg = native_vac.configuration(directory, rows, args.microphone, args.output, args.reference,
                                   args.engine, args.clarity, args.period, 1)
    cfg["live"].update(samples=len(raw), trace=True, stage_timing=args.stage_timing)
    cfg["stimulus"] = str(directory / "synthetic.f32")
    raw.tofile(cfg["stimulus"])
    file_config = engine.EngineConfig(device="cpu", precision="fp16" if cfg["gpu"] else "int8",
                                      threads=cfg["threads"], chunk_ms=8, buffer_ms=0, clarity=args.clarity,
                                      denoise=True, low_latency_denoise=True, noise_model="low_latency")
    voice = np.fromfile(cfg["reference"], dtype="f")
    _, gold = engine._separate_samples(raw, voice, Path(cfg["chunk"]).parent, file_config, output_rate=RATE)
    frames, ends, times, flags = [], [], [], []

    def receive(block, size, timing, status):
        times.append(time.perf_counter())
        frames.append(block[:, 0].copy())
        ends.append((ends[-1] if ends else -1) + size)
        if status:
            flags.append(str(status))

    with sd.InputStream(device=args.reader, channels=1, samplerate=RATE, dtype="float32",
                        latency="low", blocksize=0, callback=receive, extra_settings=sd.WasapiSettings(auto_convert=True)):
        stats = native_vac.run(directory, cfg)
        time.sleep(.12)
    source = np.asarray(stats["capture"]["events"])
    callbacks = np.asarray(stats["render"]["events"])
    if not args.stage_timing:
        stats["capture"].pop("events")
        stats["render"].pop("events")
        stats.pop("packet_times", None)
        stats.pop("model_times", None)
    playback = (np.fromfile(Path(cfg["result"]).with_suffix(".render.f32"), "f"), callbacks[:, 0], callbacks[:, 1])
    received = (np.concatenate(frames), np.asarray(ends), np.asarray(times))
    results = []
    for start, path, speech in markers:
        length = min(8640, len(speech))
        power = gold[start:start+len(speech):16].astype(float)**2
        pos = start + min(16 * int(np.convolve(power, np.ones(max(1, length//16)), "valid").argmax()), len(speech)-length)
        i = int(np.searchsorted(source[:, 0], pos, side="right")) - 1
        sent = source[i, 1] + (pos - source[i, 0]) / RATE
        template = gold[pos:pos+length]
        hit = detect(*received, template, sent, with_index=True)
        stages = trace_marker(playback, received, template, sent, hit)
        hit.pop("sample_index", None)
        results.append(dict(clip=path.name, input_seconds=pos/RATE, stages=stages, **hit))
    latencies = [r["reader_callback_ms"] for r in results if r["valid"]]
    silent = sum(r.get("reason") == "silent_reference" for r in results)
    errors = [r["wave_error_db"] for r in results if r["valid"]]
    if args.stage_timing:
        packets = np.asarray(stats["packet_times"])
        runs = np.asarray(stats["model_times"])
        if len(packets) != len(runs) or not len(runs):
            raise RuntimeError("Incomplete native stage trace")
        stats["stage_ms"] = {key: percentiles(interval * 1000) for key, interval in (
            ("df3", packets[:,3]-packets[:,2]), ("worker_wait",packets[:,4]-packets[:,3]),
            ("voxlock",runs[:,2]-runs[:,1]), ("synthesis_and_fir",runs[:,3]-runs[:,2]),
            ("queue_publish",packets[:,5]-runs[:,3]))}
    stats.update(wave_error_db=percentiles(errors), worst_wave_error_db=max(errors, default=None),
                 above_error_limit=sum(v > args.max_wave_error_db for v in errors), max_wave_error_db=args.max_wave_error_db)
    stats.update(inference_ms=percentiles(stats["inference_ms"]), receiving_ms=percentiles(latencies),
                 reader_flags=flags, detected=len(latencies), expected=len(results)-silent,
                 silent_references=silent, markers=results)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--speech", type=Path, action="append", required=True)
    for endpoint in ("microphone", "output", "reader"):
        p.add_argument("--"+endpoint, type=int, required=True)
    p.add_argument("--period", type=int, choices=(192, 240), default=240)
    p.add_argument("--max-wave-error-db", type=float, default=-30.)
    p.add_argument("--stage-timing", action="store_true", help="Include per-hop DF3, VoxLock, synthesis and output queue timestamps.")
    p.add_argument("--repeat", type=int, default=8)
    p.add_argument("--engine", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--clarity", action="store_true")
    args = p.parse_args()
    if not np.isfinite(args.max_wave_error_db):
        p.error("The waveform error limit must be finite")
    if not 2 <= args.repeat <= 120:
        p.error("--repeat must be between 2 and 120")
    with tempfile.TemporaryDirectory(prefix="VoxDesk-VAC-probe-") as tmp:
        report = measure(args, Path(tmp))
    print(json.dumps(report, ensure_ascii=False, indent=2, default=lambda v: v.item()))
    raise SystemExit(0 if report["expected"] and report["detected"] == report["expected"]
                     and not report["above_error_limit"] and not report["render"]["stale"]
                     and not report["render"]["underflows"] and not report["reader_flags"] else 1)
