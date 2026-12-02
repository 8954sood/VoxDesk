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


def capture_clocks(capture):
    events = np.asarray(capture["events"])
    device = np.asarray(capture["device_qpc"], dtype=float)
    # A finite probe can finish partway through the final hardware packet.
    counts = np.append(np.diff(events[:, 0]), capture["last_packet_frames"])
    arrived = events[:, 1] + counts / RATE
    age = (arrived - device) * 1000
    # Drivers can mark individual timestamps invalid, or supply an unrelated clock.
    valid = np.isfinite(age) & (age >= 0) & (age < 1000)
    capture["valid_device_timestamps"] = int(valid.sum())
    capture["device_first_frame_to_arrival_ms"] = percentiles(age[valid])
    capture["packet_frames"] = percentiles(counts)
    return np.where(valid, device, np.nan)


def render_queue_timing(sample, spans, packets, callbacks):
    """Follow the rendered sample back to its model hop, across gaps and partial callbacks."""
    index = np.searchsorted(spans[:, 0], sample, side="right") - 1
    if index < 0:
        return None
    start, generated, length = spans[index]
    if sample >= start + length:
        return None
    generated += sample - start
    hop = np.searchsorted(packets[:, 0], generated, side="right")
    callback = np.searchsorted(callbacks[:, 0], sample)
    if hop == len(packets) or callback == len(callbacks):
        return None
    published = packets[hop, 5]
    served = callbacks[callback, 1]
    # A producer can publish after callback entry and still be consumed by that callback.
    eligible = min(callback, np.searchsorted(callbacks[:, 1], published))
    opportunity = callbacks[eligible, 1]
    first_wait = max(0., opportunity - published) * 1000
    later = (served - opportunity) * 1000
    return dict(next_callback_ms=first_wait, later_callbacks_ms=later,
                publish_to_render_ms=first_wait + later,
                offset_in_hop=int(generated - (packets[hop - 1, 0] if hop else 0)))


def measure(args, directory):
    rows = {d.index: d for d in engine.devices()}
    if args.reader not in vac.endpoints(rows)[1]:
        raise ValueError("Select the WASAPI recording endpoint of VAC Line 1.")
    raw, markers = probe_signal(args.speech, [engine.read_audio(p, RATE) for p in args.speech], args.repeat)
    cfg = native_vac.configuration(directory, rows, args.microphone, args.output, args.reference,
                                   args.engine, args.clarity, args.period, 1)
    if args.threads is not None:
        cfg["threads"] = args.threads
    cfg["live"].update(samples=len(raw), buffer_ms=args.buffer_ms, fixed_buffer=args.fixed_buffer,
                       chunk_ms=8, trace=True, stage_timing=args.stage_timing)
    cfg["live"]["capture_period"] = args.capture_period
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
    device = capture_clocks(stats["capture"])
    if not args.stage_timing:
        stats["capture"].pop("events")
        stats["capture"].pop("device_qpc")
        stats["render"].pop("events")
        stats.pop("packet_times", None)
        stats.pop("model_times", None)
    playback = (np.fromfile(Path(cfg["result"]).with_suffix(".render.f32"), "f"), callbacks[:, 0], callbacks[:, 1])
    received = (np.concatenate(frames), np.asarray(ends), np.asarray(times))
    results = []
    if args.stage_timing:
        spans = np.asarray(stats["render"]["spans"], dtype=np.int64).reshape(-1, 3)
        packets = np.asarray(stats["packet_times"])
        runs = np.asarray(stats["model_times"])
        if len(packets) != len(runs) or not len(runs):
            raise RuntimeError("Incomplete native stage trace")
    for start, path, speech in markers:
        length = min(8640, len(speech))
        power = gold[start:start+len(speech):16].astype(float)**2
        pos = start + min(16 * int(np.convolve(power, np.ones(max(1, length//16)), "valid").argmax()), len(speech)-length)
        i = int(np.searchsorted(source[:, 0], pos, side="right")) - 1
        sent = source[i, 1] + (pos - source[i, 0]) / RATE
        template = gold[pos:pos+length]
        hit = detect(*received, template, sent, with_index=True)
        if hit["valid"] and np.isfinite(device[i]):
            hit["device_qpc_to_reader_ms"] = hit["reader_callback_ms"] + (source[i, 1] - device[i]) * 1000
        stages = trace_marker(playback, received, template, sent, hit)
        if args.stage_timing and "render_sample" in stages:
            queue = render_queue_timing(stages["render_sample"], spans, packets, callbacks)
            if queue is not None:
                stages["queue"] = queue
        hit.pop("sample_index", None)
        results.append(dict(clip=path.name, input_seconds=pos/RATE, stages=stages, **hit))
    latencies = [r["reader_callback_ms"] for r in results if r["valid"]]
    silent = sum(r.get("reason") == "silent_reference" for r in results)
    errors = [r["wave_error_db"] for r in results if r["valid"]]
    if args.stage_timing:
        queues = [r["stages"]["queue"] for r in results if "queue" in r["stages"]]
        stats["render_queue"] = {"matched": len(queues)}
        if queues:
            for key in ("next_callback_ms", "later_callbacks_ms", "publish_to_render_ms", "offset_in_hop"):
                values = [q[key] for q in queues]
                stats["render_queue"][key] = dict(mean=float(np.mean(values)), **percentiles(values))
        stats["stage_ms"] = {key: percentiles(interval * 1000) for key, interval in (
            ("df3", packets[:,3]-packets[:,2]), ("worker_wait",packets[:,4]-packets[:,3]),
            ("voxlock",runs[:,2]-runs[:,1]), ("synthesis_and_fir",runs[:,3]-runs[:,2]),
            ("queue_publish",packets[:,5]-runs[:,3]))}
    stats["threads"] = cfg["threads"]
    stats["buffer_ms"] = args.buffer_ms
    stats["fixed_buffer"] = args.fixed_buffer
    stats.update(wave_error_db=percentiles(errors), worst_wave_error_db=max(errors, default=None),
                 above_error_limit=sum(v > args.max_wave_error_db for v in errors), max_wave_error_db=args.max_wave_error_db)
    stats["device_qpc_to_reader_ms"] = percentiles([r["device_qpc_to_reader_ms"] for r in results
                                                   if "device_qpc_to_reader_ms" in r])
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
    p.add_argument("--fixed-buffer", action="store_true", help="Start with the full reserve for fixed vs adaptive comparisons.")
    p.add_argument("--threads", type=int, choices=range(1, 9), help="ORT inference threads (defaults to the selected engine setting).")
    p.add_argument("--buffer-ms", type=int, choices=range(61), default=0)
    p.add_argument("--capture-period", type=int, default=0, help="Microphone period in frames (0 uses the driver minimum).")
    p.add_argument("--period", type=int, choices=(192, 240), default=240)
    p.add_argument("--max-wave-error-db", type=float, default=-30.)
    p.add_argument("--stage-timing", action="store_true", help="Include per-hop DF3, VoxLock, synthesis and output queue timestamps.")
    p.add_argument("--repeat", type=int, default=8)
    p.add_argument("--engine", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--clarity", action="store_true")
    args = p.parse_args()
    if not 0 <= args.capture_period <= 480:
        p.error("Capture period must be 0 to 480 frames")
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
