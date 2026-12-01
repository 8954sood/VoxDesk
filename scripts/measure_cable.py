"""Measure a local speech file through VoxDesk and a real virtual-cable reader."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voxdesk import engine

RATE = engine.RATE
PACKET = 480


def detect(wave, positions, arrivals, template, sent, *, with_index=False):
    start = int(np.interp(sent - .025, arrivals, positions))
    end = int(np.interp(sent + .6, arrivals, positions)) + len(template)
    region = wave[start:end]
    if np.linalg.norm(template) < 1e-5:
        return {"valid": False, "reason": "silent_reference"}
    if len(region) < len(template):
        return {"valid": False, "reason": "short_capture"}
    if np.linalg.norm(region) < 1e-5:
        return {"valid": False, "reason": "silent_capture"}
    fft_size = 1 << (len(region) + len(template) - 2).bit_length()
    spectrum = np.fft.rfft(region, fft_size) * np.fft.rfft(template[::-1], fft_size)
    dots = np.fft.irfft(spectrum, fft_size)[len(template) - 1:len(region)]
    energy = np.r_[0., np.cumsum(region.astype(np.float64) ** 2)]
    norms = np.sqrt(np.maximum(energy[len(template):] - energy[:-len(template)], 0))
    # Ignore correlations with the numerical noise floor in silent stretches.
    strengths = np.divide(abs(dots), norms, out=np.zeros_like(dots), where=norms > 1e-5)
    off = int(strengths.argmax())
    match = region[off:off + len(template)]
    corr = abs(float(template @ match)) / max(1e-12, float(np.linalg.norm(template) * np.linalg.norm(match)))
    sample = start + off
    packet = int(np.searchsorted(positions, sample))
    lag = arrivals[packet] - sent
    sample_lag = float(np.interp(sample, positions, arrivals) - sent)
    result = {"reader_callback_ms": round(1000 * lag, 2), "interpolated_ms": round(1000 * sample_lag, 2),
              "correlation": round(corr, 4), "valid": corr >= .85 and lag >= 0}
    # The marker detector tolerates gain and polarity changes. Compare the
    # aligned samples at their original level as a separate fidelity measure.
    ref64 = template.astype(np.float64)
    error_ratio = np.linalg.norm(match - ref64) / np.linalg.norm(ref64)
    result["wave_error_db"] = round(float(20 * np.log10(max(error_ratio, 1e-12))), 2)
    if with_index:
        result["sample_index"] = sample
    return result


def trace_marker(render, capture, template, sent, hit):
    """Measure both stages on the same marker, at the actual render callback."""
    emitted = detect(*render, template, sent, with_index=True)
    result = {"render_vs_file": emitted.get("correlation"), "render_match": emitted["valid"]}
    if "sample_index" not in emitted:
        return result
    start = emitted["sample_index"]
    live = render[0][start:start + len(template)]
    received = detect(*capture, live, sent, with_index=True)
    result["reader_vs_render"] = received.get("correlation")
    result["reader_render_match"] = received["valid"]
    if (hit["valid"] and emitted["valid"] and received["valid"]
            and abs(received["sample_index"] - hit["sample_index"]) <= 1):
        upstream = emitted["reader_callback_ms"]
        downstream = round(hit["reader_callback_ms"] - upstream, 2)
        if downstream >= 0:
            result.update(input_to_render_ms=upstream, render_to_reader_ms=downstream)
    return result


def feed_microphone_clock(pipe, inlet, outlet, raw):
    """Use the real input callback clock, substituting only local test audio."""
    finished = threading.Event()
    capture = pipe.capture
    positions, first_sample_times = [], []
    pos = 0

    def inject(unused_microphone_audio, count, timing, status):
        nonlocal pos
        if not pipe.armed or pos >= len(raw):
            return
        now = time.perf_counter()
        positions.append(pos)
        first_sample_times.append(now - count / RATE)
        block = raw[pos:pos + count]
        pos += len(block)
        if len(block) < count:
            block = np.pad(block, (0, count - len(block)))
        capture(block[:, None], count, timing, status)
        if pos == len(raw) or pipe.fault.is_set():
            finished.set()

    pipe.capture = inject
    try:
        pipe.open(inlet, outlet)
        pipe.armed = True
        deadline = time.perf_counter() + len(raw) / RATE + 5
        while not finished.wait(.24):
            problem = pipe.directml_problem() or pipe.stalled()
            if problem:
                raise RuntimeError(f"Live engine watchdog: {problem}")
            if time.perf_counter() >= deadline:
                raise TimeoutError("Microphone callbacks stopped before the last test sample.")
        if pipe.fault.is_set():
            raise RuntimeError(pipe.reason)
        return positions, first_sample_times, pipe.diagnostics()
    finally:
        pipe.armed = False
        pipe.close()
        pipe.capture = capture


def feed_timer(pipe, out, raw):
    positions, first_sample_times = [], []
    reducer = engine.DeepFilterNet3(pipe.cfg.noise_model, fast_synthesis=pipe.cfg.use_low_latency_denoise)
    try:
        render = pipe.open_output(out)
        pipe.audio_out = render
        pipe.worker = threading.Thread(target=pipe.process, args=(reducer,), daemon=True)
        pipe.worker.start()
        reducer = None  # worker now owns the filter
        render.start()
        pipe.armed = True
        begin = time.perf_counter()
        for pos in range(0, len(raw), PACKET):
            time.sleep(max(0., begin + pos / RATE - time.perf_counter()))
            positions.append(pos)
            first_sample_times.append(time.perf_counter() - PACKET / RATE)
            pipe.capture(raw[pos:pos + PACKET, None], PACKET,
                         SimpleNamespace(currentTime=1., inputBufferAdcTime=.99), None)
        return positions, first_sample_times, pipe.diagnostics()
    finally:
        pipe.armed = False
        pipe.close()
        if reducer is not None:
            reducer.close()


def probe_signal(paths, utterances, repeats):
    if repeats < 2 or len(utterances) != len(paths) or not utterances:
        raise ValueError("Provide speech clips and at least two repetitions.")
    if any(not .25 * RATE <= len(clip) <= 10 * RATE for clip in utterances):
        raise ValueError("Use a 0.25 to 10 second speech clip.")
    strides = [((len(clip) + RATE // 2 + PACKET - 1) // PACKET) * PACKET for clip in utterances]
    frames = 2 * RATE + repeats * sum(strides)
    if frames > 15 * 60 * RATE:
        raise ValueError("Keep the continuous probe within 15 minutes.")
    raw = np.zeros(frames, dtype=np.float32)
    markers = []
    pos = RATE
    for _ in range(repeats):
        for path, clip, stride in zip(paths, utterances, strides):
            markers.append((pos, path, clip))
            raw[pos:pos + len(clip)] = clip
            pos += stride
    return raw, markers


def cpu_reference(raw, voice, args, cfg):
    _, gold = engine._separate_samples(raw, voice, args.models, replace(cfg, device="cpu"), output_rate=RATE)
    return gold


def measure(args):
    if getattr(args, "stage_timing", False):
        if not getattr(args, "trace_render", False) or args.microphone is None:
            raise ValueError("Stage timing needs --trace-render and --microphone.")
        if __package__:
            from .stage_timing import StageTiming
        else:
            from stage_timing import StageTiming
        with StageTiming() as trace:
            return _measure(args, trace)
    return _measure(args)


def _measure(args, stage_trace=None):
    import sounddevice as sd
    devices = {d.index: d for d in engine.devices()}
    out, reader = devices[args.output], devices[args.reader]
    from voxdesk import vac
    if not vac.is_render(out) or args.reader not in vac.endpoints(devices)[1]:
        raise ValueError("Select VAC Line 1 output and its WASAPI recording endpoint.")
    cfg = engine.EngineConfig(device=args.engine, precision=args.precision, threads=args.threads,
                              chunk_ms=args.chunk_ms, buffer_ms=0, clarity=getattr(args, "clarity", False),
                              denoise=True, noise_model=args.noise_model, short_output_period=True, low_latency_denoise=args.low_latency)
    voice = engine.prepare_reference([args.reference])
    paths = args.speech if isinstance(args.speech, list) else [args.speech]
    utterances = [engine.read_audio(path, RATE) for path in paths]
    raw, markers = probe_signal(paths, utterances, args.repeat)
    gold = cpu_reference(raw, voice, args, cfg)
    if len(gold) != len(raw):
        raise ValueError("CPU reference and live stimulus have different lengths.")
    live = engine.LiveEngine(args.models)
    pipe, _ = live._prepare_pipeline(voice, cfg, live._generation)
    if stage_trace is not None:
        stage_trace.instrument(pipe)
    window_seconds = getattr(args, "window_seconds", None)
    checkpoints = []
    inference_intervals = []
    loss_fields = ("input_discarded", "output_discarded", "stale_output_samples", "capture_overflows",
                   "output_underflows", "starved_samples")
    if window_seconds:
        capture = pipe.capture
        window_frames = window_seconds * RATE
        infer = pipe._infer

        def timed_inference(chunk):
            output = infer(chunk)
            index = max(0, pipe.captured_samples - 1) // window_frames
            while len(inference_intervals) <= index:
                inference_intervals.append([])
            inference_intervals[index].extend(pipe.stream.inner.last_inference_ms)
            return output

        pipe._infer = timed_inference

        def capture_with_checkpoints(data, count, timing, status):
            capture(data, count, timing, status)
            if pipe.captured_samples >= (len(checkpoints) + 1) * window_frames:
                checkpoints.append({key: getattr(pipe, key) for key in loss_fields})

        pipe.capture = capture_with_checkpoints
    trace = getattr(args, "trace_render", False)
    render_blocks, render_times = [], []
    if trace:
        playout = pipe.playout

        def trace_playout(data, count, timing, status):
            playout(data, count, timing, status)
            if pipe.armed:
                render_blocks.append(data[:, 0].copy())
                render_times.append(time.perf_counter())

        pipe.playout = trace_playout
    frames, arrivals, flags = [], [], []
    microphone = devices.get(args.microphone) if getattr(args, "microphone", None) is not None else None
    if getattr(args, "microphone", None) is not None and (
            not microphone or not microphone.inputs or "WASAPI" not in microphone.api.upper() or microphone == reader):
        raise ValueError("Select a separate WASAPI microphone for the callback clock.")

    def receive(data, count, timing, status):
        arrivals.append(time.perf_counter())
        frames.append(data[:, 0].copy())
        if status:
            flags.append(str(status))

    with sd.InputStream(device=reader.index, channels=1, callback=receive, samplerate=RATE, blocksize=0,
                        dtype="float32", latency="low", extra_settings=sd.WasapiSettings(auto_convert=True)):
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        if microphone:
            sent_positions, sent_times, diagnostics = feed_microphone_clock(pipe, microphone, out, raw)
        else:
            sent_positions, sent_times, diagnostics = feed_timer(pipe, out, raw)
        cpu_seconds = time.process_time() - cpu_start
        wall_seconds = time.perf_counter() - wall_start
    if not frames:
        raise RuntimeError("No audio callbacks arrived from the selected recording device.")
    positions = np.cumsum([len(x) for x in frames]) - 1
    wave = np.concatenate(frames)
    render = None
    if render_blocks:
        render = (np.concatenate(render_blocks), np.cumsum([len(x) for x in render_blocks]) - 1, render_times)
        render_blocks.clear()
    results = []
    for start, path, utterance in markers:
        length = min(8640, len(utterance))
        power = gold[start:start + len(utterance):16].astype(float) ** 2
        offset = 16 * int(np.convolve(power, np.ones(length // 16), "valid").argmax())
        pos = start + min(offset, len(utterance) - length)
        packet = int(np.searchsorted(sent_positions, pos, side="right") - 1)
        sent = sent_times[packet] + (pos - sent_positions[packet]) / RATE
        template = gold[pos:pos + length]
        hit = detect(wave, positions, arrivals, template, sent, with_index=trace)
        if trace:
            hit["stages"] = (trace_marker(render, (wave, positions, arrivals), template, sent, hit)
                             if render is not None else {"render_match": False, "reason": "no_render_callbacks"})
            hit.pop("sample_index", None)
        if stage_trace is not None:
            hit["source_sample"] = pos
        results.append(dict(clip=path.name, input_seconds=round(pos / RATE, 4), **hit))
    valid = [r["reader_callback_ms"] for r in results if r and r["valid"]]
    silent = sum(r.get("reason") == "silent_reference" for r in results)
    expected = "DmlExecutionProvider" if args.engine == "gpu" else "CPUExecutionProvider"
    window_report = {}
    if window_seconds:
        by_time = latency_windows(results, window_seconds, duration_samples=len(raw))
        final = {key: diagnostics[key] for key in loss_fields}
        if len(checkpoints) < len(by_time):
            checkpoints.append(final)
        else:
            checkpoints[-1] = final
        previous = dict.fromkeys(loss_fields, 0)
        for index, (window, current) in enumerate(zip(by_time, checkpoints)):
            timings = inference_intervals[index] if index < len(inference_intervals) else []
            window["inference_ms"] = ({"count": len(timings), "p50": float(np.median(timings)),
                                       "p95": float(np.percentile(timings, 95))} if timings else None)
            window["losses"] = {key: current[key] - previous[key] for key in loss_fields}
            previous = current
        window_report = {"window_seconds": window_seconds, "latency_windows": by_time}
    if stage_trace is not None:
        window_report["stage_timing"] = stage_trace.report(results, sent_positions, sent_times, len(raw))
    return {**window_report,
            "duration_s": len(raw) / RATE, "output": out.name, "reader": reader.name, "engine_requested": args.engine,
            "input_clock": microphone.name if microphone else "10 ms timer",
            "input_anchor": "callback arrival minus packet duration plus sample offset",
            "precision": cfg.precision, "clarity": cfg.clarity, "low_latency_denoise": cfg.use_low_latency_denoise,
            "threads": cfg.threads, "chunk_ms": cfg.chunk_ms, "provider_match": diagnostics["provider"] == expected,
            "provider": diagnostics["provider"], "diagnostics": diagnostics, "monitor_flags": flags,
            "reader_packet_frames_p50": int(np.median([len(frame) for frame in frames])),
            "reader_rms": float(np.sqrt(np.mean(wave.astype(np.float64) ** 2))),
            "markers": results, "detected": len(valid), "total": len(results), "silent_references": silent,
            "capture_process_cpu_cores": cpu_seconds / wall_seconds,
            **latency_percentiles(valid)}


def latency_percentiles(times):
    if not times:
        return dict(p50_ms=None, p95_ms=None, p99_ms=None, jitter_p95_p50_ms=None)
    median, p95, p99 = map(float, np.percentile(times, [50, 95, 99]))
    return dict(p50_ms=median, p95_ms=p95, p99_ms=p99, jitter_p95_p50_ms=p95-median)


def latency_windows(markers, seconds, *, duration_samples=0):
    """Report each interval with its detection count so missing audio stays visible."""
    if seconds <= 0:
        raise ValueError("Window length must be positive")
    windows = []
    for marker in markers:
        index = int(marker["input_seconds"] // seconds)
        while len(windows) <= index:
            windows.append([])
        windows[index].append(marker)
    count = (duration_samples + seconds * RATE - 1) // (seconds * RATE)
    windows.extend([] for _ in range(len(windows), count))
    result = []
    for index, rows in enumerate(windows):
        times = [row["reader_callback_ms"] for row in rows if row["valid"]]
        result.append(dict(start_s=index * seconds, total=len(rows), detected=len(times),
                           silent_references=sum(row.get("reason") == "silent_reference" for row in rows),
                           **latency_percentiles(times)))
    return result


def result_code(report, max_p95_ms=None, max_wave_error_db=None):
    if report["silent_references"] == report["total"]:
        return 2
    diagnostics = report["diagnostics"]
    if (not report["provider_match"] or report["detected"] + report["silent_references"] != report["total"]
            or diagnostics["fault"] or diagnostics["directml_problem"]):
        return 1
    if report.get("latency_windows") and (
            report.get("monitor_flags") or any(diagnostics.get(key, 0) for key in
            ("input_discarded", "output_discarded", "capture_overflows", "output_underflows"))):
        return 1
    if max_wave_error_db is not None and any(
            not (hit.get("wave_error_db", float("inf")) <= max_wave_error_db)
            for hit in report["markers"] if hit.get("reason") != "silent_reference"):
        return 1
    if max_p95_ms is not None and any(
            window["p95_ms"] is not None and window["p95_ms"] > max_p95_ms
            for window in report.get("latency_windows", [])):
        return 1
    if max_p95_ms is not None and not (report["p95_ms"] is not None and report["p95_ms"] <= max_p95_ms):
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--speech", type=Path, action="append", help="Repeat to interleave several clips.")
    parser.add_argument("--output", type=int)
    parser.add_argument("--reader", type=int)
    parser.add_argument("--microphone", type=int, help="Drive the test with this actual WASAPI mic's callbacks. Only test WAV samples are transmitted.")
    parser.add_argument("--noise-model", choices=["standard", "low_latency"], default="standard")
    parser.add_argument("--engine", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--precision", choices=engine.PRECISIONS, default="int8")
    parser.add_argument("--low-latency", action="store_true", help="Use early VoxLock synthesis with the selected DeepFilterNet3 model.")
    parser.add_argument("--chunk-ms", type=int, choices=[8, 16], default=8)
    parser.add_argument("--clarity", action="store_true", help="Enable the clarity filter in both the live path and file reference.")
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--repeat", type=int, default=6)
    parser.add_argument("--stage-timing", action="store_true", help="Trace Fast GUI processing stages by sample position.")
    parser.add_argument("--trace-render", action="store_true", help="Match each marker at the render callback and at the receiving endpoint.")
    parser.add_argument("--window-seconds", type=int,
                        help="Apply the receiving p95 limit to every interval as well as the entire run.")
    parser.add_argument("--max-p95-ms", type=float, help="Fail if the measured receiving callback p95 exceeds this limit.")
    parser.add_argument("--max-wave-error-db", type=float,
                        help="Maximum RMS error relative to each non-silent file reference at the VAC reader (e.g. -30).")
    args = parser.parse_args()
    if args.list:
        from voxdesk import vac
        rows = {d.index: d for d in engine.devices()}
        _, readers = vac.endpoints(rows)
        for device in rows.values():
            if (vac.is_render(device) or device.index in readers or
                    device.inputs and "WASAPI" in device.api and not engine.VIRTUAL_DEVICE.search(device.name)):
                print(device.index, device.api, device.name, device.inputs, device.outputs)
        sys.exit(0)
    if None in (args.reference, args.speech, args.output, args.reader) or args.repeat < 2:
        parser.error("Provide both WAV files, both device indices and at least two repetitions.")
    if args.max_p95_ms is not None and not (0 < args.max_p95_ms < float("inf")):
        parser.error("--max-p95-ms must be finite and positive.")
    if args.max_wave_error_db is not None and not np.isfinite(args.max_wave_error_db):
        parser.error("--max-wave-error-db must be finite.")
    if args.window_seconds is not None and args.window_seconds <= 0:
        parser.error("--window-seconds must be positive.")
    report = measure(args)
    code = result_code(report, args.max_p95_ms, args.max_wave_error_db)
    if args.max_wave_error_db is not None:
        report["max_wave_error_db"] = args.max_wave_error_db
    if args.max_p95_ms is not None:
        report.update(max_p95_ms=args.max_p95_ms, latency_target_met=None if code == 2 else result_code(report, args.max_p95_ms) == 0)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(code)
