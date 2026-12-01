"""Measure a local speech file through VoxDesk and a real virtual-cable reader."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import numpy as np
import soundfile as sf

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
        if not finished.wait(len(raw) / RATE + 5):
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


def measure(args):
    import sounddevice as sd
    devices = {d.index: d for d in engine.devices()}
    out, reader = devices[args.output], devices[args.reader]
    if not out.outputs or not reader.inputs or "WASAPI" not in reader.api.upper():
        raise ValueError("Select a virtual render device and its WASAPI recording endpoint.")
    cfg = engine.EngineConfig(device=args.engine, precision=args.precision, threads=args.threads,
                              chunk_ms=args.chunk_ms, buffer_ms=0, clarity=getattr(args, "clarity", False),
                              denoise=True, noise_model=args.noise_model, short_output_period=True, low_latency_denoise=args.low_latency)
    voice = engine.prepare_reference([args.reference])
    paths = args.speech if isinstance(args.speech, list) else [args.speech]
    utterances = [engine.read_audio(path, RATE) for path in paths]
    if any(not .25 * RATE <= len(utterance) <= 10 * RATE for utterance in utterances):
        raise ValueError("Use a 0.25 to 10 second speech clip.")
    markers = []
    pos = RATE
    for _ in range(args.repeat):
        for path, utterance in zip(paths, utterances):
            markers.append((pos, path, utterance))
            pos += ((len(utterance) + RATE // 2 + PACKET - 1) // PACKET) * PACKET
    raw = np.zeros(pos + RATE, dtype=np.float32)
    for start, _, utterance in markers:
        raw[start:start + len(utterance)] = utterance
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "input.wav"
        sf.write(source, raw, RATE, subtype="FLOAT")
        _, gold = engine.file_separate(source, [args.reference], args.models,
                                       replace(cfg, device="cpu"), output_rate=RATE)
    live = engine.LiveEngine(args.models)
    pipe, _ = live._prepare_pipeline(voice, cfg, live._generation)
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
        if microphone:
            sent_positions, sent_times, diagnostics = feed_microphone_clock(pipe, microphone, out, raw)
        else:
            sent_positions, sent_times, diagnostics = feed_timer(pipe, out, raw)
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
        results.append(dict(clip=path.name, **hit))
    valid = [r["reader_callback_ms"] for r in results if r and r["valid"]]
    silent = sum(r.get("reason") == "silent_reference" for r in results)
    expected = "DmlExecutionProvider" if args.engine == "gpu" else "CPUExecutionProvider"
    return {"output": out.name, "reader": reader.name, "engine_requested": args.engine,
            "input_clock": microphone.name if microphone else "10 ms timer",
            "input_anchor": "callback arrival minus packet duration plus sample offset",
            "precision": cfg.precision, "clarity": cfg.clarity, "low_latency_denoise": cfg.use_low_latency_denoise,
            "threads": cfg.threads, "chunk_ms": cfg.chunk_ms, "provider_match": diagnostics["provider"] == expected,
            "provider": diagnostics["provider"], "diagnostics": diagnostics, "monitor_flags": flags,
            "reader_packet_frames_p50": int(np.median([len(frame) for frame in frames])),
            "reader_rms": float(np.sqrt(np.mean(wave.astype(np.float64) ** 2))),
            "markers": results, "detected": len(valid), "total": len(results), "silent_references": silent,
            "p50_ms": float(np.median(valid)) if valid else None,
            "p95_ms": float(np.percentile(valid, 95)) if valid else None}


def result_code(report, max_p95_ms=None):
    if report["silent_references"] == report["total"]:
        return 2
    diagnostics = report["diagnostics"]
    if (not report["provider_match"] or report["detected"] + report["silent_references"] != report["total"]
            or diagnostics["fault"] or diagnostics["directml_problem"]):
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
    parser.add_argument("--trace-render", action="store_true", help="Match each marker at the render callback and at the receiving endpoint.")
    parser.add_argument("--max-p95-ms", type=float, help="Fail if the measured receiving callback p95 exceeds this limit.")
    args = parser.parse_args()
    if args.list:
        for device in engine.devices():
            print(device.index, device.api, device.name, device.inputs, device.outputs)
        sys.exit(0)
    if None in (args.reference, args.speech, args.output, args.reader) or not 2 <= args.repeat <= 50:
        parser.error("Provide both WAV files, both device indices and 2–50 repetitions.")
    if args.max_p95_ms is not None and not (0 < args.max_p95_ms < float("inf")):
        parser.error("--max-p95-ms must be finite and positive.")
    report = measure(args)
    code = result_code(report, args.max_p95_ms)
    if args.max_p95_ms is not None:
        report.update(max_p95_ms=args.max_p95_ms, latency_target_met=None if code == 2 else code == 0)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(code)
