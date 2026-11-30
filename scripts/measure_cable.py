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


def detect(wave, positions, arrivals, template, sent):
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
    return {"reader_callback_ms": round(1000 * lag, 2), "interpolated_ms": round(1000 * sample_lag, 2),
            "correlation": round(corr, 4), "valid": corr >= .85 and lag >= 0}


def measure(args):
    import sounddevice as sd
    devices = {d.index: d for d in engine.devices()}
    out, reader = devices[args.output], devices[args.reader]
    if not out.outputs or not reader.inputs or "WASAPI" not in reader.api.upper():
        raise ValueError("Select a virtual render device and its WASAPI recording endpoint.")
    cfg = engine.EngineConfig(device=args.engine, threads=args.threads, chunk_ms=args.chunk_ms, buffer_ms=0,
                              clarity=False, denoise=True, short_output_period=True)
    voice = engine.prepare_reference([args.reference])
    utterance = engine.read_audio(args.speech, RATE)
    if not .25 * RATE <= len(utterance) <= 10 * RATE:
        raise ValueError("Use a 0.25 to 10 second speech clip.")
    slot = ((len(utterance) + RATE // 2 + PACKET - 1) // PACKET) * PACKET
    raw = np.zeros(2 * RATE + args.repeat * slot, dtype=np.float32)
    starts = [RATE + i * slot for i in range(args.repeat)]
    for start in starts:
        raw[start:start + len(utterance)] = utterance
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "input.wav"
        sf.write(source, raw, RATE, subtype="FLOAT")
        _, gold = engine.file_separate(source, [args.reference], args.models,
                                       replace(cfg, device="cpu"), output_rate=RATE)
    live = engine.LiveEngine(args.models)
    pipe, _ = live._prepare_pipeline(voice, cfg, live._generation)
    frames, arrivals, submitted, flags = [], [], [], []

    def receive(data, count, timing, status):
        arrivals.append(time.perf_counter())
        frames.append(data[:, 0].copy())
        if status:
            flags.append(str(status))

    with sd.InputStream(device=reader.index, channels=1, callback=receive, samplerate=RATE, blocksize=0,
                        dtype="float32", latency="low", extra_settings=sd.WasapiSettings(auto_convert=True)):
        render = pipe.open_output(out)
        try:
            reducer = engine.DeepFilterNet3()
            pipe.worker = threading.Thread(target=pipe.process, args=(reducer,), daemon=True)
            pipe.worker.start()
            render.start()
            pipe.armed = True
            begin = time.perf_counter()
            for pos in range(0, len(raw), PACKET):
                time.sleep(max(0., begin + pos / RATE - time.perf_counter()))
                submitted.append(time.perf_counter())
                pipe.capture(raw[pos:pos + PACKET, None], PACKET,
                             SimpleNamespace(currentTime=1., inputBufferAdcTime=.99), None)
            diagnostics = pipe.diagnostics()
        finally:
            pipe.armed = False
            pipe.close()
            render.close()
    if not frames:
        raise RuntimeError("No audio callbacks arrived from the selected recording device.")
    positions = np.cumsum([len(x) for x in frames]) - 1
    wave = np.concatenate(frames)
    results = []
    for start in starts:
        length = min(8640, len(utterance))
        power = gold[start:start + len(utterance):16].astype(float) ** 2
        offset = 16 * int(np.convolve(power, np.ones(length // 16), "valid").argmax())
        pos = start + min(offset, len(utterance) - length)
        # Anchor to the callback where this sample was captured (10 ms block).
        sent = submitted[pos // PACKET] - PACKET / RATE + (pos % PACKET) / RATE
        results.append(detect(wave, positions, arrivals, gold[pos:pos + length], sent))
    valid = [r["reader_callback_ms"] for r in results if r and r["valid"]]
    silent = sum(r.get("reason") == "silent_reference" for r in results)
    expected = "DmlExecutionProvider" if args.engine == "gpu" else "CPUExecutionProvider"
    return {"output": out.name, "reader": reader.name, "engine_requested": args.engine,
            "threads": cfg.threads, "chunk_ms": cfg.chunk_ms, "provider_match": diagnostics["provider"] == expected,
            "provider": diagnostics["provider"], "diagnostics": diagnostics, "monitor_flags": flags,
            "reader_packet_frames_p50": int(np.median([len(frame) for frame in frames])),
            "reader_rms": float(np.sqrt(np.mean(wave.astype(np.float64) ** 2))),
            "markers": results, "detected": len(valid), "total": len(results), "silent_references": silent,
            "p50_ms": float(np.median(valid)) if valid else None,
            "p95_ms": float(np.percentile(valid, 95)) if valid else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--speech", type=Path)
    parser.add_argument("--output", type=int)
    parser.add_argument("--reader", type=int)
    parser.add_argument("--engine", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--chunk-ms", type=int, choices=[8, 16], default=8)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--repeat", type=int, default=6)
    args = parser.parse_args()
    if args.list:
        for device in engine.devices():
            print(device.index, device.api, device.name, device.inputs, device.outputs)
        sys.exit(0)
    if None in (args.reference, args.speech, args.output, args.reader) or not 2 <= args.repeat <= 50:
        parser.error("Provide both WAV files, both device indices and 2–50 repetitions.")
    report = measure(args)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["silent_references"] == report["total"]:
        sys.exit(2)  # The enrolled voice produced no measurable reference.
    sys.exit(0 if (report["provider_match"] and report["detected"] + report["silent_references"] == report["total"]
                   and not report["diagnostics"]["fault"] and not report["diagnostics"]["directml_problem"]) else 1)
