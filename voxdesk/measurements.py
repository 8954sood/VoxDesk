"""Waveform comparison for local VAC measurements."""
import numpy as np

RATE = 48000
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
            result.update(input_to_render_ms=upstream, render_to_reader_ms=downstream, render_sample=start)
    return result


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
