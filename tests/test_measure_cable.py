import numpy as np
import pytest

from scripts.measure_cable import RATE, detect, feed_microphone_clock, result_code, trace_marker


def test_stage_timing_uses_the_callback_containing_the_same_sample():
    rng = np.random.default_rng(59)
    template = rng.normal(size=1200).astype("float32")
    wave = np.zeros(RATE, np.float32)
    wave[5000:6200] = template
    render_ends = np.arange(95, RATE, 96)
    reader_ends = np.arange(479, RATE, 480)
    # Callback time is shared by all samples in its packet, even if the
    # best match begins partway through that packet.
    render = (wave, render_ends, 2 + (render_ends + 1) / RATE)
    reader = (wave, reader_ends, 2.040 + (reader_ends + 1) / RATE)
    sent = 2.05
    hit = detect(*reader, template, sent, with_index=True)
    stages = trace_marker(render, reader, template, sent, hit)
    assert stages["render_match"] and stages["reader_render_match"]
    assert stages["input_to_render_ms"] == pytest.approx(56.)
    assert stages["render_to_reader_ms"] == pytest.approx(44.)
    assert hit["reader_callback_ms"] == pytest.approx(100.)

    silent_reader = (np.zeros_like(wave), *reader[1:])
    missing = detect(*silent_reader, template, sent, with_index=True)
    stages = trace_marker(render, silent_reader, template, sent, missing)
    assert stages["render_match"] and not stages["reader_render_match"]
    assert "render_to_reader_ms" not in stages
    silent = trace_marker(render, reader, np.zeros_like(template), sent, {"valid": False})
    assert not silent["render_match"] and "input_to_render_ms" not in silent


@pytest.mark.parametrize(("changes", "limit", "expected"), [
    ({}, 90., 0),
    ({"p95_ms": 90.1}, 90., 1),
    ({"p95_ms": 90.1}, None, 0),
    ({"detected": 11, "p95_ms": 82.}, 90., 1),
    ({"provider_match": False}, 90., 1),
    ({"detected": 11, "silent_references": 1}, 90., 0),
    ({"detected": 0, "silent_references": 12, "p95_ms": None}, 90., 2),
])
def test_latency_target_checks_all_measurable_markers_and_requested_engine(changes, limit, expected):
    report = dict(total=12, detected=12, silent_references=0, provider_match=True, p95_ms=90.,
                  diagnostics=dict(fault="", directml_problem=""))
    assert result_code({**report, **changes}, limit) == expected


def test_marker_reports_the_packet_arrival_and_the_sample_time():
    rng = np.random.default_rng(123)
    template = rng.normal(size=2400).astype("float32")
    wave = np.zeros(RATE, "float32")
    offset = RATE // 4
    wave[offset:offset + len(template)] = template
    positions = np.arange(479, RATE, 480)
    arrivals = 1 + (positions + 1) / RATE
    hit = detect(wave, positions, arrivals, template, 1.15)
    assert hit["valid"]
    assert hit["reader_callback_ms"] == pytest.approx(110)
    assert hit["interpolated_ms"] == pytest.approx(100, abs=.03)
    assert hit["correlation"] == pytest.approx(1)


def test_silent_reference_is_inconclusive():
    wave = np.zeros(RATE, dtype="float32")
    positions = np.arange(479, RATE, 480)
    assert detect(wave, positions, positions / RATE, wave[:2400], .1)["reason"] == "silent_reference"
    assert detect(wave, positions, positions / RATE, np.ones(2400), .1)["reason"] == "silent_capture"


def test_real_callback_clock_injects_only_test_samples_and_handles_short_tail():
    import threading
    from unittest.mock import Mock

    pipe = Mock()
    pipe.armed = False
    pipe.fault = threading.Event()
    capture = pipe.capture
    counts = [37, 23, 96]
    signal = np.linspace(0., .2, 123, dtype=np.float32)

    def start(inlet, outlet):
        def input_callbacks():
            import time
            while not pipe.armed:
                time.sleep(.001)
            for count in counts:
                pipe.capture(np.full((count, 1), .99), count, None, None)
        worker = threading.Thread(target=input_callbacks, daemon=True)
        worker.start()

    pipe.open.side_effect = start
    offsets, stamps, _ = feed_microphone_clock(pipe, 1, 2, signal)
    assert offsets == [0, 37, 60] and len(stamps) == 3
    samples = np.concatenate([call.args[0][:, 0] for call in capture.call_args_list])
    np.testing.assert_array_equal(samples, np.pad(signal, (0, sum(counts) - len(signal))))
    assert not pipe.armed and pipe.capture is capture
    pipe.close.assert_called_once()

@pytest.mark.parametrize("gain,passes", [(1., True), (.5, False), (-1., False)])
def test_wave_error_at_actual_gain_and_polarity(gain, passes):
    ref = np.random.default_rng(13).normal(0, .1, 1200).astype(np.float32)
    wave = np.zeros(RATE, np.float32)
    wave[5000:6200] = gain * ref
    ends = np.arange(479, RATE, 480)
    hit = detect(wave, ends, (ends + 1) / RATE, ref, .1)
    assert hit["valid"]
    report = dict(detected=1, total=1, silent_references=0, provider_match=True,
                  diagnostics=dict(fault="", directml_problem=""), markers=[hit])
    assert (result_code(report, max_wave_error_db=-30) == 0) == passes

def test_sustained_target_rejects_one_slow_interval():
    from scripts.measure_cable import latency_windows

    markers = [dict(input_seconds=1, valid=True, reader_callback_ms=47.) for _ in range(30)]
    markers.extend([dict(input_seconds=62, valid=True, reader_callback_ms=62.),
                    dict(input_seconds=121, valid=False, reason="silent_reference")])
    windows = latency_windows(markers, 60)
    assert [w["p95_ms"] for w in windows] == [47., 62., None]
    assert windows[2]["silent_references"] == 1
    report = dict(detected=31, total=32, silent_references=1, provider_match=True,
                  diagnostics=dict(fault="", directml_problem=""), p95_ms=47., latency_windows=windows)
    assert result_code(report, 55.) == 1
    assert result_code(report, 63.) == 0
    assert result_code(dict(report, monitor_flags=["input overflow"]), 63.) == 1
    report["diagnostics"]["output_underflows"] = 1
    assert result_code(report, 63.) == 1


def test_last_interval_keeps_losses_even_without_a_speech_marker():
    from scripts.measure_cable import latency_windows

    windows = latency_windows([dict(input_seconds=59.5, valid=True, reader_callback_ms=49.)],
                              60, duration_samples=61 * RATE)
    assert len(windows) == 2
    assert windows[1]["total"] == 0
    assert windows[1]["p95_ms"] is None


def test_microphone_measurement_stops_if_live_directml_watchdog_fires():
    from unittest.mock import Mock

    pipe = Mock()
    pipe.directml_problem.return_value = "inference stalled"
    capture = pipe.capture
    with pytest.raises(RuntimeError, match="inference stalled"):
        feed_microphone_clock(pipe, 1, 2, np.zeros(480, np.float32))
    pipe.close.assert_called_once()
    assert pipe.capture is capture and not pipe.armed

def test_continuous_probe_preserves_spacing_and_bounds_generated_audio():
    from scripts.measure_cable import probe_signal

    clip = np.ones(12001, np.float32)
    raw, markers = probe_signal(["a"], [clip], 2)
    assert [pos for pos, _, _ in markers] == [48000, 84480]
    for pos, _, _ in markers:
        np.testing.assert_array_equal(raw[pos:pos+len(clip)], clip)
        assert not raw[pos+len(clip):pos+36480].any()
    with pytest.raises(ValueError, match="15 minutes"):
        probe_signal(["a"], [clip], 1_000_000)
