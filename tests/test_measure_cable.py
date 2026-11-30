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
