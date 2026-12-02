import numpy as np
import pytest

from voxdesk.measurements import RATE, detect, trace_marker, probe_signal


def test_unmapped_word_interval_reports_late_hop_even_without_a_detected_marker():
    from scripts.measure_native_vac import render_gaps

    spans = np.array([(240, 0, 408), (720, 408, 120), (960, 600, 60)])
    packets = np.array([(408, 0, 0, 0, 0, .990), (792, 0, 0, 0, 0, 1.00011)])
    callbacks = np.array([(479, .995), (719, 1.), (959, 1.005), (1199, 1.010)])
    result = render_gaps(spans, packets, callbacks, [(300, "word", np.zeros(400))], 62)
    assert result["word_gap_frames"] == result["longest_word_gap_frames"] == 72
    late, crossed_discard = result["events"]
    assert late["word"] == 0 and late["next_publish_after_request_ms"] == pytest.approx(.11)
    assert crossed_discard["word"] is None and not crossed_discard["continuous_model_pcm"]
    assert result["ambiguous_word_gaps"] == 1
    assert render_gaps(spans[:1], packets, callbacks, [], 62)["events"] == []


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


@pytest.mark.parametrize("gain,passes", [(1., True), (.5, False), (-1., False)])
def test_wave_error_at_actual_gain_and_polarity(gain, passes):
    ref = np.random.default_rng(13).normal(0, .1, 1200).astype(np.float32)
    wave = np.zeros(RATE, np.float32)
    wave[5000:6200] = gain * ref
    ends = np.arange(479, RATE, 480)
    hit = detect(wave, ends, (ends + 1) / RATE, ref, .1)
    assert hit["valid"]
    assert (hit['wave_error_db'] <= -30.) == passes


def test_continuous_probe_preserves_spacing_and_bounds_generated_audio():

    clip = np.ones(12001, np.float32)
    raw, markers = probe_signal(["a"], [clip], 2)
    assert [pos for pos, _, _ in markers] == [48000, 84480]
    for pos, _, _ in markers:
        np.testing.assert_array_equal(raw[pos:pos+len(clip)], clip)
        assert not raw[pos+len(clip):pos+36480].any()
    with pytest.raises(ValueError, match="15 minutes"):
        probe_signal(["a"], [clip], 1_000_000)


def test_capture_timestamp_age_keeps_callback_and_device_clocks_separate():
    from scripts.measure_native_vac import capture_clocks
    capture = dict(frames=1500, events=[(0,10.),(480,10.010),(960,10.020),(1440,10.030)],
                   device_qpc=[9.991,None,11.,10.040], last_packet_frames=480)
    device = capture_clocks(capture)
    assert capture["valid_device_timestamps"] == 2
    assert capture["packet_frames"]["p50"] == 480
    assert capture["device_first_frame_to_arrival_ms"]["p50"] == pytest.approx(9.5)
    assert np.isnan(device[1:3]).all()


def test_queue_timing_tracks_rendered_samples_across_padding_and_discarded_audio():
    from scripts.measure_native_vac import render_queue_timing
    spans = np.array([(5, 0, 3), (10, 3, 5), (15, 12, 2)])
    packets = np.array([(8, 0, 0, 0, 0, .998), (16, 0, 0, 0, 0, 1.012)])
    callbacks = np.array([(4, 1.), (9, 1.005), (14, 1.010), (19, 1.015)])
    for gap in [0, 8, 9, 17]:
        assert render_queue_timing(gap, spans, packets, callbacks) is None
    timing = render_queue_timing(12, spans, packets, callbacks)
    assert timing == pytest.approx(dict(next_callback_ms=2., later_callbacks_ms=10.,
                                        publish_to_render_ms=12., offset_in_hop=5))
    assert render_queue_timing(15, spans, packets, callbacks)["offset_in_hop"] == 4
