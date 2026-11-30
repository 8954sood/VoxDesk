import numpy as np
import pytest

from scripts.measure_cable import RATE, detect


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
