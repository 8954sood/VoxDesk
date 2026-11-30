import numpy as np
import pytest
from scripts.diagnose_live import _LiveTracks, correlation_delay


def test_digital_delay_uses_contiguous_samples_and_clock_origin():
    x = np.random.default_rng(61).normal(0,.1,48000).astype(np.float32)
    y = np.pad(x,(720,0))[:len(x)]
    result = correlation_delay(x,y,offset_ms=-2.)
    assert result['status'] == 'measured'
    assert result['lag_ms'] == pytest.approx(13.)
    assert result['correlation'] > .999


def test_quiet_or_unrelated_audio_never_claims_a_latency_measurement():
    assert correlation_delay(np.zeros(48000),np.zeros(48000))['status'] == 'insufficient signal'
    rng = np.random.default_rng(614)
    result = correlation_delay(rng.normal(0,.1,48000),rng.normal(0,.1,48000))
    assert result['status'] == 'weak correlation'
    assert 'lag_ms' not in result


def test_live_tracks_align_independent_start_times_and_bound_recording():
    x = np.random.default_rng(42).normal(0, .1, 96000).astype('f')
    t = _LiveTracks(1)
    # Cable capture begins 5 ms later. Signal is delayed by 20 ms.
    t.write('raw', x, 1.)
    t.write('proc', x, 1.)
    t.write('cable', np.pad(x, (720, 0)), 1.005)
    t.write('cable', x, 2.005)
    assert t.used == dict(raw=48000, proc=48000, cable=48000)
    for row in t.delays().values():
        assert row['correlation'] > .999
        assert row['lag_ms'] == pytest.approx(20.)
