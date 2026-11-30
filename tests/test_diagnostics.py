import numpy as np
import pytest
from scripts.diagnose_live import correlation_delay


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
