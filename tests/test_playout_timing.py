"""Real STFT/fixed-batch buffering, inference completion and 10 ms callbacks."""
from dataclasses import replace
import os
from types import SimpleNamespace
import numpy as np
import pytest
from voxdesk import engine
from voxdesk.diagnostics import simulate_pipeline
from voxdesk.voxlock_core import Stream, VoxLock, NFFT, HOP


class FixedModel:
    provider = 'DmlExecutionProvider'
    fixed_frames = 4
    state = (1,)

    def __init__(self, silent=False, invalid=False, frames=4):
        self.fixed_frames = frames
        self.enroll = SimpleNamespace(run=lambda *args: (0,0,0))
        def run(_, feed):
            assert feed['wav'].shape == (1, NFFT + (frames-1)*HOP)
            value = np.nan if invalid else (0. if silent else .01)
            return np.full((1,frames,NFFT),value,np.float32), feed['h'], feed['c']
        self.chunk = SimpleNamespace(run=run)

    def stream(self, ref):
        return Stream(self, ref)


REF = np.full(48000,.1,np.float32)
RAW = np.full(96000,.1,np.float32)
CFG = replace(engine.PRESETS['balanced'],device='gpu')


@pytest.mark.parametrize('silent', [False, True])
@pytest.mark.parametrize('dac_ms', [0.,5.])
def test_in_budget_fixed_inference_does_not_starve_playout(silent, dac_ms):
    r = simulate_pipeline(FixedModel(silent), REF, CFG, RAW, dac_ms=dac_ms)
    assert r['inference_ms']['p95'] == pytest.approx(24.)
    assert r['played_callbacks'] >= 185  # includes startup; exact zero on old pipeline
    assert r['generated_samples'] > 90000
    assert r['stale_output_samples'] == r['output_discarded'] == 0
    assert r['underruns'] == r['input_discarded'] == r['output_underflows'] == 0
    assert r['provider'] == 'DmlExecutionProvider' and not r['directml_problem']
    assert r['latency_ms']['p95'] <= 120.
    assert r['generated_samples'] == r['played_samples'] + r['output_queue_samples']


def test_real_fixed_model_with_24ms_inference_and_10ms_callbacks():
    root = os.environ.get('VOXDESK_TEST_MODELS')
    if not root:
        pytest.skip('set VOXDESK_TEST_MODELS')
    model = VoxLock(root,'int8',2,fixed_frames=4)
    r = simulate_pipeline(model, REF, replace(CFG, device='cpu'), RAW, dac_ms=5.)
    assert r['played_callbacks'] >= 185
    assert r['stale_output_samples'] == r['underruns'] == 0
    assert r['inference_ms']['p95'] == pytest.approx(24.)


def test_tardy_fixed_inference_is_still_bounded_and_reported():
    r = simulate_pipeline(FixedModel(), REF, CFG, RAW, inference_ms=60.)
    assert r['directml_problem']
    assert r['input_discarded'] > 0 or r['stale_output_samples'] > 0
    assert r['output_queue_samples'] <= engine.RATE // 6


@pytest.mark.parametrize('frames',range(1,7))
def test_each_supported_fixed_batch_keeps_playing_under_budget(frames):
    cfg = replace(CFG,chunk_ms=frames*8)
    r = simulate_pipeline(FixedModel(frames=frames),REF,cfg,RAW,
                          inference_ms=frames*6.,dac_ms=5.)
    assert r['played_callbacks'] >= 180
    assert r['stale_output_samples'] == r['input_discarded'] == r['underruns'] == 0
    assert not r['directml_problem']


@pytest.mark.parametrize('precision',['int8','fp16'])
def test_real_directml_fixed_graph_matches_cpu(precision):
    root = os.environ.get('VOXDESK_TEST_MODELS')
    if not root or not os.environ.get('VOXDESK_TEST_DIRECTML'):
        pytest.skip('set VOXDESK_TEST_MODELS and VOXDESK_TEST_DIRECTML')
    cpu = VoxLock(root,precision,2,fixed_frames=4)
    gpu = VoxLock(root,precision,2,['DmlExecutionProvider','CPUExecutionProvider'],fixed_frames=4)
    from test_directml import voice
    ref = voice()
    rng = np.random.default_rng(491)
    x = (ref[:16000]+rng.normal(0,.01,16000)).astype(np.float32)
    streams = [m.stream(ref) for m in (cpu,gpu)]
    a,b = [np.concatenate([s.push(v) for v in np.array_split(x,40)]) for s in streams]
    assert len(a) == len(b) and np.isfinite(b).all()
    assert np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12) < .04
    assert gpu.provider == 'DmlExecutionProvider'


def test_invalid_gpu_calculation_is_separate_from_silence_and_timing():
    r = simulate_pipeline(FixedModel(invalid=True), REF, CFG, RAW)
    assert r['played_samples'] == 0 and r['fault']
    assert 'DirectML' in r['directml_problem']


def test_old_fixed_output_is_discarded_without_changing_buffer_capacity():
    p = engine._Pipeline(FixedModel(), REF, CFG)
    p.armed = True
    p.output.append(np.ones(480,np.float32), engine.time.perf_counter()-1.)
    y = np.empty((480,1),np.float32)
    p.playout(y,480,None,None)
    assert not y.any() and p.stale_output_samples == 480
    assert p.output.capacity == engine.RATE // 6
    assert p.cfg.buffer_ms == 12
    assert p.inference_debt_limit == pytest.approx(.104)
    assert p.max_age == pytest.approx(.128)
    p.model_debt = .110
    assert p.directml_problem()  # Algorithmic age never relaxes the compute watchdog.


def test_partial_underrun_plays_separated_prefix_without_discard_or_reprime():
    p = engine._Pipeline(FixedModel(),REF,CFG)
    p.armed = p.ready = True
    p.output.append(np.full(384,.012,np.float32),engine.time.perf_counter())
    out = np.empty((480,2),np.float32)
    p.playout(out,480,None,None)
    np.testing.assert_allclose(out[:384],.012)
    assert not out[384:].any()
    assert p.played_samples == p.rendered_samples == 384
    assert p.underruns == 1 and p.output_discarded == 0 and p.ready
    p.output.append(np.full(480,.013,np.float32),engine.time.perf_counter())
    p.playout(out,480,None,None)
    np.testing.assert_allclose(out,.013)
    assert p.diagnostics()['zero_filled_samples'] == 96
    assert p.starved_samples == 96
