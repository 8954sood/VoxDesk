import tempfile
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from voxdesk import engine
from voxdesk.deepfilter import HOP as FRAME, DELAY, DeepFilterNet3
from voxdesk.dsp import Resample3
from test_engine import FakeModel


def finish(x, partitions=1):
    with DeepFilterNet3() as s:
        return np.concatenate([*(s.process(b) for b in np.array_split(x, partitions)), s.flush()])


@pytest.mark.parametrize("size", [0, 37, 480, 673, 19678])
def test_offline_length_and_chunk_invariance(size):
    x = np.random.default_rng(841).normal(0,.03,size).astype(np.float32)
    a, b = finish(x), finish(x,47)
    assert len(a) == len(x)
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a,b)


def test_frame_delay_and_silence():
    with DeepFilterNet3() as s:
        assert len(s.process(np.zeros(FRAME, np.float32))) == 0
        assert len(s.process(np.zeros(DELAY - FRAME, np.float32))) == 0
        second = s.process(np.zeros(FRAME, np.float32))
        assert len(second) == FRAME
        assert not second.any()
        assert not s.flush().any()


def test_cpu_file_test_keeps_exact_length():
    root = Path(__file__).resolve().parents[1]
    t = np.arange(48000,dtype=np.float32) / 16000
    ref = .09*np.sin(2*np.pi*173*t)
    mix = ref[:11701] + .03*np.sin(2*np.pi*313*t[:11701])
    with tempfile.TemporaryDirectory() as tmp:
        r, m = Path(tmp)/'ref.wav', Path(tmp)/'mix.wav'
        sf.write(r,ref,16000,subtype='FLOAT')
        sf.write(m,mix,16000,subtype='FLOAT')
        a,b = engine.file_separate(m,[r],root/'models',engine.EngineConfig(denoise=True))
    assert len(a) == len(b) == len(mix)
    assert np.isfinite(b).all()
    assert np.max(np.abs(b)) > 1e-4


def test_live_filter_remains_fail_closed():
    p = engine._Pipeline(FakeModel(),None,engine.EngineConfig(chunk_ms=8,buffer_ms=0,denoise=True))
    # Use the real prefilter as the oracle for the audio received by VoxLock.
    frames = np.random.default_rng(47).normal(0, .08, 4320).astype(np.float32)
    with DeepFilterNet3() as pre:
        expected = Resample3(False, clarity=p.cfg.clarity).process(pre.process(frames))[:128]
    observed = []
    def collect(block):
        observed.append(block.copy())
        p.stop_event.set()
        return block
    p.stream.push = collect
    p.pending.put((p.epoch, 0, frames))
    p.process()
    np.testing.assert_array_equal(observed[0], expected)
    y = np.ones((384, 1), np.float32)
    p.playout(y, 384, None, None)
    assert not y.any()


def test_reset_discards_recurrent_audio_and_pending_samples():
    x = np.random.default_rng(11).normal(0, .08, 6003).astype(np.float32)
    with DeepFilterNet3() as pre:
        pre.process(x)
        pre.reset()
        assert pre.pending_samples == 0
        result = np.r_[pre.process(x[:779]), pre.process(x[779:]), pre.flush()]
    np.testing.assert_array_equal(result, finish(x))


def test_low_latency_weights_stream_on_real_ten_ms_hops():
    from voxdesk.model_store import DeepFilterStore
    from voxdesk.settings import data_dir
    if not DeepFilterStore(data_dir()).installed("low_latency"):
        pytest.skip("optional DeepFilterNet3 low-latency weights required")
    audio = np.random.default_rng(217).normal(0, .05, 13 * FRAME + 17).astype(np.float32)
    with DeepFilterNet3("low_latency") as noise:
        assert noise.process(audio[:FRAME]).size == 0
        next_hop = noise.process(audio[FRAME:2 * FRAME])
        assert len(next_hop) == FRAME
        blocks = np.r_[next_hop, noise.process(audio[2 * FRAME:]), noise.flush()]
        noise.reset()
        entire = np.r_[noise.process(audio), noise.flush()]
    assert len(blocks) == len(audio) and np.isfinite(blocks).all()
    np.testing.assert_array_equal(blocks, entire)


@pytest.mark.parametrize("size", [1, 127, 239, 240, 479, 480, 481, 6371])
def test_fast_low_latency_filter_preserves_onset_tail_and_reset(size):
    from voxdesk.deepfilter import FAST_ADVANCE
    from voxdesk.model_store import DeepFilterStore
    from voxdesk.settings import data_dir
    if not DeepFilterStore(data_dir()).installed("low_latency"):
        pytest.skip("optional DeepFilterNet3 low-latency weights required")
    audio = np.random.default_rng(309).normal(0, .08, size).astype(np.float32)
    with DeepFilterNet3("low_latency", fast_synthesis=True) as filt:
        first = filt.process(np.zeros(FRAME, np.float32))
        assert len(first) == FAST_ADVANCE and not first.any()
        filt.reset()
        whole = np.r_[filt.process(audio), filt.flush()]
        filt.reset()
        parts = np.concatenate([*(filt.process(b) for b in np.array_split(audio, 5)), filt.flush()])
    assert len(parts) == size and np.isfinite(parts).all()
    np.testing.assert_array_equal(parts, whole)


def test_standard_filter_with_fast_separation_keeps_original_waveform():
    x = np.random.default_rng(73).normal(0, .05, 6347).astype(np.float32)
    with DeepFilterNet3("standard", fast_synthesis=True) as front:
        out = np.r_[front.process(x), front.flush()]
    np.testing.assert_array_equal(out, finish(x))
