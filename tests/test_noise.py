import tempfile
import threading
import time
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from voxdesk import engine
from voxdesk.noise import FRAME, NoiseSuppressor
from test_engine import FakeModel, push


def finish(x, partitions=1):
    with NoiseSuppressor() as s:
        return np.concatenate([*(s.process(b) for b in np.array_split(x, partitions)), s.flush()])


@pytest.mark.parametrize("size", [0, 37, 480, 673, 19678])
def test_offline_length_and_chunk_invariance(size):
    x = np.random.default_rng(841).normal(0,.03,size).astype(np.float32)
    a, b = finish(x), finish(x,47)
    assert len(a) == len(x)
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a,b)


def test_frame_delay_and_silence():
    with NoiseSuppressor() as s:
        assert len(s.process(np.zeros(FRAME, np.float32))) == 0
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
    p.armed = True
    p.worker = threading.Thread(target=p.process,daemon=True)
    p.worker.start()
    try:
        for _ in range(6):
            _, t = push(p)
        deadline = time.monotonic()+3
        while p.output.size < 384 and time.monotonic() < deadline:
            time.sleep(.002)
        y = np.zeros((384,1),np.float32)
        p.playout(y,384,t,None)
        assert .001 < np.max(np.abs(y)) < .03
        p.armed = False
        p.playout(y,384,t,None)
        assert not y.any()
    finally:
        p.close()
