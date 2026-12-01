import os, time, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from voxdesk import engine
from voxdesk.dsp import Resample3, SampleBlocks, MicTest, RATE

class FakeStream:
    def __init__(self,broken=False):
        self.broken=broken
        self.h=np.zeros(1,np.float32)
        self.c=np.zeros(1,np.float32)
    def reset_recurrence(self):
        self.h.fill(0)
        self.c.fill(0)
    def _start(self):
        pass
    def push(self,x):
        if self.broken:
            raise RuntimeError("injected")
        return x * np.float32(.1)

class FakeModel:
    provider="fake"
    def __init__(self,broken=False): self.broken=broken
    def stream(self,ref): return FakeStream(self.broken)

def push(p, freq=321, frames=384):
    t=SimpleNamespace(currentTime=1,inputBufferAdcTime=1-frames/RATE,outputBufferDacTime=1.005)
    x=(.2*np.sin(np.arange(frames,dtype=np.float32)*freq*2*np.pi/RATE))[:,None]
    p.capture(x,frames,t,None)
    return x,t

class TestDsp(unittest.TestCase):
    def test_future_microphone_timestamp_uses_received_packet_duration(self):
        pipe = engine._Pipeline(FakeModel(), np.ones(48000, np.float32), engine.EngineConfig())
        pipe.armed = True
        timing = SimpleNamespace(currentTime=1., inputBufferAdcTime=1.01)
        with patch.object(engine.time, "perf_counter", return_value=20.):
            pipe.capture(np.zeros((480, 1), np.float32), 480, timing, None)
        self.assertEqual(pipe.capture_clock_ahead_blocks, 1)
        self.assertAlmostEqual(pipe.capture_age_ms[-1], 10.)
        self.assertAlmostEqual(pipe.capture_clock[1], 20.)

    def test_blocks_exact_alignment(self):
        r=SampleBlocks(7)
        self.assertEqual(r.append(np.arange(5),0.),0)
        self.assertEqual(r.append(np.arange(5,9),5/RATE),2)
        self.assertAlmostEqual(r.oldest(),2/RATE)
        y=np.zeros(3)
        self.assertEqual(r.read(y,3),3)
        np.testing.assert_equal(y,[2,3,4])
        self.assertAlmostEqual(r.oldest(),5/RATE)
    def test_resampler_stream_invariant(self):
        rng=np.random.default_rng(324)
        x=rng.normal(size=12031).astype(np.float32)
        for up in (True,False):
            impl=Resample3(up)
            a=impl.process(x)
            impl=Resample3(up)
            chunks=np.array_split(x,137)
            b=np.concatenate([impl.process(c) for c in chunks])
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-6)
    def test_resampler_anti_alias(self):
        t=np.arange(RATE)/RATE
        signals=[np.sin(t*2*np.pi*f).astype(np.float32) for f in (1000,12000)]
        a,b=[Resample3(False).process(x)[300:] for x in signals]
        self.assertLess(np.linalg.norm(b)/np.linalg.norm(a),.015)
    def test_ref_limits(self):
        with self.assertRaises(ValueError): engine.score_reference(np.zeros(48000,np.float32))
        with self.assertRaises(ValueError): engine.score_reference(np.ones(48000,np.float32))
        v=np.float32(.12*np.sin(np.arange(16000*6)*2*np.pi*151/16000))
        score, sample=engine.score_reference(v)
        self.assertTrue(np.isfinite(score))
        self.assertEqual(sample.shape,(48000,))
    def test_mic_pair_no_buffer_overread(self):
        t=MicTest(1)
        x=np.ones(48100,np.float32)
        t.write("raw",x,t.t0-.001)
        t.write("proc",x*.1,t.t0+.025)
        raw,sep=t.arrays()
        self.assertEqual(len(raw),RATE)
        self.assertEqual(len(sep),RATE)
        self.assertEqual(sep[:1200].sum(),0.0)

class TestPipeline(unittest.TestCase):
    def test_enabled_produces_filtered_output_and_disabled_mutes(self):
        p=engine._Pipeline(FakeModel(),None,engine.EngineConfig(chunk_ms=8,buffer_ms=0))
        p.armed=True
        x,t=push(p)
        import threading
        p.worker=threading.Thread(target=p.process,daemon=True);p.worker.start()
        try:
            deadline=time.monotonic()+3
            while p.output.size<384 and time.monotonic()<deadline:
                time.sleep(.002)
            y=np.zeros((384,2),np.float32)
            p.playout(y,384,t,None)
            np.testing.assert_array_equal(y[:,0],y[:,1])
            self.assertGreater(np.max(np.abs(y)),.002)
            self.assertLess(np.max(np.abs(y)),.03)
            p.armed=False
            y[:]=123
            p.playout(y,384,t,None)
            self.assertFalse(y.any())
        finally:
            p.close()
    def test_queue_overrun_mutes_never_passes_input(self):
        p=engine._Pipeline(FakeModel(),None,engine.EngineConfig(chunk_ms=8,buffer_ms=0))
        p.armed=True
        for i in range(p.pending.maxsize+1): x,t=push(p)
        self.assertTrue(p.armed)
        self.assertFalse(p.fault.is_set())
        self.assertEqual(p.overruns,1)
        out=np.ones((384,1),np.float32)
        p.playout(out,384,t,None)
        self.assertFalse(out.any())
        self.assertEqual(p.input_discarded,384*p.pending.maxsize)
        self.assertEqual(p.output_discarded,0)
        self.assertEqual(p.pending.qsize(),1)
    def test_overrun_recovers_to_filtered_latest_block(self):
        import threading
        p=engine._Pipeline(FakeModel(),None,engine.EngineConfig(chunk_ms=8,buffer_ms=0))
        p.armed=True
        for i in range(p.pending.maxsize+1):
            _,t=push(p)
        p.worker=threading.Thread(target=p.process,daemon=True);p.worker.start()
        try:
            deadline=time.monotonic()+2
            while p.output.size<384 and time.monotonic()<deadline:
                time.sleep(.002)
            v=np.zeros((384,1),np.float32)
            p.playout(v,384,t,None)
            self.assertGreater(np.max(abs(v)),.002)
            self.assertLess(np.max(abs(v)),.03)
            self.assertFalse(p.fault.is_set())
        finally:
            p.close()
    def test_model_failure_mutes(self):
        p=engine._Pipeline(FakeModel(True),None,engine.EngineConfig(chunk_ms=8,buffer_ms=0))
        p.armed=True
        x,t=push(p)
        p.process()
        self.assertTrue(p.fault.is_set())
        y=np.ones((384,1),np.float32)
        p.playout(y,384,t,None)
        self.assertFalse(y.any())
    def test_device_watchdog_detects_stall(self):
        p=engine._Pipeline(FakeModel(),None,engine.EngineConfig())
        p.input_seen-=2
        self.assertIn("끊겼",p.stalled())
    def test_late_output_discarded(self):
        p=engine._Pipeline(FakeModel(),None,engine.EngineConfig(chunk_ms=8,buffer_ms=0))
        p.armed=True
        p.output.append(np.ones(384,np.float32),time.perf_counter()-1)
        y=np.ones((384,1),np.float32)
        p.playout(y,384,None,None)
        self.assertFalse(y.any())
        self.assertEqual(p.input_discarded,0)
        self.assertEqual(p.output_discarded,384)
    def test_explicit_gpu_never_fakes_use(self):
        with patch("voxdesk.engine.gpu_available",return_value=False):
            with self.assertRaisesRegex(RuntimeError,"DirectML"):
                engine.create_model(".",engine.EngineConfig(device="gpu"))
    def test_bad_config(self):
        for kw in ({"chunk_ms":0},{"input_gain_db":float("nan")},{"threads":0},{"precision":"other"}):
            with self.assertRaises(ValueError): engine.EngineConfig(**kw).checked()
    def test_stop_cancels_unpublished_start(self):
        import threading
        app=engine.LiveEngine(".")
        started=threading.Event(); release=threading.Event()
        def model(*_):
            started.set()
            release.wait(3)
            return FakeModel()
        devs=[engine.Device(3,"mic",1,0,"api",RATE),engine.Device(8,"Line 1 (Virtual Audio Cable)",0,2,"Windows WASAPI",RATE)]
        with patch.object(engine,"devices",return_value=devs), patch.object(engine,"prepare_reference",return_value=np.ones(48000,np.float32)), patch.object(engine,"create_model",side_effect=model), patch.object(engine._Pipeline,"open") as op:
            th=threading.Thread(target=app.start,args=(3,8,[],engine.EngineConfig()))
            th.start()
            self.assertTrue(started.wait(3))
            app.stop()
            release.set();th.join(3)
            op.assert_not_called()
            self.assertEqual(app.status()["state"],"stopped")

class TestActualModel(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("VOXDESK_TEST_MODELS"),"set VOXDESK_TEST_MODELS")
    def test_pinned_model_runs_offline_and_streams(self):
        models=Path(os.environ["VOXDESK_TEST_MODELS"])
        model=engine.create_model(models,engine.EngineConfig(device="cpu"))
        rng=np.random.default_rng(53)
        ref=rng.normal(0,.07,48000).astype(np.float32)
        x=rng.normal(0,.09,3907).astype(np.float32)
        s=model.stream(ref)
        result=np.concatenate([*[s.push(c) for c in np.array_split(x,11)],s.flush()])
        self.assertEqual(len(result),len(x))
        self.assertTrue(np.isfinite(result).all())
        self.assertNotEqual(float(np.max(abs(result-x))),0.)

    @unittest.skipUnless(os.environ.get("VOXDESK_TEST_MODELS"),"set VOXDESK_TEST_MODELS")
    def test_strong_discards_all_reference_samples_and_keeps_length(self):
        m=engine.create_model(os.environ["VOXDESK_TEST_MODELS"],engine.PRESETS["strong"])
        rng=np.random.default_rng(1354)
        r=rng.normal(0,.08,48000).astype(np.float32)
        x=rng.normal(0,.08,3093).astype(np.float32)
        s=engine.FixedVoice(m,r,True)
        self.assertGreater(s.skip,0)
        split=np.array_split(x, 11)
        y=np.concatenate([*[s.push(a) for a in split],s.flush()])
        self.assertEqual(len(y),len(x))
        self.assertEqual(s.skip,0)
        joined=np.r_[r[-16000:],np.zeros(2000,np.float32),x]
        direct=m.isolate(joined,sample=r)[18000:]
        self.assertLess(np.linalg.norm(y-direct)/(np.linalg.norm(direct)+1e-9),.04)
