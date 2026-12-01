"""Local-only model/file and real pipeline diagnostics. Never uploads audio.

Use --mode paced for repeatable WAV callbacks; --mode hardware opens the mic
and virtual output. --simulate-ms changes wall time, not model computations.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from voxdesk import engine
from voxdesk.voxlock_core import VoxLock


def synthetic():
    t = np.arange(48000, dtype=np.float32) / 16000
    return (.1 * (np.sin(2*np.pi*173*t) + .35*np.sin(2*np.pi*520*t))
            * (.2 + .8*np.sin(2*np.pi*3*t)**2)).astype(np.float32)


def paced(model, ref, cfg, raw, seconds, callback_ms=10, simulate_ms=None):
    p = engine._Pipeline(model, ref, cfg)
    original_chunk = model.chunk
    if simulate_ms is not None:
        class TimedRun:
            def run(self, *args, **kwargs):
                started = time.perf_counter()
                y = original_chunk.run(*args, **kwargs)
                time.sleep(max(0., simulate_ms / 1000 - (time.perf_counter()-started)))
                return y
        model.chunk = TimedRun()
    p.armed = True
    p.worker = threading.Thread(target=p.process, daemon=True)
    p.worker.start()
    frames = round(engine.RATE * callback_ms / 1000)
    started = time.perf_counter()
    parts = []
    try:
        for i in range(round(seconds * 1000 / callback_ms)):
            deadline = started + i * frames / engine.RATE
            time.sleep(max(0., deadline - time.perf_counter()))
            x = np.take(raw, np.arange(i*frames, (i+1)*frames) % len(raw))[:, None]
            # ADC block ends now, DAC starts now; no invented device latency.
            timing = SimpleNamespace(currentTime=1., inputBufferAdcTime=1.-frames/engine.RATE,
                                     outputBufferDacTime=1.)
            p.capture(x, frames, timing, None)
            y = np.empty((frames, 1), np.float32)
            p.playout(y, frames, timing, None)
            parts.append(y[:, 0].copy())
        return p.diagnostics(), np.concatenate(parts)
    finally:
        p.close()
        model.chunk = original_chunk


def hardware(model, ref, cfg, seconds, inlet, outlet, backend="auto"):
    p = engine._Pipeline(model, ref, cfg)
    rows = {d.index:d for d in engine.devices()}
    from voxdesk import vac
    if not vac.is_render(rows[outlet]):
        raise ValueError('Select a VAC Line 1 output')
    try:
        p.open(rows[inlet], rows[outlet],output_backend=backend)
        p.armed = True
        time.sleep(seconds)
        result = p.diagnostics()
        result['devices'] = [asdict(rows[inlet]), asdict(rows[outlet])]
        result['stream_latency_s'] = [p.audio_in.latency, p.audio_out.latency]
        return result
    finally:
        p.close()


class _LiveTracks:
    """Bounded, memory-only, one writer per device stream."""
    def __init__(self, seconds):
        self.data = {key: np.empty(round(seconds * engine.RATE), np.float32)
                     for key in ('raw', 'proc', 'cable')}
        self.used = dict.fromkeys(self.data, 0)
        self.origin = {}

    def write(self, key, samples, stamp):
        pos = self.used[key]
        count = min(len(samples), len(self.data[key]) - pos)
        if count:
            self.origin.setdefault(key, stamp)
            self.data[key][pos:pos+count] = samples[:count]
            self.used[key] = pos + count

    def delays(self):
        result = {}
        for key in ('raw', 'proc'):
            label = 'microphone_to_cable' if key == 'raw' else 'render_to_cable'
            if not self.used[key] or not self.used['cable']:
                result[label] = {'status': 'insufficient signal'}
                continue
            # Match start times first. The host timestamps carry device error.
            start = max(self.origin[key], self.origin['cable'])
            def aligned(name):
                skip = round((start - self.origin[name]) * engine.RATE)
                return self.data[name][skip:self.used[name]]
            result[label] = correlation_delay(aligned(key), aligned('cable'), max_ms=500)
        return result


def managed_live(models, references, cfg, seconds, inlet, outlet, backend="auto", monitor=None,
                 measure_tracks=False):
    """Include the application's startup probe, watchdog and visible fallback."""
    app = engine.LiveEngine(models,output_backend=backend)
    providers, notices, states = set(),set(),set()
    listener = None
    monitored = {'samples':0,'flags':[]}
    tracks = None
    pipeline = None
    latency_history = []
    try:
        if monitor is not None:
            from voxdesk import vac
            if monitor not in vac.endpoints({d.index:d for d in engine.devices()})[1]:
                raise ValueError("Select a VAC Line 1 recording endpoint")
            sd = engine._sd()
            extra = sd.WasapiSettings(exclusive=False,auto_convert=True) if sys.platform == 'win32' else None
            def listen(x,n,t,status):
                monitored['samples'] += n
                if tracks is not None:
                    stamp = time.perf_counter()+engine._offset(t,'inputBufferAdcTime',-n/engine.RATE)
                    tracks.write('cable', x[:,0], stamp)
                if status:
                    monitored['flags'].append(str(status))
            listener = sd.InputStream(device=monitor,samplerate=engine.RATE,channels=1,
                dtype='float32',blocksize=0,latency='low',extra_settings=extra,callback=listen)
            listener.start()
        app.start(inlet,outlet,references,cfg)
        if measure_tracks:
            pipeline = app._active
            tracks = _LiveTracks(min(seconds, 10))
            with pipeline.lock:
                pipeline.test = tracks
        end = time.perf_counter()+seconds
        while time.perf_counter() < end:
            status = app.status()
            providers.add(status['provider'])
            notices.add(status['notice'])
            states.add(status['state'])
            if status['latency_ms'] is not None:
                latency_history.append(status['latency_ms'])
            time.sleep(.1)
        result = app._active.diagnostics() if app._active is not None else {}
        result.update(engine_status=app.status(),observed_providers=sorted(providers),
                      observed_notices=sorted(notices),observed_states=sorted(states))
        if listener is not None:
            result['cable_monitor'] = monitored
        if latency_history:
            result['displayed_latency_ms'] = {
                'poll_s': .1, 'count': len(latency_history),
                'p50': float(np.median(latency_history)),
                'p95': float(np.percentile(latency_history, 95)),
                'min': min(latency_history), 'max': max(latency_history)}
        same_pipeline = pipeline is app._active
        rows = {d.index:d for d in engine.devices()}
        result['devices'] = [asdict(rows[i]) for i in (inlet,outlet,monitor) if i is not None]
    finally:
        app.stop()
        if listener is not None:
            listener.close()
    if tracks is not None:
        result['live_tracks'] = tracks.delays() if same_pipeline else {'status': 'engine restarted'}
        result['live_tracks']['timebase'] = 'host callback timestamps; device clock error is uncalibrated'
    return result


def correlation_delay(a, b, max_ms=250, offset_ms=0.):
    """Timestamp-aligned local buffers; report no estimate for quiet input."""
    n = min(len(a),len(b))
    if not n or np.sqrt(np.mean(a[:n].astype(float)**2)) < 1e-5:
        return dict(status='insufficient signal')
    a,b = a[:n].astype(float),b[:n].astype(float)
    size = 1 << (2*n-1).bit_length()
    cross = np.fft.irfft(np.conj(np.fft.rfft(a,size))*np.fft.rfft(b,size),size)
    lag = int(np.argmax(cross[:min(n,round(engine.RATE*max_ms/1000))]))
    left,right = (a[:-lag],b[lag:]) if lag else (a,b)
    score = float(np.dot(left,right)/(np.linalg.norm(left)*np.linalg.norm(right)+1e-20))
    result = dict(status='measured' if score > .7 else 'weak correlation',correlation=score)
    result['lag_ms' if score > .7 else 'candidate_lag_ms'] = 1000*lag/engine.RATE+offset_ms
    return result


def cable(model, ref, cfg, raw, seconds, outlet, monitor, backend="auto",save_audio_dir=None):
    """WAV -> real model -> actual WASAPI output -> VAC Line 1 capture capture."""
    if not 1 <= seconds <= 19:
        raise ValueError('cable capture duration must be 1..19 seconds')
    sd = engine._sd()
    p = engine._Pipeline(model,ref,cfg)
    # Preserve contiguous device samples. Repositioning each callback by its
    # wall-clock timestamp inserts scheduler jitter into the recorded waveform.
    # Only the first ADC/DAC timestamps establish the streams' common origin.
    rendered, received, source = [],[],[]
    origins = {}
    flags = []
    def listen(x,n,t,status):
        stamp = time.perf_counter()+engine._offset(t,'inputBufferAdcTime',-n/engine.RATE)
        origins.setdefault('received',stamp)
        received.append(x[:,0].copy())
        if status:
            flags.append(str(status))
    def render(y,n,t,status):
        stamp = time.perf_counter()+engine._offset(t,'outputBufferDacTime',0.)
        p.playout(y,n,t,status)
        origins.setdefault('rendered',stamp)
        rendered.append(y[:,0].copy())
    extra = sd.WasapiSettings(exclusive=False,auto_convert=True) if sys.platform == 'win32' else None
    opts = dict(samplerate=engine.RATE,blocksize=0,dtype='float32',latency='low',extra_settings=extra)
    listener = None
    try:
        rows = {d.index:d for d in engine.devices()}
        from voxdesk import vac
        if not vac.is_render(rows[outlet]) or monitor not in vac.endpoints(rows)[1]:
            raise ValueError("Select the VAC Line 1 render and recording endpoints")
        p.audio_out = p.open_output(rows[outlet],callback=render,backend=backend)
        listener = sd.InputStream(device=monitor,channels=1,callback=listen,**opts)
        p.worker = threading.Thread(target=p.process,daemon=True)
        p.worker.start()
        p.armed = True
        listener.start()
        p.audio_out.start()
        frames = 480
        started = time.perf_counter()
        for i in range(round(seconds*100)):
            time.sleep(max(0.,started+i*.01-time.perf_counter()))
            x = np.take(raw,np.arange(i*frames,(i+1)*frames)%len(raw))[:,None]
            t = SimpleNamespace(currentTime=1.,inputBufferAdcTime=.99)
            origins.setdefault('source',time.perf_counter()-.010)
            source.append(x[:,0].copy())
            p.capture(x,frames,t,None)
        # Record cable transport tail without attributing drain underruns to live processing.
        result = p.diagnostics()
        time.sleep(.2)
        p.close()
        listener.stop()
        a,y,z = (np.concatenate(parts) for parts in (source,rendered,received))
        result['render_to_cable'] = correlation_delay(y,z,
            offset_ms=1000*(origins['received']-origins['rendered']))
        result['source_to_cable'] = correlation_delay(a,z,
            max_ms=500,offset_ms=1000*(origins['received']-origins['source']))
        result['timestamp_uncertainty_ms'] = None
        result['timebase'] = 'host callback timestamps; device clock error is uncalibrated'
        result['cable_rms'] = float(np.sqrt(np.mean(z.astype(float)**2)))
        result['cable_status_flags'] = flags
        if save_audio_dir:
            import soundfile as sf
            save_audio_dir.mkdir(parents=True,exist_ok=True)
            for label,values in (('source',a),('rendered',y),('captured',z)):
                sf.write(save_audio_dir/f'{backend}-{label}.wav',values,engine.RATE,subtype='FLOAT')
        result['transport'] = 'local WAV -> model -> VAC Line 1 render -> VAC Line 1 capture; not an acoustic mic measurement'
        return result
    finally:
        p.close()
        if listener is not None:
            listener.close()


def compare_file(models, ref, raw, cfg, *, input_path=None, reference_paths=None, save_audio_dir=None):
    results, outputs = {}, {}
    for device in ('cpu', 'gpu'):
        c = replace(cfg, device=device)
        m = engine.create_model(models, c)
        if input_path and reference_paths:
            durations = []
            original = m.chunk
            class MeasuredRun:
                def run(self, *args, **kwargs):
                    started = time.perf_counter()
                    y = original.run(*args, **kwargs)
                    durations.append(1000*(time.perf_counter()-started))
                    return y
            m.chunk = MeasuredRun()
            with patch.object(engine, 'create_model', return_value=m):
                _, y = engine.file_separate(input_path, reference_paths, models, c, output_rate=engine.RATE)
            rate = engine.RATE
        else:
            y, durations = separate_synthetic(m, ref, raw, c)
            rate = engine.MODEL_RATE
        outputs[device] = y
        results[device] = dict(samples=len(y), rate=rate, finite=bool(np.isfinite(y).all()),
                               rms=float(np.sqrt(np.mean(y.astype(float)**2))),
                               inference_p50_ms=float(np.percentile(durations,50)),
                               inference_p95_ms=float(np.percentile(durations,95)))
        if save_audio_dir:
            import soundfile as sf
            save_audio_dir.mkdir(parents=True, exist_ok=True)
            sf.write(save_audio_dir / f'{device}-{cfg.precision}.wav',y,rate,subtype='FLOAT')
    a,b = outputs.values()
    results['relative_l2_error'] = float(np.linalg.norm(a-b)/(np.linalg.norm(a)+1e-12))
    results['correlation'] = float(np.corrcoef(a,b)[0,1]) if np.any(a) and np.any(b) else None
    return results


def separate_synthetic(m, ref, raw, c):
    s = engine.FixedVoice(m, ref, c.prewarm)
    down, _ = engine._resamplers(c)
    x = down.process(raw)
    block = c.chunk_ms * 16
    durations, pieces = [], []
    for i in range(0, len(x), block):
        pieces.append(s.push(x[i:i+block]))
        durations.extend(s.inner.last_inference_ms)
    pieces.append(s.flush())
    return np.concatenate(pieces), durations


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models', type=Path, default=Path('models'))
    ap.add_argument('--reference', type=Path, nargs='+')
    ap.add_argument('--input', type=Path)
    ap.add_argument('--mode', choices=('paced','hardware','live','file','deterministic','cable'), default='paced')
    ap.add_argument('--device', choices=('cpu','gpu'), default='gpu')
    ap.add_argument('--backend', choices=('auto','portaudio','wasapi'), default='auto')
    ap.add_argument('--short-output-period', action='store_true', help='enable the app’s short shared output period')
    ap.add_argument('--precision', default='int8')
    ap.add_argument('--chunk-ms', type=int, default=32)
    ap.add_argument('--buffer-ms', type=int, default=12)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--input-gain-db', type=float, default=0.)
    ap.add_argument('--output-gain-db', type=float, default=0.)
    ap.add_argument('--denoise', action='store_true')
    ap.add_argument('--seconds', type=float, default=6)
    ap.add_argument('--callback-ms', type=float, default=10)
    ap.add_argument('--simulate-ms', type=float)
    ap.add_argument('--dac-ms', type=float, default=0., help='deterministic DAC timestamp offset')
    ap.add_argument('--fixed-cpu', action='store_true', help='same fixed graph on CPU, for scheduler isolation')
    ap.add_argument('--profile', type=Path, help='local ORT provider trace prefix')
    ap.add_argument('--save-audio-dir', type=Path, help='explicitly save local CPU/GPU file outputs')
    ap.add_argument('--inlet', type=int)
    ap.add_argument('--outlet', type=int)
    ap.add_argument('--monitor', type=int, help='VAC Line 1 capture input device, for cable mode')
    ap.add_argument('--measure-tracks', action='store_true',
                    help='correlate up to 10 s of microphone, render and VAC Line 1 capture in memory')
    ap.add_argument('--json', type=Path, default=Path('diagnostics.json'))
    args = ap.parse_args(argv)
    if args.measure_tracks and (args.mode != 'live' or args.monitor is None):
        ap.error('--measure-tracks requires --mode live and --monitor')
    if (not math.isfinite(args.seconds) or args.seconds <= 0 or
            not math.isfinite(args.callback_ms) or not 1 <= args.callback_ms <= 250 or
            (args.simulate_ms is not None and
             (not math.isfinite(args.simulate_ms) or args.simulate_ms < 0))):
        ap.error('seconds must be positive, callback-ms 1..250, simulate-ms nonnegative')
    cfg = engine.EngineConfig(device=args.device, precision=args.precision, threads=args.threads,
                              chunk_ms=args.chunk_ms, buffer_ms=args.buffer_ms,
                              input_gain_db=args.input_gain_db,output_gain_db=args.output_gain_db,
                              denoise=args.denoise,short_output_period=args.short_output_period).checked()
    ref = engine.prepare_reference(args.reference) if args.reference else synthetic()
    raw = engine.read_audio(args.input, engine.RATE) if args.input else np.repeat(ref,3)
    result = dict(config=asdict(cfg), mode=args.mode,
                  python=sys.version.split()[0], ort=engine.ort.__version__,
                  available_providers=engine.ort.get_available_providers(),
                  input_kind='physical microphone' if args.mode in ('hardware','live') else ('local WAV' if args.input else 'synthetic'),
                  reference_kind='local WAV' if args.reference else 'synthetic (not a quality test)',
                  simulated_inference_ms=(24. if args.mode == 'deterministic' and args.simulate_ms is None else args.simulate_ms))
    if args.mode == 'file':
        result['file'] = compare_file(args.models, ref, raw, cfg, input_path=args.input,
                                    reference_paths=args.reference, save_audio_dir=args.save_audio_dir)
    elif args.mode == 'live':
        if not args.reference or args.inlet is None or args.outlet is None:
            ap.error('live requires --reference, --inlet and --outlet')
        result['pipeline'] = managed_live(args.models,args.reference,cfg,args.seconds,args.inlet,args.outlet,
                                          args.backend,args.monitor,args.measure_tracks)
    else:
        if args.profile:
            args.profile.parent.mkdir(parents=True,exist_ok=True)
        fixed = args.chunk_ms // 8 if args.device == 'gpu' or args.fixed_cpu else None
        provider = 'DmlExecutionProvider' if args.device == 'gpu' else 'CPUExecutionProvider'
        m = VoxLock(args.models, args.precision, args.threads, [provider, 'CPUExecutionProvider']
                    if args.device == 'gpu' else [provider], fixed_frames=fixed, profile_prefix=args.profile)
        result['fixed_frames'] = fixed
        # Warm shape and allocator without rejecting valid target-absent silence.
        engine.warm_model(m, ref, cfg)
        if args.mode == 'deterministic':
            from voxdesk.diagnostics import simulate_pipeline
            result['pipeline'] = simulate_pipeline(m, ref, cfg, raw, seconds=args.seconds,
                callback_ms=args.callback_ms, dac_ms=args.dac_ms,
                inference_ms=args.simulate_ms if args.simulate_ms is not None else 24.)
        elif args.mode == 'cable':
            if args.outlet is None or args.monitor is None:
                ap.error('cable requires --outlet VAC Line 1 render and --monitor VAC Line 1 capture')
            result['pipeline'] = cable(m,ref,cfg,raw,args.seconds,args.outlet,args.monitor,args.backend,args.save_audio_dir)
        elif args.mode == 'hardware':
            if args.inlet is None or args.outlet is None:
                ap.error('hardware requires --inlet and --outlet from engine.devices()')
            result['pipeline'] = hardware(m, ref, cfg, args.seconds, args.inlet, args.outlet,args.backend)
        else:
            result['pipeline'], y = paced(m, ref, cfg, raw, args.seconds, args.callback_ms, args.simulate_ms)
            result['output_rms'] = float(np.sqrt(np.mean(y.astype(float)**2)))
        if args.profile:
            trace = Path(m.chunk.end_profiling())
            events = json.loads(trace.read_text(encoding='utf-8'))
            providers = {}
            for e in events:
                ep = e.get('args',{}).get('provider')
                if ep:
                    row = providers.setdefault(ep, dict(events=0, duration_us=0))
                    row['events'] += 1
                    row['duration_us'] += e.get('dur',0)
            result['ort_profile'] = dict(path=str(trace), providers=providers)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2))
    return result


if __name__ == '__main__':
    main()
