"""Deterministic callback scheduling through the production live pipeline.

This runner is single threaded and temporarily replaces the engine clocks.
Use in a standalone diagnostic process, never alongside a running LiveEngine.
Audio remains in memory. Only numerical metadata is returned.
"""
from __future__ import annotations
import queue
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from . import engine, voxlock_core
from .dsp import RATE


def simulate_pipeline(model, reference, config, raw, *, seconds=2.,
                      inference_ms=24., callback_ms=10., dac_ms=0., engine_module=engine):
    if seconds <= 0 or inference_ms < 0 or callback_ms <= 0:
        raise ValueError('Invalid simulation duration')
    frames = round(RATE * callback_ms / 1000)
    ticks = round(seconds * RATE / frames)
    now, tick = 10., 0
    p = None
    played_callbacks = 0
    original_chunk = model.chunk

    def callback():
        nonlocal tick, played_callbacks
        timing = SimpleNamespace(currentTime=1., inputBufferAdcTime=1.-frames/RATE,
                                 outputBufferDacTime=1.+dac_ms/1000)
        pos = tick * frames
        x = np.take(raw, np.arange(pos, pos+frames) % len(raw))[:, None]
        p.capture(x, frames, timing, None)
        before = p.played_samples
        p.playout(np.empty((frames,1), np.float32), frames, timing, None)
        played_callbacks += p.played_samples > before
        tick += 1

    def advance(until):
        nonlocal now
        while tick < ticks and 10. + tick * frames / RATE <= until + 1e-9:
            now = 10. + tick * frames / RATE
            callback()
        now = until

    class TimedRun:
        def run(self, *args, **kwargs):
            y = original_chunk.run(*args, **kwargs)
            advance(now + inference_ms / 1000)
            return y

    clock = SimpleNamespace(perf_counter=lambda: now)
    with patch.object(engine_module, 'time', clock), patch.object(voxlock_core, 'time', clock):
        p = engine_module._Pipeline(model, reference, config)
        p.armed = True
        original_get = p.pending.get

        def scheduled_get(block=True, timeout=None):
            if not block:
                return original_get(block=False)
            while p.pending.empty():
                if tick == ticks:
                    p.stop_event.set()
                    raise queue.Empty
                advance(10. + tick * frames / RATE)
            return original_get(block=False)

        p.pending.get = scheduled_get
        model.chunk = TimedRun()
        try:
            p.process()
            result = p.diagnostics()
            result.update(callbacks=ticks, played_callbacks=played_callbacks,
                          simulated_inference_ms=inference_ms, dac_offset_ms=dac_ms)
            return result
        finally:
            model.chunk = original_chunk
            p.close()
