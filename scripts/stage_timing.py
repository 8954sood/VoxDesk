"""Opt-in timing of the GUI's Fast pipeline. All positions are 48 kHz unless noted."""
from bisect import bisect_right
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

import numpy as np
from voxdesk import engine
from voxdesk.dsp import RATE


def distribution(values):
    if not values:
        return None
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return dict(n=len(values), mean=float(np.mean(values)), p50=p50, p95=p95, p99=p99)


class StageTiming(ExitStack):
    def __init__(self):
        super().__init__()
        self.hops = []
        self.reads = []
        self.callbacks = []
        self.df_ms = []
        self.generated = self.consumed = 0

    def instrument(self, pipe):
        cfg = pipe.cfg
        if not cfg.use_low_latency_denoise or cfg.chunk_ms != 8 or cfg.prewarm or cfg.buffer_ms != 0:
            raise ValueError("Stage timing requires Fast DF3, 8 ms, buffer 0 and no reference pre-roll.")
        inner = pipe.stream.inner
        def wrap(obj, name, method):
            self.enter_context(patch.object(obj, name, method))

        get = pipe.pending.get

        def dequeue(*args, **kwargs):
            epoch, pos, data = get(*args, **kwargs)
            if epoch != 0:
                raise RuntimeError("Input reset invalidated sample lineage")
            self.input_end = pos + len(data)
            self.dequeued = perf_counter()
            return epoch, pos, data

        wrap(pipe.pending, "get", dequeue)
        process = engine.DeepFilterNet3.process

        def filter_frame(df, samples):
            self.df_start = perf_counter()
            out = process(df, samples)
            self.df_end = perf_counter()
            self.df_ms.append((self.df_end-self.df_start)*1000)
            self.df_delay = df.delay
            return out

        wrap(engine.DeepFilterNet3, "process", filter_frame)
        resample = engine.Resample3.process

        def resample_frame(fir, samples):
            start = perf_counter()
            out = resample(fir, samples)
            end = perf_counter()
            if fir.up:
                self.up_ms = (end-start)*1000
                self.up_delay = fir.delay
            else:
                self.down_end = end
                self.down_delay = fir.delay
            return out

        wrap(engine.Resample3, "process", resample_frame)
        runner = inner.binding if inner.binding is not None else inner.vl.chunk
        run = runner.run

        def ort_run(*args, **kwargs):
            self.ort_start = perf_counter()
            out = run(*args, **kwargs)
            self.ort_end = perf_counter()
            return out

        wrap(runner, "run", ort_run)
        synth = inner._synthesize

        def synthesis(frames):
            # buf includes the reflected left pad; n_in counts real 16 kHz samples.
            if len(frames) != 1:
                raise RuntimeError("Expected one VoxLock frame per run")
            self.required = inner.n_in - len(inner.buf) + engine.NFFT
            self.synth_start = perf_counter()
            out = synth(frames)
            self.synth_end = perf_counter()
            return out

        wrap(inner, "_synthesize", synthesis)
        append = pipe.output.append

        def enqueue(x, capture_time, ready=None):
            dropped = append(x, capture_time, ready)
            queued = perf_counter()
            self.generated += len(x)
            self.hops.append(dict(end=self.generated, trigger=self.input_end, required=self.required,
                                  df_delay=self.df_delay, fir=self.down_delay+self.up_delay,
                                  dequeued=self.dequeued, df_start=self.df_start, df_end=self.df_end,
                                  down_end=self.down_end, ort_start=self.ort_start, ort_end=self.ort_end,
                                  synth_start=self.synth_start, synth_end=self.synth_end, up_ms=self.up_ms,
                                  queued=queued, ahead=pipe.output.size-len(x)))
            return dropped

        wrap(pipe.output, "append", enqueue)
        discard = pipe.output.discard

        def skip(n):
            count = discard(n)
            self.consumed += count
            return count

        wrap(pipe.output, "discard", skip)
        read = pipe.output.read

        def consume(out, n):
            count = read(out, n)
            self.reads.append((self.consumed, self.consumed+count, self.playout_start))
            self.consumed += count
            return count

        wrap(pipe.output, "read", consume)
        playout = pipe.playout

        def callback(*args):
            self.playout_start = perf_counter()
            if pipe.armed:
                self.callbacks.append(self.playout_start)
            return playout(*args)

        wrap(pipe, "playout", callback)

    def report(self, markers, positions, source_times, total_samples):
        if not self.hops:
            raise RuntimeError("No separated hops reached the output queue")
        ends = positions[1:] + [total_samples]
        capture = {end: t+(end-start)/RATE for start, end, t in zip(positions, ends, source_times)}
        hop_ends = [h["end"] for h in self.hops]
        read_ends = [r[1] for r in self.reads]
        rows = []
        for m in markers:
            pos = m["source_sample"]
            generated_pos = pos+self.hops[0]["fir"]
            hi, ri = bisect_right(hop_ends, generated_pos), bisect_right(read_ends, generated_pos)
            if hi == len(self.hops) or ri == len(self.reads) or self.reads[ri][0] > generated_pos:
                continue
            h = self.hops[hi]
            read_time = self.reads[ri][2]
            ci = bisect_right(positions, pos)-1
            source_time = source_times[ci] + (pos-positions[ci])/RATE
            arrived = capture[h["trigger"]]
            required48 = h["required"]*3 + h["df_delay"]
            df_boundary = ((required48+479)//480)*480
            # These indexed intervals telescope from this marker to the actual driving callback.
            periods = dict(fir_group=h["fir"], within_voxlock_hop=h["end"]-generated_pos,
                           voxlock_right_context=3*h["required"]-h["end"], df_model_delay=h["df_delay"],
                           df10_vox8_alignment=df_boundary-required48,
                           callback_packing=h["trigger"]-df_boundary)
            ms = {k:n*1000/RATE for k,n in periods.items()}
            previous = self.hops[hi-1] if hi else None
            prior_end = previous["queued"] if previous and previous["trigger"] == h["trigger"] else h["down_end"]
            next_index = bisect_right(self.callbacks, h["queued"])
            first_opportunity = min(read_time, self.callbacks[next_index]) if next_index < len(self.callbacks) else read_time
            ms.update(input_clock_residual=(arrived-source_time-(h["trigger"]-pos)/RATE)*1000,
                      capture_to_dequeue=(h["dequeued"]-arrived)*1000,
                      before_df=(h["df_start"]-h["dequeued"])*1000,
                      df_processing=(h["df_end"]-h["df_start"])*1000,
                      downsampling_and_dispatch=(h["down_end"]-h["df_end"])*1000,
                      prior_hop_same_input=(prior_end-h["down_end"])*1000,
                      ort_dispatch=(h["ort_start"]-prior_end)*1000,
                      voxlock_run=(h["ort_end"]-h["ort_start"])*1000,
                      to_synthesis=(h["synth_start"]-h["ort_end"])*1000,
                      synthesis=(h["synth_end"]-h["synth_start"])*1000,
                      postprocess_to_queue=(h["queued"]-h["synth_end"])*1000,
                      wait_next_render=(first_opportunity-h["queued"])*1000,
                      later_render_callbacks=(read_time-first_opportunity)*1000)
            elapsed = (read_time-source_time)*1000
            if abs(sum(ms.values())-elapsed)>1e-4:
                raise RuntimeError("Stage intervals do not close")
            stages = m.get("stages", {})
            rows.append(dict(source_sample=pos, clip=m["clip"], ms=ms, internal_ms=elapsed,
                             waveform_render_ms=stages.get("input_to_render_ms"), valid=m["valid"],
                             reader_ms=m.get("reader_callback_ms"), upsample_ms=h["up_ms"],
                             ahead_samples_at_enqueue=h["ahead"],
                             offset_in_output_hop=generated_pos-(hop_ends[hi-1] if hi else 0),
                             first_capture_ms=(capture[ends[ci]]-source_time)*1000,
                             subsequent_capture_ms=(arrived-capture[ends[ci]])*1000))
        if not rows:
            raise RuntimeError("No source samples reached render")
        # All hops after startup, irrespective of whether a speech marker happened in that phase.
        phases = sorted({int((-3*h["required"]-h["df_delay"]) % 480) for h in self.hops[1:]})
        per_hop = {name:distribution([(h[end]-h[start])*1000 for h in self.hops[1:]])
                   for name, start, end in (("voxlock_run","ort_start","ort_end"),
                                            ("synthesis","synth_start","synth_end"))}
        per_hop["df_processing"] = distribution(self.df_ms[1:])
        return dict(all_processing_ms=per_hop, marker_count=len(markers), traced=len(rows), phase_wait_ms=[n/48 for n in phases],
                    marker_ms={k:distribution([r["ms"][k] for r in rows]) for k in rows[0]["ms"]},
                    internal_ms=distribution([r["internal_ms"] for r in rows]),
                    internal_minus_waveform_ms=distribution([r["internal_ms"]-r["waveform_render_ms"]
                                for r in rows if r["waveform_render_ms"] is not None]),
                    upsample_ms=distribution([r["upsample_ms"] for r in rows]), markers=rows)
