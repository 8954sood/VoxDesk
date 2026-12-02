//! Deterministic discrete-event harness for the 8 ms managed audio path.
mod oracle;
mod scenario;
use anyhow::{Context, Result, bail, ensure};
use crossbeam_queue::ArrayQueue;
use oracle::Oracle;
use rtrb::RingBuffer;
use scenario::*;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    fs::File,
    io::{BufWriter, Write},
    sync::{Arc, atomic::AtomicBool},
};
use voxdesk_stream::{
    audio::*,
    telemetry::Latest,
    timing::{ClockConverter, Drift, GpuHopBudget, InputLoad, PublicationTiming},
};

struct Clock {
    nominal: u64,
    remainder: u64,
    denominator: u64,
    next: u64,
    random: Rng,
}
impl Clock {
    fn new(seed: u64) -> Self {
        Self {
            nominal: 0,
            remainder: 0,
            denominator: 0,
            next: 0,
            random: Rng::new(seed),
        }
    }
    fn schedule(&mut self, frames: usize, ppm: i32, jitter: u32) {
        let divisor = 48000 * (1_000_000 + ppm as i64) as u64;
        if self.denominator != divisor {
            self.remainder = 0;
            self.denominator = divisor;
        }
        let step = frames as u64 * SECOND * 1_000_000 + self.remainder;
        self.nominal += step / divisor;
        self.remainder = step % divisor;
        self.next = (self.nominal + self.random.below(jitter) * 1000).max(self.next + 1);
    }
}

fn marker(at: usize, quiet: usize) -> f32 {
    if at % 48000 < quiet * 48 {
        0.
    } else {
        ((at % 65521) + 1) as f32 / 65536.
    }
}
fn input(at: usize, epoch: u64, first: f64) -> Input {
    Input {
        meta: InputMetadata {
            at,
            df_start_frame: 0,
            filtered_at: 0,
            epoch,
        },
        first,
        df_start: 0.,
        df_end: 0.,
        samples: [0.; 480],
        raw: [0.; 480],
    }
}

struct Message {
    sent: u64,
    value: Value,
}
#[derive(Default)]
struct Wire {
    writer: Option<BufWriter<File>>,
    status: Latest<Message>,
    progress: Latest<Message>,
    resume: Option<u64>,
    dropped: usize,
    delayed: usize,
    coalesced: usize,
}
impl Wire {
    fn write(&mut self, mut message: Message, due: u64) -> Result<()> {
        if let Some(w) = &mut self.writer {
            message.value["sampled_at"] = json!(message.sent as f64 / SECOND as f64);
            writeln!(
                w,
                "{}",
                json!({"sent_ns":message.sent,"ns":due,"message":message.value})
            )?;
        }
        Ok(())
    }
    fn advance(&mut self, now: u64) -> Result<()> {
        if let Some(due) = self.resume
            && now >= due
        {
            self.resume = None;
            let mut retained = [self.status.take(), self.progress.take()];
            retained.sort_by_key(|x| x.as_ref().map(|m| m.sent));
            for msg in retained.into_iter().flatten() {
                self.write(msg, due)?;
            }
        }
        Ok(())
    }
    fn send(
        &mut self,
        cfg: &Scenario,
        now: u64,
        progress: bool,
        make: impl FnOnce() -> Value,
    ) -> Result<()> {
        self.advance(now)?;
        if cfg.active(Stage::IpcDrop, now).is_some() {
            self.dropped += 1;
        } else if let Some(delay) = cfg.active(Stage::IpcDelay, now) {
            let slot = if progress {
                &self.progress
            } else {
                &self.status
            };
            let value = if self.writer.is_some() {
                make()
            } else {
                Value::Null
            };
            self.coalesced += usize::from(slot.publish(Message { sent: now, value }));
            self.resume = Some(delay.end());
            self.delayed += 1;
        } else if self.writer.is_some() {
            self.write(
                Message {
                    sent: now,
                    value: make(),
                },
                now,
            )?;
        }
        Ok(())
    }
}

fn simulate(cfg: &Scenario, ipc_trace: Option<File>) -> Result<Value> {
    cfg.validate()?;
    let end = cfg.seconds * SECOND;
    let raw = ArrayQueue::new(RAW_CAPACITY);
    let trace = cfg.pipeline_trace.as_ref();
    let delay = trace.filter(|_| !cfg.gpu).map(|t| t.filter_delay_frames);
    let recovery_policy = RecoveryPolicy::for_cpu_filter(cfg.chunk_ms, delay);
    let denoised = FilteredInputQueue::new(recovery_policy);
    let (mut tx, rx) = RingBuffer::new(OUTPUT_CAPACITY);
    let mut render = Render::new(
        PlaybackConfig {
            recovery: recovery_policy,
            period: cfg.output_period,
            buffer_ms: cfg.buffer_ms,
            chunk_ms: cfg.chunk_ms,
            fixed_buffer: cfg.fixed_buffer,
            trace: false,
            stage_timing: true,
        },
        rx,
        Arc::new(AtomicBool::new(false)),
        None,
        0,
    );
    let mut capture_clock = voxdesk_stream::timing::CaptureClock::default();
    let mut processed = 0;
    let mut mic = Clock::new(cfg.seed);
    let mut vac = Clock::new(cfg.seed ^ 0x9e3779b9);
    let mut rng = Rng::new(cfg.seed ^ 0x85ebca6b);
    let mut packet = 0;
    mic.schedule(cfg.packet_frames[0], 0, cfg.capture_jitter_us);
    let mut ppm = cfg.output_ppm;
    let mut rate_changes = cfg.clock_changes.iter().peekable();
    vac.schedule(cfg.output_period as usize, ppm, cfg.output_jitter_us);
    let period = cfg.output_period as usize;
    let mut stereo = vec![0.; period * 2];
    let mut mono = vec![0.; period];
    let mut drift = Drift::default();
    let mut converter = ClockConverter::default();
    let mut publication =
        PublicationTiming::with_cpu_filter_delay(delay, recovery_policy, cfg.output_period);
    let mut publication_budget = 0;
    let mut pipeline_load = InputLoad::default();
    let mut inference_load = InputLoad::default();
    let mut output_waits = 0;
    let mut epoch = 0;
    let mut source = 0;
    let mut captured = 0;
    let mut missing_packet = false;
    let mut partial = input(0, 0, 0.);
    let mut offset = 0;
    let mut df_job: Option<Input> = None;
    let mut df_due = NEVER;
    let mut filtered = 0u64;
    let mut df_expected = 0;
    let mut df_epoch = 0;
    let mut df_start_frame = 0;
    let mut job: Option<(usize, f64)> = None;
    let mut hop_start = 0;
    let mut hop_budget = GpuHopBudget::default();
    let mut df_costs = trace.into_iter().flat_map(|t| t.denoise.costs());
    let mut measured_hops = trace.into_iter().flat_map(|t| t.inference.costs());
    let mut hop_costs = cfg
        .inference_trace_us
        .as_deref()
        .unwrap_or_default()
        .iter()
        .cycle();
    let mut next_hop = |now| {
        let cost = measured_hops
            .next()
            .or_else(|| hop_costs.next())
            .map(|&us| u64::from(us))
            .unwrap_or_else(|| {
                u64::from(cfg.inference_us[0])
                    + rng.below(cfg.inference_us[1] - cfg.inference_us[0])
            });
        cfg.completion(Stage::Inference, now, cost * 1000)
    };
    let mut inference_due = NEVER;
    let mut expected = 0;
    let mut last_epoch = 0;
    let mut resets = 0;
    let mut discarded = 0;
    let mut carry = VecDeque::<f32>::with_capacity(864);
    let mut hop_source = 0;
    let mut source_end = 0;
    let mut pending = VecDeque::<(usize, usize, Output)>::new();
    let initial_input = trace.map_or(384, |t| t.first_input_frames);
    let initial_output = trace.map_or(384, |t| t.first_output_frames);
    let mut filter_delay = trace.map_or(0, |t| t.filter_delay_frames);
    let fir_delay = trace.map_or(0, |t| t.fir_delay_frames);
    let mut required_input = initial_input + filter_delay;
    let mut hop_frames = initial_output;
    let mut blocked_since = None;
    let mut overload_seen = false;
    let mut health = 500 * MS;
    let mut last_status = None;
    let mut generated = 0u64;
    let mut oracle = Oracle::default();
    let mut wire = Wire {
        writer: ipc_trace.map(BufWriter::new),
        ..Default::default()
    };
    let mut recovery = vec![None; cfg.faults.len()];
    let mut output_gap = false;
    let mut skipped_output = 0usize;
    let mut previous_callback = 0;
    let mut max_callback_interval = 0;
    let mut windows = Vec::new();
    let mut terminal = None;
    let mut stopped_at = end;
    let mut max_queued = 0;
    let mut gap = 0;
    let mut max_gap = 0;
    'events: loop {
        // Tie order is part of the fixture: capture, denoise, publish, render, monitor.
        let now = mic
            .next
            .min(vac.next)
            .min(df_due)
            .min(inference_due)
            .min(health);
        if now > end {
            break;
        }
        let seconds = now as f64 / SECOND as f64;
        if now == mic.next {
            let frames = cfg.packet_frames[packet];
            if cfg.active(Stage::Microphone, now).is_some() {
                missing_packet = true;
                offset = 0;
            } else {
                let (first, _) = capture_clock.first(
                    Some(source as u64),
                    frames,
                    Some(sample_time(source) as f64 / SECOND as f64),
                    seconds,
                    missing_packet,
                );
                if missing_packet {
                    epoch += 1;
                    missing_packet = false;
                    drift = Drift::default();
                }
                for i in 0..frames {
                    if offset == 0 {
                        partial.meta.at = source + i;
                        partial.meta.epoch = epoch;
                        partial.first = first + i as f64 / 48000.;
                    }
                    partial.samples[offset] = marker(source + i, cfg.quiet_ms_per_second);
                    offset += 1;
                    if offset == 480 {
                        publish_input(
                            &raw,
                            std::mem::replace(&mut partial, input(0, epoch, 0.)),
                            true,
                        )?;
                        offset = 0;
                    }
                }
                captured += frames;
            }
            source += frames;
            packet = (packet + 1) % cfg.packet_frames.len();
            mic.schedule(cfg.packet_frames[packet], 0, cfg.capture_jitter_us);
        }
        if now == df_due {
            let mut block = df_job.take().unwrap();
            if block.meta.discontinuous(df_expected, df_epoch) {
                df_epoch = block.meta.epoch;
                df_start_frame = block.meta.at;
            }
            block.meta.df_start_frame = df_start_frame;
            block.meta.filtered_at = filtered as usize;
            df_expected = block.meta.at + 480;
            filtered += 480;
            denoised.publish(block, true)?;
            df_due = NEVER;
        }
        if df_job.is_none() {
            if let Some(block) = next_input(&raw, df_expected, true) {
                df_job = Some(block);
                let cost = df_costs.next().copied().unwrap_or(cfg.denoise_us);
                df_due = cfg.completion(Stage::Denoise, now, u64::from(cost) * 1000);
            }
        }
        if now == inference_due {
            if pending.is_empty() {
                let (block_at, block_first) = job.context("inference completion without input")?;
                if cfg.gpu && hop_budget.exceeded((now - hop_start) as f64 / MS as f64) {
                    terminal = Some("gpu_hop_budget");
                    stopped_at = now;
                    break;
                }
                let mut samples = [0.; MAX_OUTPUT];
                let hop = &mut samples[..hop_frames];
                for (i, v) in hop.iter_mut().enumerate() {
                    *v = carry.pop_front().unwrap();
                    ensure!(
                        *v == marker(hop_source + i, cfg.quiet_ms_per_second),
                        "input timeline mismatch at {}",
                        hop_source + i
                    );
                }
                let mut out = Output {
                    first: block_first
                        + (hop_source as f64 - block_at as f64 - fir_delay as f64) / 48000.,
                    len: hop_frames,
                    pcm: [0.; MAX_OUTPUT + 1],
                };
                let correction = drift.ppm.round();
                converter.convert(hop, correction, &mut out);
                pending.push_back((hop_source, hop_frames, out));
                hop_source += hop_frames;
                hop_frames = 384;
                required_input =
                    hop_frames + filter_delay + trace.map_or(0, |t| t.lookahead_frames);
            }
            while !tx.is_full() && !pending.is_empty() {
                let (start, source_frames, block) = pending.pop_front().unwrap();
                ensure!(start >= source_end, "overlapping source hops");
                source_end = start + source_frames;
                oracle.submit(&block, start, source_frames);
                let first = block.first;
                tx.push(block).ok().context("unexpected full output ring")?;
                publication_budget =
                    publication.observe(seconds, first, drift.observed_ppm.map(f64::round));
                generated += source_frames as u64;
                blocked_since = None;
            }
            if pending.is_empty() {
                if carry.len() >= required_input && !denoised.superseded(expected) {
                    hop_start = now;
                    inference_due = next_hop(now);
                } else {
                    job = None;
                    inference_due = NEVER;
                }
            } else {
                if blocked_since.is_none() {
                    output_waits += 1;
                }
                let blocked = *blocked_since.get_or_insert(now);
                if now - blocked >= SECOND {
                    terminal = Some("vac_output_timeout");
                    stopped_at = now;
                    break;
                }
                inference_due = now + MS;
            }
        }
        while inference_due == NEVER
            && !voxdesk_stream::timing::waiting_for_chunk(cfg.chunk_ms, processed, denoised.len())
        {
            if let Some(block) = denoised.next(expected, true) {
                if block.meta.discontinuous(expected, last_epoch) {
                    ensure!(block.meta.at >= expected, "input sequence reversed");
                    discarded += block.meta.at - expected;
                    resets += 1;
                    carry.clear();
                    hop_source = block.meta.at;
                    let since_df_reset = block.meta.at - block.meta.df_start_frame;
                    filter_delay =
                        trace.map_or(0, |t| t.filter_delay_frames.saturating_sub(since_df_reset));
                    hop_frames = initial_output;
                    required_input = initial_input + filter_delay;
                    converter = ClockConverter::default();
                }
                processed += 480;
                last_epoch = block.meta.epoch;
                expected = block.meta.at + 480;
                let shortages = render.report.starved as u64;
                let depth = denoised.len();
                overload_seen |=
                    pipeline_load.sustained(seconds, block.meta.at, shortages, depth, 0);
                let model_overload = inference_load.sustained(
                    seconds,
                    block.meta.filtered_at,
                    shortages,
                    depth,
                    output_waits,
                );
                if cfg.gpu && model_overload {
                    terminal = Some("sustained_gpu_input_loss");
                    stopped_at = now;
                    break 'events;
                }
                carry.extend(block.samples);
                if carry.len() >= required_input {
                    hop_start = now;
                    inference_due = next_hop(now);
                    job = Some((block.meta.at, block.first));
                }
                if last_status.is_none_or(|at| now - at >= 100 * MS) {
                    wire.send(cfg, now, false, || json!({"state":"running"}))?;
                    last_status = Some(now);
                }
            } else {
                break;
            }
        }
        if now == vac.next {
            if cfg.active(Stage::Output, now).is_some() {
                skipped_output += period;
                output_gap = true
            } else {
                max_callback_interval = max_callback_interval.max(now - previous_callback);
                previous_callback = now;
                let start = render.report.requested;
                render.fill_at(&mut stereo, 2, output_gap, seconds);
                for (sample, pair) in mono.iter_mut().zip(stereo.chunks_exact(2)) {
                    ensure!(pair[0] == pair[1], "VAC channel mismatch at {now} ns");
                    *sample = pair[0];
                }
                output_gap = false;
                let spans = render.report.spans.as_mut().unwrap();
                oracle.verify(&mono, start, spans, seconds, |source_frame| {
                    for (i, f) in cfg.faults.iter().enumerate() {
                        if !matches!(f.stage, Stage::IpcDelay | Stage::IpcDrop)
                            && recovery[i].is_none()
                            && now >= f.end()
                            && sample_time(source_frame) >= f.end()
                        {
                            recovery[i] = Some((now - f.end()) as f64 / MS as f64);
                        }
                    }
                })?;
                // Measure gaps from provenance; real captured silence counts as valid audio.
                let mut cursor = start;
                for &(at, _, len) in spans.iter() {
                    gap += at - cursor;
                    max_gap = max_gap.max(gap);
                    gap = 0;
                    cursor = at + len;
                }
                gap += start + period - cursor;
                max_gap = max_gap.max(gap);
                spans.clear();
                let r = &render.report;
                oracle.retire(
                    r.played + r.stale + r.recovered_quiet + r.reserve_released + r.matched_silence,
                );
            }
            while rate_changes.peek().is_some_and(|c| c.at_ms * MS <= now) {
                ppm = rate_changes.next().unwrap().ppm;
            }
            vac.schedule(cfg.output_period as usize, ppm, cfg.output_jitter_us);
        }
        if now == health {
            drift.observe(
                seconds,
                captured as u64,
                render.report.requested as u64,
                (render.report.callback_age_us * 48 / 1000) as usize,
                PublicationTiming::target_age(
                    render.report.reserve_target,
                    publication_budget,
                    cfg.output_period,
                ),
            );
            wire.send(cfg,now,true,||json!({"progress":{"capture":captured,"denoise":filtered,"model":generated,"output":render.report.requested}}))?;
            if now % (60 * SECOND) == 0 {
                windows.push(
                    json!({"at_s":now/SECOND, "queue_frames":render.pending_frames(),
                    "starved_frames":render.report.starved, "stale_frames":render.report.stale,
                    "reserve_target_frames":render.report.reserve_target,"observed_ppm":drift.observed_ppm, "correction_ppm":drift.ppm.round(),
                    "max_callback_age_ms":oracle.window_age_ms}),
                );
                oracle.window_age_ms = 0.;
            }
            health += 500 * MS;
        }
        max_queued = max_queued.max(
            oracle.submitted
                - render.report.played
                - render.report.stale
                - render.report.recovered_quiet
                - render.report.reserve_released
                - render.report.matched_silence,
        );
    }
    wire.advance(stopped_at)?;
    if let Some(mut w) = wire.writer {
        writeln!(w, "{}", json!({"end_ns":stopped_at}))?;
        w.flush()?;
    }
    ensure!(
        generated <= filtered && filtered <= captured as u64,
        "pipeline produced more source frames than it received"
    );
    let retained = render.pending_frames();
    let r = &render.report;
    ensure!(
        oracle.checked == r.played && r.played + r.starved + r.priming + r.ending == r.requested,
        "VAC output partition mismatch"
    );
    ensure!(
        oracle.submitted
            == r.played
                + r.stale
                + r.recovered_quiet
                + r.reserve_released
                + r.matched_silence
                + retained,
        "published PCM conservation failed"
    );
    // Conservative loss bound includes silent input too. Starvation is
    // budgeted separately because a late voiced frame may still be played.
    // Count source-rate frames still owned by the pipeline at the cutoff.
    // A converted hop keeps ownership of its original source frames until publication.
    let in_flight = offset
        + 480 * (raw.len() + usize::from(df_job.is_some()) + denoised.len())
        + carry.len()
        + pending.iter().map(|(_, frames, _)| frames).sum::<usize>();
    let unpublished = source
        .checked_sub(generated as usize + in_flight)
        .context("published and pending frames exceed source timeline")?;
    let lost_frames = unpublished + r.stale + r.recovered_quiet;
    let played_fraction = r.played as f64 / (r.requested + skipped_output).max(1) as f64;
    Ok(
        json!({"lost_frames":lost_frames,"played_fraction":played_fraction,"scenario":cfg,"elapsed_ms":stopped_at as f64/MS as f64,"terminal":terminal,
        "mic_frames":captured,"missing_mic_frames":source-captured,"pending_source_frames":in_flight,"unpublished_lost_frames":unpublished,"missed_output_frames":skipped_output,
        "minute_windows":windows,"max_callback_interval_ms":max_callback_interval as f64/MS as f64,"input_gap_frames":discarded,"input_resets":resets,
        "sustained_load":overload_seen,"model_frames":generated,"published_frames":oracle.submitted,
        "retained_frames":retained,"peak_queued_frames":max_queued,"render":r,"verified_frames":oracle.checked,
        "max_callback_age_ms":oracle.max_age_ms,"max_gap_frames_including_startup":max_gap,
        "first_post_fault_audio_ms":recovery,"observed_ppm":drift.observed_ppm,"correction_ppm":drift.ppm,
        "ipc_coalesced":wire.coalesced,"ipc_dropped":wire.dropped,"ipc_delayed":wire.delayed}),
    )
}

fn check_quality(cfg: &Scenario, report: &Value) -> Result<()> {
    if let Some(q) = &cfg.quality {
        ensure!(
            report["terminal"].is_null()
                && report["lost_frames"].as_u64().unwrap() <= q.max_lost_frames as u64
                && report["render"]["starved"].as_u64().unwrap() <= q.max_starved_frames as u64
                && report["max_callback_age_ms"].as_f64().unwrap() <= q.max_age_ms
                && report["played_fraction"].as_f64().unwrap() >= q.min_played_fraction,
            "audio quality budget exceeded (see JSON report and scenario limits)"
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut scenario = None;
    let mut seconds = None;
    let mut seed = None;
    let mut buffer_ms = None;
    let mut trace = None;
    let mut inference_trace = None;
    let mut pipeline_trace = None;
    while let Some(arg) = args.next() {
        if arg == "--help" {
            println!(
                "audio_sim [--scenario FILE.json] [--seconds 1..86400] [--seed N] [--buffer-ms 0..60] [--ipc-trace FILE.jsonl] [--inference-trace FILE.json | --pipeline-trace FILE.json]"
            );
            return Ok(());
        }
        let value = args.next().context("missing option value")?;
        match arg.as_str() {
            "--scenario" => scenario = Some(value),
            "--seconds" => seconds = Some(value.parse()?),
            "--seed" => seed = Some(value.parse()?),
            "--buffer-ms" => buffer_ms = Some(value.parse()?),
            "--ipc-trace" => trace = Some(value),
            "--inference-trace" => inference_trace = Some(value),
            "--pipeline-trace" => pipeline_trace = Some(value),
            _ => bail!("unknown option {arg}"),
        }
    }
    let mut cfg: Scenario = match scenario {
        Some(p) => serde_json::from_reader(File::open(p)?)?,
        None => Default::default(),
    };
    if let Some(s) = seconds {
        cfg.seconds = s
    }
    if let Some(s) = seed {
        cfg.seed = s
    }
    if let Some(ms) = buffer_ms {
        cfg.buffer_ms = ms;
    }
    if let Some(path) = inference_trace {
        cfg.inference_trace_us = Some(serde_json::from_reader(File::open(path)?)?);
    }
    if let Some(path) = pipeline_trace {
        cfg.pipeline_trace = Some(serde_json::from_reader(File::open(path)?)?);
    }
    cfg.validate()?;
    let output = trace
        .map(|p| File::create_new(&p).with_context(|| format!("cannot create {p}")))
        .transpose()?;
    let report = simulate(&cfg, output)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    check_quality(&cfg, &report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_supported_playout_settings_meet_clean_stream_budgets() {
        for chunk_ms in [8, 16, 24, 32, 40, 48] {
            for fixed_buffer in [false, true] {
                for gpu in [false, true] {
                    for buffer_ms in 0..=60 {
                        let cfg = Scenario {
                            seconds: 1,
                            chunk_ms,
                            buffer_ms,
                            fixed_buffer,
                            gpu,
                            quality: Some(QualityLimits {
                                max_lost_frames: 0,
                                max_starved_frames: 384,
                                max_age_ms: (chunk_ms + buffer_ms + 24) as f64,
                                min_played_fraction: 0.87,
                            }),
                            ..Default::default()
                        };
                        let report = simulate(&cfg, None).unwrap();
                        check_quality(&cfg, &report).unwrap_or_else(|e| panic!("{e} {report}"));
                    }
                }
            }
        }
    }

    proptest::proptest! {
        #![proptest_config(proptest::test_runner::Config::with_cases(96))]
        #[test]
        fn randomized_schedules_preserve_pcm_and_reserve_bounds(
            ms in 0usize..=60, chunk in 1usize..=6, gpu in proptest::bool::ANY,
            fixed in proptest::bool::ANY, period in 48u32..=480, jitter in 0u32..=30000,
            packets in proptest::collection::vec(1usize..=1920,1..6), seed in proptest::num::u64::ANY
        ) {
            let cfg=Scenario {seconds:2, seed, gpu, buffer_ms:ms,chunk_ms:8*chunk,
                fixed_buffer:fixed, output_period:period, capture_jitter_us:jitter,
                output_jitter_us:jitter, packet_frames:packets, ..Default::default()};
            let report=simulate(&cfg,None).unwrap();
            proptest::prop_assert!(report["terminal"].is_null());
            let render=&report["render"];
            proptest::prop_assert!(render["reserve_held"].as_u64().unwrap() <= render["reserve_target"].as_u64().unwrap());
            proptest::prop_assert!(render["reserve_target"].as_u64().unwrap() <= ms as u64*48);
        }
    }

    #[test]
    fn cpu_under_sustained_pressure_stays_on_cpu_and_recovers_latest_input() {
        for chunk_ms in [8, 16, 24, 32, 40, 48] {
            let cfg = Scenario {
                seconds: 5,
                chunk_ms,
                inference_us: [15000, 15000],
                ..Default::default()
            };
            let r = simulate(&cfg, None).unwrap();
            assert!(r["terminal"].is_null() && r["sustained_load"] == true);
            assert!(
                r["input_resets"].as_u64().unwrap() > 0
                    && r["verified_frames"].as_u64().unwrap() > 48000
            );
        }
    }

    #[test]
    fn dual_stage_replay_accounts_for_startup_and_filter_work() {
        let mut cfg = Scenario {
            seconds: 1,
            pipeline_trace: Some(PipelineTrace {
                denoise: StageTrace {
                    startup_us: vec![],
                    steady_us: vec![1000],
                },
                inference: StageTrace {
                    startup_us: vec![],
                    steady_us: vec![3500],
                },
                first_input_frames: 769,
                first_output_frames: 552,
                lookahead_frames: 214,
                filter_delay_frames: 216,
                fir_delay_frames: 62,
            }),
            ..Default::default()
        };
        let clean = simulate(&cfg, None).unwrap();
        // By the last completed (990 ms) input, the native processor has
        // emitted a 552-frame first block and 121 regular 384-frame hops.
        assert_eq!(clean["model_frames"], 552 + 121 * 384);
        cfg.pipeline_trace.as_mut().unwrap().denoise.steady_us = vec![500, 25000];
        let slow = simulate(&cfg, None).unwrap();
        assert!(slow["model_frames"].as_u64() < clean["model_frames"].as_u64());
        cfg.pipeline_trace
            .as_mut()
            .unwrap()
            .denoise
            .steady_us
            .clear();
        assert!(cfg.validate().is_err());
        cfg.pipeline_trace
            .as_mut()
            .unwrap()
            .denoise
            .steady_us
            .push(0);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn quality_failure_is_independent_of_pcm_conservation() {
        let cfg = Scenario {
            seconds: 2,
            quality: Some(QualityLimits {
                max_lost_frames: 0,
                max_starved_frames: 0,
                max_age_ms: 1.,
                min_played_fraction: 1.,
            }),
            ..Default::default()
        };
        let report = simulate(&cfg, None).unwrap();
        assert!(check_quality(&cfg, &report).is_err());
    }
    #[test]
    fn missing_microphone_frames_fail_quality_even_without_a_later_hop() {
        let mut cfg = Scenario {
            seconds: 2,
            quality: Some(QualityLimits {
                max_lost_frames: 0,
                max_starved_frames: usize::MAX,
                max_age_ms: 1000.,
                min_played_fraction: 0.,
            }),
            ..Default::default()
        };
        let clean = simulate(&cfg, None).unwrap();
        check_quality(&cfg, &clean).unwrap();
        for start in [210, 1970] {
            cfg.faults = vec![Fault {
                stage: Stage::Microphone,
                at_ms: start,
                duration_ms: 30,
            }];
            let r = simulate(&cfg, None).unwrap();
            assert_eq!(r["missing_mic_frames"], 1440);
            assert_eq!(r["unpublished_lost_frames"], 1440);
            assert_eq!(r["lost_frames"], 1440);
            assert!(check_quality(&cfg, &r).is_err());
        }
    }

    #[test]
    fn output_pause_at_end_preserves_pending_tail() {
        let cfg = Scenario {
            faults: vec![Fault {
                stage: Stage::Output,
                at_ms: 9980,
                duration_ms: 20,
            }],
            ..Default::default()
        };
        let report = simulate(&cfg, None).unwrap();
        assert_eq!(report["terminal"], Value::Null);
        assert_eq!(report["verified_frames"], report["render"]["played"]);
        assert_eq!(report["input_resets"], 0);
        assert_eq!(report["render"]["stale"], 0);
        assert!(report["retained_frames"].as_u64().unwrap() > 0);
    }

    #[test]
    fn seeded_faults_reproduce_and_audio_resumes() {
        let mut cfg: Scenario =
            serde_json::from_str(include_str!("scenarios/interruptions.json")).unwrap();
        let first = simulate(&cfg, None).unwrap();
        assert_eq!(first, simulate(&cfg, None).unwrap());
        assert!(
            first["first_post_fault_audio_ms"].as_array().unwrap()[..4]
                .iter()
                .all(Value::is_number)
        );
        assert!(first["input_resets"].as_u64().unwrap() > 0);
        assert!(
            first["ipc_coalesced"].as_u64().unwrap() > 0
                && first["ipc_dropped"].as_u64().unwrap() > 0
                && first["ipc_delayed"].as_u64().unwrap() > 0
        );
        cfg.seed += 1;
        assert_ne!(
            first["first_post_fault_audio_ms"],
            simulate(&cfg, None).unwrap()["first_post_fault_audio_ms"]
        );
    }

    #[test]
    fn gpu_budget_and_stopped_output_report_terminal_causes() {
        let mut cfg = Scenario {
            gpu: true,
            inference_us: [9000, 9000],
            ..Default::default()
        };
        for chunk_ms in [8, 16, 24, 32, 40, 48] {
            cfg.chunk_ms = chunk_ms;
            assert_eq!(simulate(&cfg, None).unwrap()["terminal"], "gpu_hop_budget");
        }
        cfg.chunk_ms = 8;
        cfg.gpu = false;
        cfg.faults.push(Fault {
            stage: Stage::Output,
            at_ms: 1000,
            duration_ms: 3000,
        });
        assert_eq!(
            simulate(&cfg, None).unwrap()["terminal"],
            "vac_output_timeout"
        );
    }

    #[test]
    fn delayed_or_lost_status_is_independent_of_audio_in_this_transport() {
        let mut cfg: Scenario =
            serde_json::from_str(include_str!("scenarios/interruptions.json")).unwrap();
        let dropped = simulate(&cfg, None).unwrap();
        cfg.faults
            .retain(|f| !matches!(f.stage, Stage::IpcDrop | Stage::IpcDelay));
        let delivered = simulate(&cfg, None).unwrap();
        assert_eq!(dropped["render"], delivered["render"]);
        assert_eq!(dropped["verified_frames"], delivered["verified_frames"]);
    }

    #[test]
    fn drifting_output_clock_changes_published_sample_count() {
        let cfg = Scenario {
            seconds: 190,
            output_ppm: 500,
            ..Default::default()
        };
        let report = simulate(&cfg, None).unwrap();
        assert_eq!(report["terminal"], Value::Null);
        assert!(report["correction_ppm"].as_f64().unwrap() > 0.);
        assert!(
            report["published_frames"].as_u64().unwrap() > report["model_frames"].as_u64().unwrap()
        );
    }

    #[test]
    fn equivalent_cpu_and_gpu_pcm_use_the_same_playout_policy() {
        let mut cfg: Scenario =
            serde_json::from_str(include_str!("scenarios/interruptions.json")).unwrap();
        let cpu = simulate(&cfg, None).unwrap();
        cfg.gpu = true;
        let gpu = simulate(&cfg, None).unwrap();
        assert_eq!(gpu["terminal"], Value::Null);
        assert_eq!(cpu["render"], gpu["render"]);
    }

    #[test]
    fn upstream_queue_loss_does_not_trigger_gpu_fallback() {
        let cfg = Scenario {
            gpu: true,
            denoise_us: 15000,
            ..Default::default()
        };
        let r = simulate(&cfg, None).unwrap();
        assert!(r["input_gap_frames"].as_u64().unwrap() > 0);
        assert_eq!(r["sustained_load"], true);
        assert_eq!(r["terminal"], Value::Null);
    }

    #[test]
    fn persistent_inference_pressure_recovers_before_ten_seconds() {
        let cfg = Scenario {
            gpu: true,
            inference_us: [1000, 18000],
            ..Default::default()
        };
        let r = simulate(&cfg, None).unwrap();
        assert_eq!(r["terminal"], "sustained_gpu_input_loss");
        assert!(r["elapsed_ms"].as_f64().unwrap() < 5000.);
    }

    #[test]
    fn jitter_extremes_and_a_one_ms_stall_preserve_pcm_order() {
        let cfg = Scenario {
            capture_jitter_us: 30000,
            output_jitter_us: 30000,
            packet_frames: vec![1, 144, 960],
            faults: vec![Fault {
                stage: Stage::Inference,
                at_ms: 10,
                duration_ms: 1,
            }],
            ..Default::default()
        };
        assert_eq!(simulate(&cfg, None).unwrap()["terminal"], Value::Null);
    }
}
