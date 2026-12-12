use crate::{Config, model::Processor, portaudio::Stream};
use anyhow::{Context, Result, bail, ensure};
use crossbeam_queue::ArrayQueue;
use rtrb::RingBuffer;
use serde::{Deserialize, Serialize};
use std::{
    path::PathBuf,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use voxdesk_stream::{
    audio::*,
    meters::{InputQueues, QueueMeter},
};
use wasapi::{DeviceEnumerator, Direction, SampleType, TimingMode, WaveFormat};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryPerformanceCounter(out: *mut i64) -> i32;
    fn QueryPerformanceFrequency(out: *mut i64) -> i32;
}
pub(crate) fn clock() -> f64 {
    static FREQ: OnceLock<f64> = OnceLock::new();
    let hz = *FREQ.get_or_init(|| {
        let mut n = 0;

        unsafe { QueryPerformanceFrequency(&mut n) };
        n as f64
    });
    let mut t = 0;
    unsafe { QueryPerformanceCounter(&mut t) };
    t as f64 / hz
}
#[derive(Deserialize)]
pub struct Settings {
    pub microphone: String,
    #[serde(default)]
    pub microphone_id: String,
    pub output: String,
    pub portaudio: PathBuf,
    pub samples: usize,
    pub period: u32,
    #[serde(default)]
    pub capture_period: u32,
    #[serde(default)]
    pub trace: bool,
    #[serde(default)]
    pub managed: bool,
    #[serde(default)]
    pub stage_timing: bool,
    #[serde(default)]
    pub buffer_ms: usize,
    #[serde(default)]
    pub fixed_buffer: bool,
    #[serde(default)]
    pub chunk_ms: usize,
}
impl Settings {
    pub fn validate(&self, synthetic: bool) -> Result<()> {
        ensure!(
            (self.managed && !synthetic && self.samples == 0)
                || (self.samples >= 480
                    && self.samples.is_multiple_of(480)
                    && self.samples <= 48000 * 3600
                    && !self.managed),
            "Invalid stream duration"
        );
        ensure!(
            self.buffer_ms <= 60 && matches!(self.chunk_ms, 0 | 8 | 16 | 24 | 32 | 40 | 48),
            "Invalid buffering"
        );
        ensure!(
            !self.stage_timing || self.trace,
            "Stage timing requires a synthetic trace"
        );
        ensure!(self.capture_period <= 480, "Invalid microphone period");
        ensure!((48..=480).contains(&self.period), "Invalid VAC period");
        ensure!(
            self.output
                .trim()
                .to_lowercase()
                .ends_with("(virtual cable 1)"),
            "Select VAC Line 1 WDM-KS output"
        );
        ensure!(
            !self.trace || synthetic,
            "Waveform tracing requires a synthetic input file"
        );
        Ok(())
    }
}
impl Settings {
    fn limit(&self) -> usize {
        if self.managed {
            usize::MAX
        } else {
            self.samples
        }
    }
}
#[derive(Default, Serialize)]
struct Capture {
    pub events: Vec<(usize, f64)>,
    pub device_qpc: Vec<Option<f64>>,
    pub last_packet_frames: usize,
    pub stream_latency_hns: Option<i64>,
    pub valid_bits: u16,
    pub frames: usize,
    pub discontinuities: u64,
    pub peak_raw_blocks: usize,
    pub peak_denoised_blocks: usize,
    pub period: u32,
}
pub fn endpoint(name: &str, direction: Direction) -> Result<wasapi::Device> {
    let devices = DeviceEnumerator::new()?.get_device_collection(direction)?;
    let norm = |s: &str| s.split_whitespace().collect::<String>().to_lowercase();
    let mut result = None;
    for item in &devices {
        let dev = item?;
        if norm(&dev.get_friendlyname()?) == norm(name) {
            ensure!(result.is_none(), "Ambiguous audio endpoint {name}");
            result = Some(dev);
        }
    }
    result.with_context(|| format!("Missing endpoint {name}"))
}
#[derive(Clone, Copy)]
enum CaptureSample {
    Float,
    Int16,
    Int24,
    Int32,
}
impl CaptureSample {
    fn from_format(fmt: &WaveFormat) -> Result<Self> {
        match (fmt.get_subformat()?, fmt.get_bitspersample()) {
            (SampleType::Float, 32) => Ok(Self::Float),
            (SampleType::Int, 16) => Ok(Self::Int16),
            (SampleType::Int, 24) => Ok(Self::Int24),
            (SampleType::Int, 32) => Ok(Self::Int32),
            _ => bail!("Unsupported microphone sample format"),
        }
    }
    fn decode(self, b: &[u8]) -> f32 {
        match self {
            Self::Float => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Self::Int16 => i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.,
            Self::Int24 => i32::from_le_bytes([0, b[0], b[1], b[2]]) as f32 / 2147483648.,
            Self::Int32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2147483648.,
        }
    }
}

fn selected_microphone(s: &Settings) -> Result<wasapi::Device> {
    if s.microphone_id.is_empty() {
        return endpoint(&s.microphone, Direction::Capture);
    }
    let dev = DeviceEnumerator::new()?.get_device(&s.microphone_id)?;
    ensure!(
        dev.get_direction() == Direction::Capture,
        "Expected a capture endpoint"
    );
    ensure!(
        dev.get_state()? == wasapi::DeviceState::Active,
        "Microphone is disconnected"
    );
    Ok(dev)
}

fn publish_traced(
    queue: &ArrayQueue<Input>,
    block: Input,
    recover: bool,
    name: &str,
    meter: Option<&QueueMeter>,
) -> Result<()> {
    let at = block.meta.at;
    let outcome = publish_input(queue, block, recover);
    if let Some(m) = meter {
        let full = !matches!(outcome, Ok(false));
        m.publish(
            if full { queue.capacity() } else { queue.len() },
            at,
            (clock() * 1e6) as u64,
            full,
        );
    }
    outcome.map(|_| ()).with_context(|| {
        format!(
            "{name} input queue full at sample {at}, capacity={}, observed_us={}, consumer={}",
            queue.capacity(),
            (clock() * 1e6) as u64,
            meter.map(QueueMeter::snapshot).unwrap_or_default()
        )
    })
}
fn capture(
    s: &Settings,
    stimulus: Option<&[f32]>,
    tx: &ArrayQueue<Input>,
    recover: bool,
    worker: thread::Thread,
    stop: &AtomicBool,
    meters: Option<&crate::control::Meters>,
    queues: &InputQueues,
) -> Result<Capture> {
    let _audio_task = crate::scheduling::AudioTask::register(None);
    wasapi::initialize_mta().ok()?;
    let device = selected_microphone(s)?;
    let mut ac = device.get_iaudioclient()?;
    let mut format = ac.get_mixformat()?;
    let period;
    if format.get_samplespersec() == 48000 {
        period = if s.capture_period == 0 {
            ac.get_shared_mode_engine_period(&format)?.min
        } else {
            s.capture_period
        };
        ac.initialize_shared_audio_stream(&format, TimingMode::Events, period)?;
    } else {
        format = WaveFormat::new(32, 32, SampleType::Float, 48000, 1, None);
        let (default_hns, _) = ac.get_device_period()?;
        ac.initialize_client(
            &format,
            Direction::Capture,
            wasapi::StreamMode::EventsShared {
                autoconvert: true,
                buffer_duration_hns: default_hns,
            },
            None,
        )?;
        period = ((default_hns as f64 * 48000. / 1e7).round() as u32).max(1);
    }
    let sample = CaptureSample::from_format(&format)?;
    let event = ac.set_get_eventhandle()?;
    let stream = ac.get_audiocaptureclient()?;
    let bytes_per_frame = format.get_blockalign() as usize;
    let mut bytes = vec![0; ac.get_buffer_size()? as usize * bytes_per_frame];
    ac.start_stream()?;
    if let Some(m) = meters {
        m.capture_period.store(u64::from(period), Ordering::Release);
    }
    let trace_packets = if s.trace {
        s.samples / period as usize + 128
    } else {
        0
    };
    let mut rec = Capture {
        device_qpc: Vec::with_capacity(trace_packets),
        stream_latency_hns: ac.get_stream_latency().ok(),
        valid_bits: format.get_validbitspersample(),
        period,
        events: Vec::with_capacity(trace_packets),
        ..Default::default()
    };
    let mut packet = Input {
        meta: InputMetadata::default(),
        df_start: 0.,
        df_end: 0.,
        first: 0.,
        samples: [0.; 480],
        raw: [0.; 480],
    };
    let mut capture_clock = crate::timing::CaptureClock::default();
    let mut tap_gap = false;
    let mut offset = 0;
    let channels = usize::from(format.get_nchannels());
    let width = usize::from(format.get_bitspersample()) / 8;
    ensure!(
        channels > 0 && bytes_per_frame >= channels * width,
        "Invalid capture format"
    );
    while !stop.load(Ordering::Acquire) && rec.frames < s.limit() {
        event.wait_for_event(1500)?;
        while rec.frames < s.limit() && stream.get_next_packet_size()?.unwrap_or(0) > 0 {
            let (count, info) = stream.read_from_device(&mut bytes)?;
            let now = clock();
            if count == 0 {
                break;
            }
            let count = count as usize;
            let qpc = (!info.flags.timestamp_error && info.timestamp != 0)
                .then_some(info.timestamp as f64 / 10_000_000.);
            let (first, valid_qpc) = capture_clock.first(
                (!info.flags.timestamp_error).then_some(info.index),
                count,
                qpc,
                now,
                info.flags.data_discontinuity,
            );
            if s.trace {
                rec.last_packet_frames = count;
                // Keep historical callback-to-reader measurements comparable.
                rec.events.push((rec.frames, now - count as f64 / 48000.));
                rec.device_qpc.push(valid_qpc);
            }
            if rec.frames != 0 && info.flags.data_discontinuity {
                rec.discontinuities += 1;
                tap_gap = true;
                ensure!(s.managed, "WASAPI capture discontinuity");
                if let Some(m) = meters {
                    m.capture_gaps.fetch_add(1, Ordering::Relaxed);
                }
                offset = 0;
            }
            for i in 0..count.min(s.limit() - rec.frames) {
                let position = rec.frames + i;
                if offset == 0 {
                    packet.meta.at = position;
                    packet.meta.epoch = rec.discontinuities;
                    packet.first = first + i as f64 / 48000.;
                }
                let b = i * bytes_per_frame;
                let v = match stimulus {
                    Some(x) => x[position],
                    None if info.flags.silent => 0.,
                    None => {
                        (0..channels)
                            .map(|ch| sample.decode(&bytes[b + ch * width..]))
                            .sum::<f32>()
                            / channels as f32
                    }
                };
                ensure!(v.is_finite(), "Nonfinite input");
                packet.samples[offset] = v;
                offset += 1;
                if offset == 480 {
                    if let Some(m) = meters {
                        m.taps.push(
                            voxdesk_stream::recording::Endpoint::Mic,
                            packet.meta.at,
                            packet.first,
                            &packet.samples,
                            1,
                            tap_gap,
                        );
                    }
                    tap_gap = false;
                    let measure =
                        s.stage_timing || meters.is_some_and(|m| m.debug.load(Ordering::Relaxed));
                    publish_traced(
                        tx,
                        packet,
                        recover,
                        "raw_capture",
                        measure.then_some(&queues.raw),
                    )?;
                    rec.peak_raw_blocks = rec.peak_raw_blocks.max(tx.len());
                    worker.unpark();
                    offset = 0;
                    packet = Input {
                        meta: InputMetadata::default(),
                        df_start: 0.,
                        df_end: 0.,
                        first: 0.,
                        samples: [0.; 480],
                        raw: [0.; 480],
                    };
                }
            }
            rec.frames += count.min(s.limit() - rec.frames);
            if let Some(m) = meters {
                m.captured.store(rec.frames as u64, Ordering::Relaxed);
            }
        }
    }
    ac.stop_stream()?;
    Ok(rec)
}
// Run the 10 ms denoiser independently of delayed GPU submissions. Neither the microphone
// thread nor the WDM-KS callback waits for a model or a Python lock.
fn denoise(
    cfg: &Config,
    s: &Settings,
    stimulus: Option<&[f32]>,
    tx: &ArrayQueue<Input>,
    separator: thread::Thread,
    stop: &AtomicBool,
    meters: Option<&crate::control::Meters>,
    queues: &InputQueues,
) -> Result<Capture> {
    let mut df = crate::model::Denoiser::optional(cfg).context(crate::Fault::Denoise)?;
    let _audio_task = crate::scheduling::AudioTask::register(None);
    let rx = ArrayQueue::new(RAW_CAPACITY);
    let recover = s.managed;
    let worker = thread::current();
    thread::scope(|scope| {
        let mic = scope.spawn(|| {
            capture(s, stimulus, &rx, recover, worker, stop, meters, queues)
                .context(crate::Fault::Input)
        });
        let mut peak = 0;
        let result = (|| -> Result<()> {
            let mut frames = 0;
            let mut expected = 0;
            let mut df_start_frame = 0;
            let mut epoch = 0;
            while frames < s.limit() && !stop.load(Ordering::Acquire) {
                if let Some(mut block) = next_input(&rx, expected, recover) {
                    if block.meta.discontinuous(expected, epoch) {
                        epoch = block.meta.epoch;
                        if let Some(filter) = &mut df {
                            filter.reset().context(crate::Fault::Denoise)?;
                        }
                        df_start_frame = block.meta.at;
                    }
                    block.meta.df_start_frame = df_start_frame;
                    block.meta.filtered_at = frames;
                    expected = block.meta.at + 480;
                    if s.managed {
                        block.raw = block.samples;
                    }
                    let timed =
                        s.stage_timing || meters.is_some_and(|m| m.debug.load(Ordering::Relaxed));
                    if timed {
                        block.df_start = clock();
                        queues.raw.enter((block.df_start * 1e6) as u64);
                    }
                    block.samples = crate::model::filter(&mut df, &block.samples, cfg.input_gain)
                        .context(crate::Fault::Denoise)?;
                    if timed {
                        block.df_end = clock();
                        queues.raw.finish((block.df_end * 1e6) as u64);
                        if let Some(m) = meters {
                            m.df_us.fetch_max(
                                ((block.df_end - block.df_start) * 1e6) as u64,
                                Ordering::Relaxed,
                            );
                        }
                    }
                    publish_traced(
                        tx,
                        block,
                        recover,
                        "post_df3",
                        timed.then_some(&queues.denoised),
                    )?;
                    peak = peak.max(tx.len());
                    separator.unpark();
                    frames += 480;
                    if let Some(m) = meters {
                        m.filtered.store(frames as u64, Ordering::Relaxed);
                    }
                } else if mic.is_finished() {
                    break;
                } else {
                    thread::park_timeout(Duration::from_millis(10));
                }
            }
            Ok(())
        })();
        if result.is_err() {
            stop.store(true, Ordering::Release);
        }
        let capture = mic
            .join()
            .map_err(|_| anyhow::anyhow!("Capture thread terminated"))?;
        result?;
        let mut record = capture?;
        record.peak_denoised_blocks = peak;
        Ok(record)
    })
}
pub fn run(cfg: &Config, settings: &Settings, stimulus: Option<&[f32]>) -> Result<()> {
    ensure!(
        stimulus.is_none_or(|s| s.len() == settings.samples),
        "Incorrect stimulus duration"
    );
    let input = ArrayQueue::new(DENOISED_CAPACITY);
    let recover = settings.managed;
    let (mut send_output, output) = RingBuffer::<Output>::new(OUTPUT_CAPACITY);
    let limit = settings.samples + 48000 * 2;
    let finished = Arc::new(AtomicBool::new(false));
    let mut control = settings.managed.then(|| {
        crate::control::Control::new(
            cfg.result
                .parent()
                .unwrap_or(std::path::Path::new("."))
                .to_owned(),
        )
    });
    if let Some(c) = &mut control {
        c.threads = cfg.threads;
    }
    let render = Render::new(
        PlaybackConfig {
            period: settings.period,
            chunk_ms: settings.chunk_ms,
            buffer_ms: settings.buffer_ms,
            fixed_buffer: settings.fixed_buffer,
            trace: settings.trace,
            stage_timing: settings.stage_timing,
        },
        output,
        finished.clone(),
        control.as_ref().map(|c| c.meters.clone()),
        limit,
    );
    wasapi::initialize_mta().ok()?;
    selected_microphone(settings).context(crate::Fault::Input)?;
    let stream = Stream::open(
        &settings.portaudio,
        &settings.output,
        settings.period,
        render,
    )
    .context(crate::Fault::Output)?;
    if settings.managed {
        println!(r#"{{"initializing":"model"}}"#);
    }
    let mut processor = Processor::new(cfg).context(crate::Fault::Model)?;
    if settings.managed {
        println!(r#"{{"initializing":"device"}}"#);
    }
    stream.start().context(crate::Fault::Output)?;
    let worker = thread::current();
    let stop = AtomicBool::new(false);
    let mut packet_times = Vec::with_capacity(if settings.stage_timing {
        settings.samples / 384 + 2
    } else {
        0
    });
    let meters = control.as_ref().map(|c| c.meters.clone());
    let test_queues = InputQueues::default();
    let queues = meters.as_ref().map_or(&test_queues, |m| &m.queues);
    if let Some(c) = &mut control {
        c.start_monitor();
    }
    let mut converter = crate::timing::ClockConverter::default();
    let (cap, generated) = thread::scope(|scope| -> Result<_> {
        let source = scope.spawn(|| {
            denoise(
                cfg,
                settings,
                stimulus,
                &input,
                worker,
                &stop,
                meters.as_deref(),
                queues,
            )
        });
        let _audio_task = crate::scheduling::AudioTask::register((!cfg.gpu).then_some("caller"));
        let mut lookahead: Option<Input> = None;
        let mut captured = 0usize;
        let mut expected = 0usize;
        let mut epoch = 0;
        let mut pipeline_load = crate::timing::InputLoad::default();
        let mut inference_load = crate::timing::InputLoad::default();
        let mut output_waits = 0;
        let mut segment_captured = 0usize;
        let mut segment_generated = 0usize;
        let mut generated = 0usize;
        let mut last = Instant::now();
        let processing = (|| -> Result<()> {
            while captured < settings.limit() {
                if lookahead.is_none()
                    && crate::timing::waiting_for_chunk(settings.chunk_ms, captured, input.len())
                    && !source.is_finished()
                {
                    ensure!(
                        last.elapsed() < Duration::from_secs(3),
                        "Microphone clock stopped"
                    );
                    thread::park_timeout(Duration::from_millis(2));
                    continue;
                }
                if let Some(block) = lookahead
                    .take()
                    .or_else(|| next_input(&input, expected, recover))
                {
                    if block.meta.discontinuous(expected, epoch) {
                        epoch = block.meta.epoch;
                        processor
                            .restart_after_gap(cfg, block.meta.at - block.meta.df_start_frame)?;
                        converter = Default::default();
                        segment_captured = captured;
                        segment_generated = generated;
                        if let Some(c) = &mut control {
                            c.input_discarded += block.meta.at - expected;
                            c.input_overflows += 1;
                        }
                    }
                    expected = block.meta.at + 480;
                    if let Some(c) = &mut control {
                        let now = clock();
                        let starves = c.meters.starves.load(Ordering::Relaxed);
                        let depth = input.len();
                        c.overloaded =
                            pipeline_load.sustained(now, block.meta.at, starves, depth, 0);
                        let model_overload = inference_load.sustained(
                            now,
                            block.meta.filtered_at,
                            starves,
                            depth,
                            output_waits,
                        );
                        if model_overload && cfg.gpu {
                            return Err(anyhow::anyhow!("Sustained DirectML input loss")
                                .context(crate::Fault::Model));
                        }
                        c.input(
                            &block.raw,
                            captured,
                            cfg.gpu,
                            generated,
                            input.len(),
                            block.first,
                        );
                    }
                    let timed = settings.stage_timing
                        || meters
                            .as_ref()
                            .is_some_and(|m| m.debug.load(Ordering::Relaxed));
                    let taken = if timed { clock() } else { 0. };
                    if timed {
                        queues.denoised.enter((taken * 1e6) as u64);
                    }
                    if processor.can_batch() && !input.is_empty() {
                        lookahead = next_input(&input, expected, recover);
                    }
                    processor.batch_ahead = lookahead
                        .as_ref()
                        .is_some_and(|next| !next.meta.discontinuous(expected, epoch));
                    captured += 480;
                    last = Instant::now();
                    processor.monitor_inference = meters
                        .as_ref()
                        .is_some_and(|m| m.debug.load(Ordering::Relaxed));
                    processor
                        .process(&block.samples, captured == settings.limit(), |pcm| {
                            let mut packet = Output {
                                first: block.first
                                    + ((generated - segment_generated) as f64
                                        - (captured - segment_captured - 480) as f64
                                        - cfg.synthesis_delay() as f64)
                                        / 48000.,
                                len: pcm.len(),
                                pcm: [0.; MAX_OUTPUT + 1],
                            };
                            let ppm = meters
                                .as_ref()
                                .map_or(0, |m| m.drift_ppm.load(Ordering::Relaxed));
                            converter.convert(pcm, ppm as f64, &mut packet);
                            let published = if settings.stage_timing { clock() } else { 0. };
                            if recover && send_output.is_full() {
                                output_waits += 1;
                                // Preserve the completed hop and leave the device callback free.
                                let until = Instant::now() + Duration::from_secs(1);
                                while send_output.is_full() {
                                    if Instant::now() >= until {
                                        return Err(anyhow::anyhow!("VAC output clock stopped")
                                            .context(crate::Fault::Output));
                                    }
                                    thread::sleep(Duration::from_millis(1));
                                }
                            }
                            let packet_len = packet.len;
                            send_output
                                .push(packet)
                                .map_err(|_| anyhow::anyhow!("Render ring full"))?;
                            generated += pcm.len();
                            if let Some(m) = &meters {
                                m.published.fetch_add(packet_len as u64, Ordering::Relaxed);
                                m.generated.store(generated as u64, Ordering::Relaxed);
                            }
                            if settings.stage_timing {
                                packet_times.push((
                                    generated,
                                    captured,
                                    block.df_start,
                                    block.df_end,
                                    taken,
                                    published,
                                ));
                            }
                            Ok(())
                        })
                        .map_err(|err| {
                            if err.is::<crate::Fault>() {
                                err
                            } else {
                                err.context(crate::Fault::Model)
                            }
                        })?;
                    if timed {
                        queues.denoised.finish((clock() * 1e6) as u64);
                    }
                    if let Some(c) = &mut control
                        && c.meters.debug.load(Ordering::Relaxed)
                    {
                        c.meters.model_us.fetch_max(
                            std::mem::take(&mut processor.peak_inference_us),
                            Ordering::Relaxed,
                        );
                        let micros = last.elapsed().as_micros() as u64;
                        c.max_processor_us = c.max_processor_us.max(micros);
                        c.slow_blocks += u64::from(micros > 10_000);
                    }
                } else if source.is_finished() {
                    break;
                } else {
                    ensure!(
                        last.elapsed() < Duration::from_secs(3),
                        "Microphone clock stopped"
                    );
                    thread::park_timeout(Duration::from_millis(20));
                }
            }
            Ok(())
        })();
        stop.store(true, Ordering::Release);
        let result = source
            .join()
            .map_err(|_| anyhow::anyhow!("Capture thread terminated"))?;
        processing?;
        let cap = result?;
        ensure!(captured == settings.samples, "Incomplete capture");
        Ok((cap, generated))
    })?;
    send_output
        .push(Output {
            first: 0.,
            len: 0,
            pcm: [0.; MAX_OUTPUT + 1],
        })
        .map_err(|_| anyhow::anyhow!("Render ring full at end of stream"))?;
    let deadline = Instant::now() + Duration::from_secs(1);
    while !finished.load(Ordering::Acquire) {
        ensure!(
            Instant::now() < deadline,
            "VAC output stopped before the separated tail"
        );
        thread::sleep(Duration::from_millis(1));
    }
    let render = stream.finish();
    if let Some(trace) = &render.trace {
        crate::write_floats(&cfg.result.with_extension("render.f32"), trace)?;
    }
    serde_json::to_writer(
        std::fs::File::create(&cfg.result)?,
        &serde_json::json!({"capture":cap,"render":render.report,
        "paired_inference_calls":processor.paired_calls,"raw_queue":queues.raw.snapshot(),"denoised_queue":queues.denoised.snapshot(),
        "packet_times":packet_times,"model_times":processor.model_times,"generated":generated,"inference_ms":processor.inference,"provider":if cfg.gpu{"DmlExecutionProvider"}else{"CPUExecutionProvider"}}),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_input_queue_reports_the_blocked_consumer_and_keeps_its_drop_policy() {
        let queues = InputQueues::default();
        for (name, capacity, meter) in [
            ("raw_capture", RAW_CAPACITY, &queues.raw),
            ("post_df3", DENOISED_CAPACITY, &queues.denoised),
        ] {
            let queue = ArrayQueue::new(capacity);
            let block = |at| Input {
                meta: InputMetadata {
                    at,
                    ..Default::default()
                },
                df_start: 0.,
                df_end: 0.,
                first: 0.,
                samples: [0.; 480],
                raw: [0.; 480],
            };
            meter.enter(2_000);
            for i in 0..capacity {
                publish_traced(&queue, block(i * 480), false, name, Some(meter)).unwrap();
            }
            let at = capacity * 480;
            let error = publish_traced(&queue, block(at), false, name, Some(meter)).unwrap_err();
            assert!(error.to_string().contains(name));
            assert_eq!(queue.pop().unwrap().meta.at, 0); // Strict probes kept the oldest input.
            publish_traced(&queue, block(at), true, name, Some(meter)).unwrap();
            publish_traced(&queue, block(at + 480), true, name, Some(meter)).unwrap();
            assert_eq!(queue.pop().unwrap().meta.at, 960); // Managed recovery replaced one block.
            meter.finish(42_000);
            let report = meter.snapshot();
            assert_eq!(report["full"], 2);
            assert_eq!(report["last_full"]["sample"], at + 480);
            assert_eq!(report["last_full"]["consumer_start_us"], 2_000);
            assert_eq!(report["last_full"]["consumer_finish_us"], 0);
            assert_eq!(report["peak_service_us"], 40_000);
        }
    }

    #[test]
    fn native_capture_format_preserves_integer_sign_and_scale() {
        assert_eq!(CaptureSample::Int16.decode(&[0, 128]), -1.);
        assert_eq!(CaptureSample::Int24.decode(&[0, 0, 128]), -1.);
        assert_eq!(CaptureSample::Int24.decode(&[0, 0, 64]), 0.5);
        assert_eq!(CaptureSample::Int32.decode(&[0, 0, 0, 192]), -0.5);
        assert_eq!(CaptureSample::Float.decode(&0.125_f32.to_le_bytes()), 0.125);
    }
    #[test]
    fn managed_capture_requires_vac_disables_synthetic_tracing_and_has_no_time_limit() {
        let mut settings: Settings=serde_json::from_str(r#"{"microphone":"USB microphone","output":"Line Out (Virtual Cable 1)","portaudio":"portaudio.dll","samples":0,"period":240,"managed":true}"#).unwrap();
        assert!(settings.validate(false).is_ok());
        assert_eq!(settings.limit(), usize::MAX);
        assert!(settings.validate(true).is_err());
        settings.trace = true;
        assert!(settings.validate(false).is_err());
        settings.trace = false;
        settings.output = "Other virtual device".into();
        assert!(settings.validate(false).is_err());
    }
}
