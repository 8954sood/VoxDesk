use crate::{Config, model::Processor, portaudio::Stream};
use anyhow::{Context, Result, bail, ensure};
use crossbeam_queue::ArrayQueue;
use rtrb::{Consumer, RingBuffer};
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
const RAW_CAPACITY: usize = 4;
const DENOISED_CAPACITY: usize = 20;
// Capture positions survive overload so each stateful stage can reset exactly
// once at the discontinuity, while the VAC renderer keeps its completed audio.
#[derive(Default)]
struct InputMetadata {
    at: usize,
    df_start_frame: usize,
    epoch: u64,
}
impl InputMetadata {
    fn discontinuous(&self, expected: usize, last_epoch: u64) -> bool {
        self.at != expected || self.epoch != last_epoch
    }
}
struct Input {
    meta: InputMetadata,
    df_start: f64,
    df_end: f64,
    first: f64,
    samples: [f32; 480],
    raw: [f32; 480],
}
struct Output {
    first: f64,
    len: usize,
    pcm: [f32; crate::model::MAX_OUTPUT + 1],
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
#[derive(Default, Serialize)]
struct Playout {
    pub events: Vec<(usize, f64)>,
    /// (render start, generated start, length) for contiguous model audio only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spans: Option<Vec<(usize, usize, usize)>>,
    pub requested: usize,
    pub played: usize,
    pub starved: usize,
    pub stale: usize,
    pub underflows: u64,
    pub priming: usize,
    pub ending: usize,
    pub peak_queued: usize,
    pub recovered_quiet: usize,
    pub matched_silence: usize,
    pub buffered_frames: usize,
}
pub struct Render {
    meters: Option<Arc<crate::control::Meters>>,
    prefill: usize,
    reserve_limit: usize,
    age_limit: f64,
    cpu: bool,
    last_callback: Option<f64>,
    rx: Consumer<Output>,
    partial: Option<Output>,
    pos: usize,
    ready: bool,
    missing: usize,
    gap_frames: usize,
    silence_credit: Option<usize>,
    quiet_frames: usize,
    period: u32,
    finished: Arc<AtomicBool>,
    report: Playout,
    trace: Option<Vec<f32>>,
    max_trace: usize,
}
impl Render {
    pub fn fill(&mut self, dst: &mut [f32], channels: usize, underflow: bool) {
        self.fill_at(dst, channels, underflow, clock());
    }
    fn fill_at(&mut self, dst: &mut [f32], channels: usize, underflow: bool, now: f64) {
        let frames = dst.len() / channels;
        self.report.requested += frames;
        self.report.underflows += u64::from(underflow);
        if underflow && let Some(credit) = &mut self.silence_credit {
            *credit = 0;
        }
        self.report.peak_queued = self.report.peak_queued.max(self.rx.slots());
        dst.fill(0.);
        let mut n = 0;
        let delayed = self
            .last_callback
            .replace(now)
            .is_some_and(|last| now - last >= 2. * frames as f64 / 48000.);
        let mut repair_budget = if self.cpu && self.rx.slots() >= 10 {
            (frames / 4).max(frames.min(240))
        } else {
            frames / 4
        };
        let mut padding = 0;
        if self.prefill > 0 && (self.partial.is_some() || self.rx.peek().is_ok()) {
            padding = self.prefill.min(frames);
            self.prefill -= padding;
            self.report.buffered_frames += padding;
            n = padding;
        }
        while n < frames && self.prefill == 0 {
            if self.partial.is_none() {
                let Ok(block) = self.rx.pop() else { break };
                if block.len == 0 {
                    self.finished.store(true, Ordering::Release);
                    break;
                }
                self.quiet_frames = if self.missing > 0
                    && block.pcm[..block.len].iter().all(|x| x.abs() <= 0.00001)
                {
                    self.quiet_frames.saturating_add(block.len)
                } else {
                    0
                };
                self.pos = 0;
                self.partial = Some(block);
            }
            let block = self.partial.as_ref().unwrap();
            let mut age =
                now + self.period as f64 / 48000. - (block.first + self.pos as f64 / 48000.);
            // An inference stall has already inserted silence at the endpoint. Reclaim only
            // that time, only from entire quiet model hops, while later audio is available.
            // Checking the full hop keeps short consonants and within-word zero crossings intact.
            if self.missing > 0
                && repair_budget > 0
                && self.rx.slots() >= 2
                && age > 0.045
                && self.quiet_frames >= 2880
            {
                let trim = (block.len - self.pos).min(self.missing).min(repair_budget);
                age -= trim as f64 / 48000.;
                self.missing -= trim;
                self.pos += trim;
                repair_budget -= trim;
                self.report.recovered_quiet += trim;
                if self.pos == block.len {
                    self.partial = None;
                    continue;
                }
            }
            // Allow late speech to use only the time already lost to an actual underrun.
            // A separate hard limit still bounds stale output after prolonged loss of service.
            let deadline = self.age_limit + self.missing.min(9600) as f64 / 48000.;
            let late = age - deadline;
            let grace =
                self.cpu && self.ready && delayed && late <= frames.min(240) as f64 / 48000.;
            if late > 0. && !grace {
                if let Some(credit) = &mut self.silence_credit {
                    *credit = 0;
                }
                let dropped = if self.cpu {
                    ((late * 48000.).ceil() as usize).min(block.len - self.pos)
                } else {
                    block.len - self.pos
                };
                self.missing = self.missing.saturating_sub(dropped);
                self.report.stale += dropped;
                self.pos += dropped;
                if self.pos == block.len {
                    self.partial = None;
                    continue;
                }
                age -= dropped as f64 / 48000.;
            }
            if let Some(credit) = &mut self.silence_credit
                && *credit > 0
                && self.pos == 0
            {
                // A short callback already rendered these zeros. Only match them
                // inside the same uninterrupted, exactly silent run of model hops.
                if block.pcm[..block.len].iter().any(|&x| x != 0.) {
                    *credit = 0;
                } else if self.rx.slots() >= 2 {
                    // Leave a complete callback here and at least one later audio
                    // hop in the ring. The final ring slot can be an end marker.
                    let spare = block.len.saturating_sub(frames - n);
                    let matched = (*credit).min(spare);
                    *credit -= matched;
                    self.pos = matched;
                    age -= matched as f64 / 48000.;
                    self.report.matched_silence += matched;
                }
            }
            if n == padding
                && let Some(m) = &self.meters
            {
                m.latency_us.store(
                    ((age + padding as f64 / 48000.).max(0.) * 1e6) as u64,
                    Ordering::Relaxed,
                );
            }
            self.ready = true;
            let take = (frames - n).min(block.len - self.pos);
            if let Some(spans) = &mut self.report.spans {
                let generated = self.report.played + n - padding
                    + self.report.stale
                    + self.report.recovered_quiet
                    + self.report.matched_silence;
                spans.push((self.report.requested - frames + n, generated, take));
            }
            for (v, frame) in block.pcm[self.pos..self.pos + take]
                .iter()
                .zip(dst[n * channels..].chunks_exact_mut(channels))
            {
                frame.fill(*v);
            }
            self.pos += take;
            n += take;
            if self.pos == block.len {
                self.partial = None;
            }
        }
        if self.ready && n > padding && n < frames {
            self.prefill = (frames - n).min(
                self.reserve_limit
                    .saturating_sub(self.report.buffered_frames),
            );
        }
        self.report.priming += padding;
        self.report.played += n - padding;
        if n > 0 {
            self.gap_frames = 0;
        }
        if self.finished.load(Ordering::Relaxed) {
            self.report.ending += frames - n;
        } else if self.ready {
            self.report.starved += frames - n;
            if frames > n
                && let Some(credit) = &mut self.silence_credit
            {
                *credit = if self.gap_frames + frames - n >= 960 || self.missing > 0 || underflow {
                    0
                } else {
                    (*credit + frames - n).min(960)
                };
            }
            // A separate policy handles prolonged stalls, including a later quiet pause
            // if the delayed speech cannot be served at the original time.
            let previous = self.gap_frames;
            self.gap_frames += frames - n;
            if self.gap_frames >= 960 {
                let lost = if previous < 960 {
                    self.gap_frames
                } else {
                    frames - n
                };
                self.missing = (self.missing + lost).min(9600);
            }
        } else {
            self.report.priming += frames - padding;
        }
        if let Some(m) = &self.meters {
            m.output_power
                .store(crate::control::power(dst).to_bits(), Ordering::Relaxed);
            m.consumed.store(
                (self.report.played
                    + self.report.stale
                    + self.report.recovered_quiet
                    + self.report.matched_silence) as u64,
                Ordering::Relaxed,
            );
            m.requested
                .store(self.report.requested as u64, Ordering::Relaxed);
            if m.debug.load(Ordering::Relaxed) {
                m.played.store(self.report.played as u64, Ordering::Relaxed);

                m.starved_samples
                    .store(self.report.starved as u64, Ordering::Relaxed);
            }
            m.stale.store(self.report.stale as u64, Ordering::Relaxed);
            m.underflows
                .store(self.report.underflows, Ordering::Relaxed);
            if self.ready && n < frames {
                m.starves.fetch_add(1, Ordering::Relaxed);
            }
        }
        if let Some(trace) = &mut self.trace
            && trace.len() + frames <= self.max_trace
        {
            trace.extend(dst.chunks_exact(channels).map(|s| s[0]));
            self.report.events.push((trace.len() - 1, now));
        }
    }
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
fn capture(
    s: &Settings,
    stimulus: Option<&[f32]>,
    tx: &ArrayQueue<Input>,
    recover: bool,
    worker: thread::Thread,
    stop: &AtomicBool,
    meters: Option<&crate::control::Meters>,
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
    if s.managed {
        println!(
            "{}",
            serde_json::json!({"capture_opened":true,"period_frames":period})
        );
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
            // Common marker clock: arrival minus this packet, identical to the Python control.
            let first = now - count as f64 / 48000.;
            if s.trace {
                rec.last_packet_frames = count;
                rec.events.push((rec.frames, first));
                rec.device_qpc.push(
                    (!info.flags.timestamp_error && info.timestamp != 0)
                        .then_some(info.timestamp as f64 / 10_000_000.),
                );
            }
            if rec.frames != 0 && info.flags.data_discontinuity {
                rec.discontinuities += 1;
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
                    publish_input(tx, packet, recover)?;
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
fn publish_input(queue: &ArrayQueue<Input>, block: Input, recover: bool) -> Result<()> {
    if recover {
        queue.force_push(block);
    } else {
        queue
            .push(block)
            .map_err(|_| anyhow::anyhow!("Audio input ring full"))?;
    }
    Ok(())
}

fn next_input(queue: &ArrayQueue<Input>, expected: usize, recover: bool) -> Option<Input> {
    let mut block = queue.pop()?;
    if recover && block.meta.at != expected {
        // Keep this and two newer 10 ms blocks at most. Do not wait for input.
        let skip = queue.len().saturating_sub(2);
        for _ in 0..skip {
            if let Some(newer) = queue.pop() {
                block = newer;
            }
        }
    }
    Some(block)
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
) -> Result<Capture> {
    let mut df = crate::model::Denoiser::optional(cfg).context(crate::Fault::Denoise)?;
    let _audio_task = crate::scheduling::AudioTask::register(None);
    let rx = ArrayQueue::new(RAW_CAPACITY);
    let recover = s.managed;
    let worker = thread::current();
    thread::scope(|scope| {
        let mic = scope.spawn(|| {
            capture(s, stimulus, &rx, recover, worker, stop, meters).context(crate::Fault::Input)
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
                    expected = block.meta.at + 480;
                    if s.managed {
                        block.raw = block.samples;
                    }
                    let timed =
                        s.stage_timing || meters.is_some_and(|m| m.debug.load(Ordering::Relaxed));
                    if timed {
                        block.df_start = clock();
                    }
                    block.samples = crate::model::filter(&mut df, &block.samples, cfg.input_gain)
                        .context(crate::Fault::Denoise)?;
                    if timed {
                        block.df_end = clock();
                        if let Some(m) = meters {
                            m.df_us.fetch_max(
                                ((block.df_end - block.df_start) * 1e6) as u64,
                                Ordering::Relaxed,
                            );
                        }
                    }
                    publish_input(tx, block, recover)?;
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
    let (mut send_output, output) = RingBuffer::<Output>::new(20);
    let limit = settings.samples + 48000 * 2;
    let finished = Arc::new(AtomicBool::new(false));
    let mut control = settings.managed.then(crate::control::Control::new);
    if let Some(c) = &mut control {
        c.threads = cfg.threads;
    }
    let render = Render {
        meters: control.as_ref().map(|c| c.meters.clone()),
        prefill: if settings.chunk_ms <= 8 && !settings.fixed_buffer {
            settings.buffer_ms.min(5)
        } else {
            settings.buffer_ms
        } * 48,
        reserve_limit: settings.buffer_ms * 48,
        cpu: !cfg.gpu,
        last_callback: None,
        age_limit: 0.0995
            + (settings.buffer_ms + settings.chunk_ms.saturating_sub(8)) as f64 / 1000.,
        finished: finished.clone(),
        rx: output,
        partial: None,
        pos: 0,
        ready: false,
        missing: 0,
        gap_frames: 0,
        silence_credit: (settings.buffer_ms == 0 && settings.chunk_ms <= 8).then_some(0),
        quiet_frames: 0,
        period: settings.period,
        report: Playout {
            events: Vec::with_capacity(if settings.trace { limit / 48 + 4 } else { 0 }),
            spans: settings
                .stage_timing
                .then(|| Vec::with_capacity(limit / 48 + limit / 384 + 8)),
            ..Default::default()
        },
        trace: settings.trace.then(|| Vec::with_capacity(limit)),
        max_trace: limit,
    };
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
    if let Some(m) = &meters {
        crate::control::Meters::monitor(m);
    }
    let mut converter = crate::timing::ClockConverter::default();
    let mut converted_clock = false;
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
            )
        });
        let _audio_task = crate::scheduling::AudioTask::register((!cfg.gpu).then_some("caller"));
        let mut captured = 0usize;
        let mut expected = 0usize;
        let mut epoch = 0;
        let mut load = crate::timing::InputLoad::default();
        let mut segment_captured = 0usize;
        let mut segment_generated = 0usize;
        let mut generated = 0usize;
        let mut last = Instant::now();
        let processing = (|| -> Result<()> {
            while captured < settings.limit() {
                if settings.chunk_ms > 10
                    && captured % (settings.chunk_ms * 48) < 480
                    && input.len() < settings.chunk_ms.div_ceil(10)
                    && !source.is_finished()
                {
                    ensure!(
                        last.elapsed() < Duration::from_secs(3),
                        "Microphone clock stopped"
                    );
                    thread::park_timeout(Duration::from_millis(2));
                    continue;
                }
                if let Some(block) = next_input(&input, expected, recover) {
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
                        c.overloaded = load.sustained(block.first, c.input_discarded);
                        if c.overloaded && cfg.gpu {
                            return Err(anyhow::anyhow!("Sustained DirectML input loss")
                                .context(crate::Fault::Model));
                        }
                        c.input(
                            &block.raw,
                            captured,
                            cfg.result.parent().unwrap_or(std::path::Path::new(".")),
                            cfg.gpu,
                            generated,
                            input.len(),
                            block.first,
                        )?;
                    }
                    let taken = if settings.stage_timing { clock() } else { 0. };
                    captured += 480;
                    last = Instant::now();
                    processor.monitor_inference = meters
                        .as_ref()
                        .is_some_and(|m| m.debug.load(Ordering::Relaxed));
                    processor
                        .process(&block.samples, |pcm| {
                            let mut packet = Output {
                                first: block.first
                                    + ((generated - segment_generated) as f64
                                        - (captured - segment_captured - 480) as f64
                                        - (cfg.fir.len() - 1) as f64)
                                        / 48000.,
                                len: pcm.len(),
                                pcm: [0.; crate::model::MAX_OUTPUT + 1],
                            };
                            let ppm = meters
                                .as_ref()
                                .map_or(0, |m| m.drift_ppm.load(Ordering::Relaxed));
                            converted_clock |= ppm != 0;
                            if converted_clock {
                                packet.len = converter.convert(pcm, ppm as f64, &mut packet.pcm);
                            } else {
                                packet.pcm[..pcm.len()].copy_from_slice(pcm);
                            }
                            let published = if settings.stage_timing { clock() } else { 0. };
                            if recover && send_output.is_full() {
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
                            if let Some(c) = &mut control {
                                c.output(pcm, generated);
                            }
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
            pcm: [0.; crate::model::MAX_OUTPUT + 1],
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
        "packet_times":packet_times,"model_times":processor.model_times,"generated":generated,"inference_ms":processor.inference,"provider":if cfg.gpu{"DmlExecutionProvider"}else{"CPUExecutionProvider"}}),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
    #[test]
    fn playout_partitions_valid_silence_late_data_and_starvation() {
        let (mut tx, rx) = RingBuffer::new(3);
        let mut state = Render {
            meters: None,
            prefill: 0,
            reserve_limit: 0,
            cpu: true,
            last_callback: None,
            age_limit: 0.0995,
            rx,
            partial: None,
            pos: 0,
            ready: false,
            missing: 0,
            gap_frames: 0,
            silence_credit: Some(0),
            quiet_frames: 0,
            period: 240,
            finished: Arc::new(AtomicBool::new(false)),
            report: Playout::default(),
            trace: None,
            max_trace: 0,
        };
        let mut stereo = [1.; 8];
        state.fill_at(&mut stereo, 2, false, 1.);
        assert_eq!(state.report.priming, 4);
        let mut speech = [0.; crate::model::MAX_OUTPUT + 1];
        speech[..6].copy_from_slice(&[0., 1., 2., 3., 4., 5.]);
        for (first, len) in [(0., 10), (0.976, 6)] {
            assert!(
                tx.push(Output {
                    first,
                    len,
                    pcm: speech
                })
                .is_ok()
            );
        }
        state.fill_at(&mut stereo, 2, false, 1.);
        assert_eq!(stereo, [0., 0., 1., 1., 2., 2., 3., 3.]);
        assert_eq!(state.report.stale, 10);
        state.fill_at(&mut stereo, 2, true, 1.001);
        assert_eq!(stereo, [4., 4., 5., 5., 0., 0., 0., 0.]);
        assert_eq!(
            (
                state.report.played,
                state.report.starved,
                state.report.underflows
            ),
            (6, 2, 1)
        );
        assert!(
            tx.push(Output {
                first: 0.,
                len: 0,
                pcm: speech
            })
            .is_ok()
        );
        state.fill_at(&mut stereo, 2, false, 1.002);
        assert_eq!((state.report.starved, state.report.ending), (2, 4));
    }

    #[test]
    fn timely_24ms_inference_survives_32ms_chunks_and_10ms_callbacks() {
        let (mut tx, rx) = RingBuffer::new(20);
        let mut state = Render {
            meters: None,
            prefill: 0,
            reserve_limit: 0,
            cpu: true,
            last_callback: None,
            age_limit: 0.0995,
            rx,
            partial: None,
            pos: 0,
            ready: false,
            missing: 0,
            gap_frames: 0,
            silence_credit: Some(0),
            quiet_frames: 0,
            period: 480,
            finished: Arc::new(AtomicBool::new(false)),
            report: Playout::default(),
            trace: None,
            max_trace: 0,
        };
        let mut produced = 0;
        let mut next = 0.056;
        for i in 0..190 {
            let now = f64::from(i) * 0.01;
            while next <= now {
                for offset in [0, 384, 768, 1152] {
                    assert!(
                        tx.push(Output {
                            first: next - 0.056 + f64::from(offset) / 48000.,
                            len: 384,
                            pcm: [0.5; crate::model::MAX_OUTPUT + 1]
                        })
                        .is_ok()
                    );
                }
                produced += 1536;
                next += 0.032;
            }
            state.fill_at(&mut [0.; 480], 1, false, now);
        }
        assert!(state.report.played > 85000);
        assert_eq!(state.report.stale, 0);
        assert!(produced - state.report.played < 1536);
    }

    fn running_fast_render(rx: Consumer<Output>) -> Render {
        Render {
            meters: None,
            prefill: 0,
            reserve_limit: 0,
            cpu: true,
            last_callback: None,
            age_limit: 0.0995,
            rx,
            partial: None,
            pos: 0,
            ready: true,
            missing: 0,
            gap_frames: 0,
            silence_credit: Some(0),
            quiet_frames: 0,
            period: 240,
            finished: Arc::new(AtomicBool::new(false)),
            report: Playout::default(),
            trace: None,
            max_trace: 0,
        }
    }

    #[test]
    fn cpu_discards_only_the_expired_prefix_and_grants_one_late_callback() {
        let (mut tx, rx) = RingBuffer::new(8);
        let mut state = running_fast_render(rx);
        let pcm = std::array::from_fn(|i| (i + 1) as f32);
        let now = 1.0;
        // 9.5 samples over deadline -> exactly ten expired samples.
        let first = now + 0.005 - state.age_limit - 9.5 / 48000.;
        tx.push(Output {
            first,
            len: 384,
            pcm,
        })
        .ok()
        .unwrap();
        let mut out = [0.; 240];
        state.fill_at(&mut out, 1, false, now);
        assert_eq!(state.report.stale, 10);
        assert_eq!(out[..], pcm[10..250]);
        let (mut tx, rx) = RingBuffer::new(8);
        let mut state = running_fast_render(rx);
        state.last_callback = Some(now - 0.055);
        tx.push(Output {
            first: now + 0.005 - state.age_limit - 0.003,
            len: 384,
            pcm,
        })
        .ok()
        .unwrap();
        state.fill_at(&mut out, 1, false, now);
        assert_eq!(state.report.stale, 0);
        assert_eq!(out[..], pcm[..240]);
        state.fill_at(&mut out, 1, false, now + 0.005);
        assert!(state.report.stale > 0);
    }

    #[test]
    fn overloaded_input_retains_recent_contiguous_packets() {
        let q = ArrayQueue::new(4);
        for i in 0..7 {
            publish_input(
                &q,
                Input {
                    meta: InputMetadata {
                        at: i * 480,
                        df_start_frame: 0,
                        epoch: 0,
                    },
                    df_start: 0.,
                    df_end: 0.,
                    first: 0.,
                    samples: [0.; 480],
                    raw: [0.; 480],
                },
                true,
            )
            .unwrap();
        }
        for (i, expected) in [(4, 0), (5, 5 * 480), (6, 6 * 480)] {
            assert_eq!(next_input(&q, expected, true).unwrap().meta.at, i * 480);
        }
        assert!(q.is_empty());
    }

    #[test]
    fn ordinary_partial_shortage_cannot_shorten_later_audio() {
        let (mut tx, rx) = RingBuffer::new(8);
        let mut state = running_fast_render(rx);
        state.fill_at(&mut [0.; 240], 1, false, 0.055);
        assert_eq!(state.missing, 0);
        let mut voice = [0.; crate::model::MAX_OUTPUT + 1];
        voice[50] = 0.1;
        for pcm in [
            voice,
            [0.; crate::model::MAX_OUTPUT + 1],
            [0.; crate::model::MAX_OUTPUT + 1],
            [0.; crate::model::MAX_OUTPUT + 1],
            [0.; crate::model::MAX_OUTPUT + 1],
        ] {
            assert!(
                tx.push(Output {
                    first: 0.,
                    len: 240,
                    pcm
                })
                .is_ok()
            );
        }
        let mut block = [0.; 240];
        state.fill_at(&mut block, 1, false, 0.060);
        assert_eq!(block[50], 0.1);
        assert_eq!(state.report.recovered_quiet, 0);
        state.fill_at(&mut block, 1, false, 0.065);
        assert_eq!((state.report.recovered_quiet, state.missing), (0, 0));
        assert_eq!(state.report.stale, 0);
    }

    #[test]
    fn short_silence_gap_only_matches_exact_zeros_with_spare_audio() {
        for (blocks, level, expected) in [(3, 0., 144), (2, 0., 0), (3, 1e-12, 0)] {
            let (mut tx, rx) = RingBuffer::new(8);
            let mut state = running_fast_render(rx);
            state.report.spans = Some(Vec::new());
            let mut dst = [0.; 240];
            state.fill_at(&mut dst, 1, false, 0.020);
            for hop in 0..blocks {
                let mut pcm = [0.; crate::model::MAX_OUTPUT + 1];
                if hop == 0 {
                    pcm[40] = level;
                } else {
                    pcm[..384].fill(0.25);
                }
                assert!(
                    tx.push(Output {
                        first: 0.,
                        len: 384,
                        pcm
                    })
                    .is_ok()
                );
            }
            state.fill_at(&mut dst, 1, false, 0.025);
            assert_eq!(dst[40], level);
            state.fill_at(&mut dst, 1, false, 0.030);
            assert_eq!(dst.iter().position(|&x| x == 0.25), Some(144 - expected));
            assert_eq!(state.report.matched_silence, expected);
            assert_eq!(state.report.starved, 240);
            assert_eq!(state.report.stale, 0);
            assert_eq!(
                state.report.spans.as_ref().unwrap()[0],
                (240, expected, 240)
            );
        }
    }

    #[test]
    fn voiced_samples_survive_a_150ms_stall_and_latency_recovers_in_quiet_audio() {
        let (mut tx, rx) = RingBuffer::new(20);
        let mut state = Render {
            meters: None,
            prefill: 0,
            reserve_limit: 0,
            cpu: true,
            last_callback: None,
            age_limit: 0.0995,
            rx,
            partial: None,
            pos: 0,
            ready: false,
            missing: 0,
            gap_frames: 0,
            silence_credit: Some(0),
            quiet_frames: 0,
            period: 240,
            finished: Arc::new(AtomicBool::new(false)),
            report: Playout::default(),
            trace: None,
            max_trace: 0,
        };
        let mut generated = 0;
        let mut emitted_voice = 0;
        let mut heard_voice = 0;
        let mut second_voice_time = None;
        for tick in 0..650 {
            let now = f64::from(tick) * 0.005;
            if !(1.0..1.15).contains(&now) {
                for _ in 0..2 {
                    let first = f64::from(generated) / 48000.;
                    if first + 0.032 > now || tx.slots() == 0 {
                        break;
                    }
                    let active = (0.92..1.08).contains(&first) || (2.0..2.24).contains(&first);
                    let level = if active { 0.125 } else { 0. };
                    assert!(
                        tx.push(Output {
                            first,
                            len: 384,
                            pcm: [level; crate::model::MAX_OUTPUT + 1]
                        })
                        .is_ok()
                    );
                    if active {
                        emitted_voice += 384;
                    }
                    generated += 384;
                }
            }
            let mut dst = [0.; 240];
            state.fill_at(&mut dst, 1, false, now);
            let actual = dst.iter().filter(|&&v| v == 0.125).count();
            heard_voice += actual;
            if now > 1.8 && actual > 0 {
                second_voice_time.get_or_insert(now);
            }
        }
        assert_eq!(emitted_voice, heard_voice);
        assert_eq!(state.report.stale, 0);
        assert!(state.report.recovered_quiet > 4000);
        assert!(second_voice_time.unwrap() < 2.055);
    }
    #[test]
    fn reserve_inserts_exact_frames_and_preserves_voice_across_callbacks() {
        let (mut tx, rx) = RingBuffer::new(8);
        let mut render = running_fast_render(rx);
        render.ready = false;
        render.prefill = 240;
        render.reserve_limit = 480;
        for i in 0..4 {
            tx.push(Output {
                first: 1.,
                len: 384,
                pcm: [0.1 * (i + 1) as f32; crate::model::MAX_OUTPUT + 1],
            })
            .ok()
            .unwrap();
        }
        let mut dst = [0.; 160];
        render.fill_at(&mut dst, 1, false, 1.);
        assert_eq!(dst, [0.; 160]);
        render.fill_at(&mut dst, 1, false, 1.004);
        assert_eq!(dst[..80], [0.; 80]);
        assert_eq!(dst[80..], [0.1; 80]);
        assert_eq!(render.report.played, 80);
        assert_eq!(render.report.buffered_frames, 240);
        assert_eq!(render.report.starved, 0);
    }

    #[test]
    fn partial_shortage_adds_only_remaining_reserve_budget() {
        let (mut tx, rx) = RingBuffer::new(2);
        let mut render = running_fast_render(rx);
        render.reserve_limit = 260;
        render.report.buffered_frames = 240;
        tx.push(Output {
            first: 1.,
            len: 100,
            pcm: [0.2; crate::model::MAX_OUTPUT + 1],
        })
        .ok()
        .unwrap();
        render.fill_at(&mut [0.; 240], 1, false, 1.);
        assert_eq!(render.prefill, 20);
        assert_eq!(render.report.starved, 140);
    }
    #[test]
    fn driver_discontinuity_resets_state_even_on_an_exact_block_boundary() {
        let meta = InputMetadata {
            at: 480,
            epoch: 1,
            df_start_frame: 0,
        };
        assert!(meta.discontinuous(480, 0));
        assert!(!meta.discontinuous(480, 1));
        assert!(meta.discontinuous(0, 1));
    }
}
