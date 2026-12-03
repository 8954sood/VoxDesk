//! Shared input queue and VAC playout policies. The host supplies the callback timestamp.
use crate::meters::{Meters, OutputExpiry, power};
use anyhow::Result;
use crossbeam_queue::ArrayQueue;
use rtrb::Consumer;
use serde::Serialize;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
pub const OUTPUT_CAPACITY: usize = 20;
const QUIET_RECOVERY_AGE_S: f64 = 0.045;
pub struct PlaybackConfig {
    pub period: u32,
    pub buffer_ms: usize,
    pub chunk_ms: usize,
    pub fixed_buffer: bool,
    pub trace: bool,
    pub stage_timing: bool,
}
pub const FFT: usize = 512;
pub const HOP: usize = 128;
const ADVANCE: usize = 312;
const END: usize = ADVANCE + HOP;
pub const MAX_OUTPUT: usize = 3 * (END - FFT / 2);

pub const RAW_CAPACITY: usize = 4;
pub const DENOISED_CAPACITY: usize = 20;
// Capture positions survive overload so each stateful stage can reset exactly
// once at the discontinuity, while the VAC renderer keeps its completed audio.
#[derive(Default)]
pub struct InputMetadata {
    pub at: usize,
    pub df_start_frame: usize,
    pub filtered_at: usize,
    pub epoch: u64,
}
impl InputMetadata {
    pub fn discontinuous(&self, expected: usize, last_epoch: u64) -> bool {
        self.at != expected || self.epoch != last_epoch
    }
}
pub struct Input {
    pub meta: InputMetadata,
    pub df_start: f64,
    pub df_end: f64,
    pub first: f64,
    pub samples: [f32; 480],
    pub raw: [f32; 480],
}
pub struct Output {
    pub first: f64,
    pub len: usize,
    pub pcm: [f32; MAX_OUTPUT + 1],
}
/// Returns whether managed recovery evicted a block. Strict probes fail on full.
pub fn publish_input(queue: &ArrayQueue<Input>, block: Input, recover: bool) -> Result<bool> {
    if recover {
        return Ok(queue.force_push(block).is_some());
    }
    queue
        .push(block)
        .map_err(|_| anyhow::anyhow!("Audio input ring full"))?;
    Ok(false)
}

pub fn next_input(queue: &ArrayQueue<Input>, expected: usize, recover: bool) -> Option<Input> {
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

#[derive(Default, Serialize)]
pub struct Playout {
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
    pub reserve_target: usize,
    pub reserve_held: usize,
    pub reserve_released: usize,
}
#[derive(Default)]
struct Reserve {
    floor: usize,
    limit: usize,
    target: usize,
    refill: bool,
    inserted: usize,
    shrink_after: f64,
}
impl Reserve {
    fn shortage(&mut self, frames: usize, now: f64) {
        self.target = (self.target + frames.min(96)).min(self.limit);
        self.refill = self.target > 0;
        self.shrink_after = now + 2.;
    }
}

pub struct Render {
    meters: Option<Arc<Meters>>,
    prefill: usize,
    reserve: Reserve,
    age_limit: f64,
    last_callback: Option<f64>,
    rx: Consumer<Output>,
    partial: Option<Output>,
    pos: usize,
    ready: bool,
    /// Silence inserted by a long shortage that can extend the deadline for late speech.
    missing: usize,
    /// Inserted silence still recoverable in a quiet pause once old speech expires.
    quiet_debt: usize,
    gap_frames: usize,
    silence_credit: Option<usize>,
    quiet_frames: usize,
    period: u32,
    finished: Arc<AtomicBool>,
    pub report: Playout,
    pub trace: Option<Vec<f32>>,
    max_trace: usize,
}
impl Render {
    pub fn new(
        settings: PlaybackConfig,
        output: Consumer<Output>,
        finished: Arc<AtomicBool>,
        meters: Option<Arc<Meters>>,
        limit: usize,
    ) -> Self {
        let initial = if settings.chunk_ms <= 8 && !settings.fixed_buffer {
            settings.buffer_ms.min(5)
        } else {
            settings.buffer_ms
        } * 48;
        let adaptive = settings.chunk_ms <= 8 && !settings.fixed_buffer;
        Self {
            meters,
            prefill: initial,
            reserve: Reserve {
                floor: initial,
                target: if adaptive { initial } else { 0 },
                limit: if adaptive { settings.buffer_ms * 48 } else { 0 },
                ..Default::default()
            },
            last_callback: None,
            age_limit: 0.0995
                + (settings.buffer_ms + settings.chunk_ms.saturating_sub(8)) as f64 / 1000.,
            finished,
            rx: output,
            partial: None,
            pos: 0,
            ready: false,
            missing: 0,
            quiet_debt: 0,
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
        }
    }
    /// Snapshot retained PCM without advancing the consumer.
    pub fn pending_frames(&mut self) -> usize {
        let partial = self.partial.as_ref().map_or(0, |b| b.len - self.pos);
        let slots = self.rx.slots();
        let chunk = self
            .rx
            .read_chunk(slots)
            .expect("single consumer owns available slots");
        let (a, b) = chunk.as_slices();
        partial + a.iter().chain(b).map(|packet| packet.len).sum::<usize>()
    }

    pub fn fill_at(&mut self, dst: &mut [f32], channels: usize, underflow: bool, now: f64) {
        let frames = dst.len() / channels;
        self.report.requested += frames;
        self.report.underflows += u64::from(underflow);
        if underflow && let Some(credit) = &mut self.silence_credit {
            *credit = 0;
        }
        self.report.peak_queued = self.report.peak_queued.max(self.rx.slots());
        dst.fill(0.);
        let mut n = 0;
        let interval = self.last_callback.replace(now).map(|last| now - last);
        let delayed = interval.is_some_and(|dt| dt >= 2. * frames as f64 / 48000.);
        let mut expiry: Option<OutputExpiry> = None;
        let mut repair_budget = if self.rx.slots() >= 10 {
            (frames / 4).max(frames.min(240))
        } else {
            frames / 4
        };
        if self.reserve.refill && (self.partial.is_some() || self.rx.peek().is_ok()) {
            // Extend an existing long gap or a silent hop. An isolated late
            // publication must never split the following voiced hop with zeros.
            let quiet = self
                .partial
                .as_ref()
                .or_else(|| self.rx.peek().ok())
                .is_some_and(|b| b.len > 0 && b.pcm[..b.len].iter().all(|x| *x == 0.));
            if quiet || self.gap_frames >= 960 {
                let available = self
                    .reserve
                    .target
                    .saturating_sub(self.reserve.floor + self.reserve.inserted);
                self.prefill = self
                    .reserve
                    .target
                    .saturating_sub(self.pending_frames())
                    .min(available);
            }
            self.reserve.refill = false;
        }
        let mut padding = 0;
        if self.prefill > 0 && (self.partial.is_some() || self.rx.peek().is_ok()) {
            padding = self.prefill.min(frames);
            self.prefill -= padding;
            self.report.buffered_frames += padding;
            if self.ready {
                self.reserve.inserted += padding;
            }
            n = padding;
        }
        while n < frames && self.prefill == 0 {
            if self.partial.is_none() {
                let Ok(block) = self.rx.pop() else { break };
                if block.len == 0 {
                    self.finished.store(true, Ordering::Release);
                    break;
                }
                self.quiet_frames = if self.quiet_debt > 0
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
            if self.reserve.target > self.reserve.floor && now >= self.reserve.shrink_after {
                let step = (self.reserve.target - self.reserve.floor).min(48);
                // A requested but never inserted frame costs no latency. Keep
                // actual padding charged until the corresponding delay is removed.
                let unused = self.reserve.target - self.reserve.floor - self.reserve.inserted;
                let before = self.reserve.target;
                self.reserve.target -= step.min(unused);
                if self.reserve.inserted > 0
                    && self.rx.slots() >= 3
                    && block.pcm[..block.len].iter().all(|x| *x == 0.)
                {
                    let trim = step
                        .saturating_sub(unused)
                        .min(self.reserve.inserted)
                        .min(block.len - self.pos);
                    self.reserve.inserted -= trim;
                    self.reserve.target -= trim;
                    self.report.reserve_released += trim;
                    self.pos += trim;
                }
                if self.reserve.target < before {
                    self.reserve.shrink_after = now + 0.25;
                }
                if self.pos == block.len {
                    self.partial = None;
                    continue;
                }
            }
            let mut age =
                now + self.period as f64 / 48000. - (block.first + self.pos as f64 / 48000.);
            if age <= QUIET_RECOVERY_AGE_S {
                // The source caught up. Do not shorten a later, unrelated pause.
                self.quiet_debt = self.quiet_debt.min(self.missing);
            }
            // An inference stall has already inserted silence at the endpoint. Reclaim only
            // that time, only from entire quiet model hops, while later audio is available.
            // Checking the full hop keeps short consonants and within-word zero crossings intact.
            if self.quiet_debt > 0
                && repair_budget > 0
                && self.rx.slots() >= 2
                && age > QUIET_RECOVERY_AGE_S
                && self.quiet_frames >= 2880
            {
                let trim = (block.len - self.pos)
                    .min(self.quiet_debt)
                    .min(repair_budget);
                age -= trim as f64 / 48000.;
                self.missing = self.missing.saturating_sub(trim);
                self.quiet_debt -= trim;
                self.pos += trim;
                repair_budget -= trim;
                self.reserve.inserted = self.reserve.inserted.saturating_sub(trim);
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
            let grace = self.ready && delayed && late <= frames.min(240) as f64 / 48000.;
            if late > 0. && !grace {
                if let Some(credit) = &mut self.silence_credit {
                    *credit = 0;
                }
                let dropped = ((late * 48000.).ceil() as usize).min(block.len - self.pos);
                if let Some(m) = &self.meters
                    && m.debug.load(Ordering::Relaxed)
                    && expiry.is_none_or(|e| late * 1000. > e.age_ms - e.deadline_ms)
                {
                    expiry = Some(OutputExpiry {
                        debug_epoch: m.debug_epoch.load(Ordering::Acquire),
                        callback_qpc_s: now,
                        callback_interval_ms: interval.map(|dt| dt * 1000.),
                        requested_frames: self.report.requested,
                        age_ms: age * 1000.,
                        deadline_ms: deadline * 1000.,
                        dropped_frames: dropped,
                        later_hops: self.rx.slots(),
                    });
                }
                self.missing = self.missing.saturating_sub(dropped);
                self.quiet_debt = self.quiet_debt.saturating_sub(dropped);
                self.reserve.inserted = self.reserve.inserted.saturating_sub(dropped);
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
                    + self.report.reserve_released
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
        if self.ready && n < frames && !self.finished.load(Ordering::Relaxed) {
            self.reserve.shortage(frames - n, now);
        }
        self.report.reserve_held = self.reserve.inserted;
        self.report.reserve_target = self.reserve.target.max(self.reserve.floor);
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
                self.missing = self.missing.saturating_add(lost).min(9600);
                // Only the zero-buffer Fast path repays a shortage beyond the
                // speech grace period. Preserve the configured reserve elsewhere.
                self.quiet_debt = if self.silence_credit.is_some() {
                    self.quiet_debt.saturating_add(lost)
                } else {
                    self.missing
                };
            }
        } else {
            self.report.priming += frames - padding;
        }
        if let Some(m) = &self.meters {
            if let Some(event) = expiry {
                m.last_expiry.publish(event);
            }
            m.taps.push(
                crate::recording::Endpoint::Vac,
                self.report.requested - frames,
                now,
                dst,
                channels,
                underflow,
            );
            m.reserve_held
                .store(self.report.reserve_held as u64, Ordering::Relaxed);
            m.reserve_target
                .store(self.report.reserve_target as u64, Ordering::Relaxed);
            m.output_power
                .store(power(dst).to_bits(), Ordering::Relaxed);
            m.consumed.store(
                (self.report.played
                    + self.report.stale
                    + self.report.recovered_quiet
                    + self.report.reserve_released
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
#[cfg(test)]
mod tests {
    use super::*;
    use rtrb::RingBuffer;
    #[test]
    fn playout_partitions_valid_silence_late_data_and_starvation() {
        let (mut tx, rx) = RingBuffer::new(3);
        let mut state = Render {
            meters: None,
            prefill: 0,
            reserve: Reserve::default(),
            last_callback: None,
            age_limit: 0.0995,
            rx,
            partial: None,
            pos: 0,
            ready: false,
            missing: 0,
            quiet_debt: 0,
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
        let mut speech = [0.; MAX_OUTPUT + 1];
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
            reserve: Reserve::default(),
            last_callback: None,
            age_limit: 0.0995,
            rx,
            partial: None,
            pos: 0,
            ready: false,
            missing: 0,
            quiet_debt: 0,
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
                            pcm: [0.5; MAX_OUTPUT + 1]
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
            reserve: Reserve::default(),
            last_callback: None,
            age_limit: 0.0995,
            rx,
            partial: None,
            pos: 0,
            ready: true,
            missing: 0,
            quiet_debt: 0,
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
    fn playout_discards_only_the_expired_prefix_and_grants_one_late_callback() {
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
    fn expiry_debug_reports_the_discarded_prefix_without_changing_playout() {
        for enabled in [false, true] {
            let (mut tx, rx) = RingBuffer::new(3);
            let meters = Arc::new(Meters::default());
            meters.debug.store(enabled, Ordering::Relaxed);
            meters.debug_epoch.store(7, Ordering::Release);
            let mut render = running_fast_render(rx);
            render.meters = Some(meters.clone());
            render.last_callback = Some(0.995);
            tx.push(Output {
                first: 1.005 - render.age_limit - 9.5 / 48000.,
                len: 384,
                pcm: [0.25; MAX_OUTPUT + 1],
            })
            .ok()
            .unwrap();
            let mut out = [0.; 240];
            render.fill_at(&mut out, 1, false, 1.);
            assert_eq!(render.report.stale, 10);
            assert_eq!(out, [0.25; 240]);
            let event = meters.last_expiry.take();
            assert_eq!(event.is_some(), enabled);
            if let Some(event) = event {
                assert_eq!(
                    (
                        event.debug_epoch,
                        event.requested_frames,
                        event.dropped_frames
                    ),
                    (7, 240, 10)
                );
                assert!((event.callback_interval_ms.unwrap() - 5.).abs() < 1e-8);
                assert!((event.age_ms - event.deadline_ms - 9.5 / 48.).abs() < 1e-8);
            }
        }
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
                        filtered_at: 0,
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
        let mut voice = [0.; MAX_OUTPUT + 1];
        voice[50] = 0.1;
        for pcm in [
            voice,
            [0.; MAX_OUTPUT + 1],
            [0.; MAX_OUTPUT + 1],
            [0.; MAX_OUTPUT + 1],
            [0.; MAX_OUTPUT + 1],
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
                let mut pcm = [0.; MAX_OUTPUT + 1];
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

    fn playout_after_stall(resume: f64, first_word: std::ops::Range<f64>) -> (Playout, f64) {
        let (mut tx, rx) = RingBuffer::new(20);
        let mut state = running_fast_render(rx);
        state.ready = false;
        let mut generated = 0;
        let mut emitted_voice = 0;
        let mut heard_voice = 0;
        let mut second_voice_time = None;
        for tick in 0..650 {
            let now = f64::from(tick) * 0.005;
            if !(1.0..resume).contains(&now) {
                for _ in 0..2 {
                    let first = f64::from(generated) / 48000.;
                    if first + 0.032 > now || tx.slots() == 0 {
                        break;
                    }
                    let active = first_word.contains(&first) || (2.0..2.24).contains(&first);
                    let level = if active { 0.125 } else { 0. };
                    assert!(
                        tx.push(Output {
                            first,
                            len: 384,
                            pcm: [level; MAX_OUTPUT + 1]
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
        (state.report, second_voice_time.unwrap())
    }

    #[test]
    fn voiced_samples_survive_a_150ms_stall_and_latency_recovers_in_quiet_audio() {
        let (report, next_word) = playout_after_stall(1.15, 0.92..1.08);
        assert_eq!(report.stale, 0);
        assert!(report.recovered_quiet > 4000);
        assert!(next_word < 2.055);
    }

    #[test]
    fn long_stall_in_silence_does_not_delay_the_next_word_after_expiry() {
        let (report, next_word) = playout_after_stall(1.35, 0.80..0.90);
        assert!(report.starved > 9600 && report.stale > 0);
        assert!(report.recovered_quiet > 0);
        assert!(next_word < 2.055, "next word arrived at {next_word}");
    }
    #[test]
    fn reserve_inserts_exact_frames_and_preserves_voice_across_callbacks() {
        let (mut tx, rx) = RingBuffer::new(8);
        let mut render = running_fast_render(rx);
        render.ready = false;
        render.prefill = 240;
        render.reserve.limit = 480;
        for i in 0..4 {
            tx.push(Output {
                first: 1.,
                len: 384,
                pcm: [0.1 * (i + 1) as f32; MAX_OUTPUT + 1],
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
    fn repeated_shortages_can_rearm_after_lifetime_budget_is_spent() {
        let (mut tx, rx) = RingBuffer::new(2);
        let mut render = running_fast_render(rx);
        render.reserve.limit = 260;
        render.reserve.target = 240;
        render.report.buffered_frames = 4096;
        tx.push(Output {
            first: 1.,
            len: 100,
            pcm: [0.2; MAX_OUTPUT + 1],
        })
        .ok()
        .unwrap();
        render.fill_at(&mut [0.; 240], 1, false, 1.);
        assert_eq!(render.reserve.target, 260);
        assert!(render.reserve.refill);
        assert_eq!(render.report.starved, 140);
    }
    #[test]
    fn reserve_rearms_across_bursts_and_preserves_the_next_voiced_hop() {
        let (mut tx, rx) = RingBuffer::new(8);
        let mut state = running_fast_render(rx);
        state.reserve = Reserve {
            floor: 240,
            target: 240,
            limit: 480,
            ..Default::default()
        };
        let mut t = 0.;
        let packet = |first, len, level| Output {
            first,
            len,
            pcm: [level; MAX_OUTPUT + 1],
        };
        for _ in 0..4 {
            tx.push(packet(t, 100, 0.25)).ok().unwrap();
            state.fill_at(&mut [0.; 240], 1, false, t);
            assert!(state.reserve.target > 240);
            t += 0.005;
            tx.push(packet(t, 240, 0.5)).ok().unwrap();
            let mut voice = [0.; 240];
            state.fill_at(&mut voice, 1, false, t);
            assert_eq!(voice, [0.5; 240]);
            t += 0.005;
            for _ in 0..600 {
                tx.push(packet(t, 240, 0.)).ok().unwrap();
                state.fill_at(&mut [0.; 240], 1, false, t);
                t += 0.005;
            }
            assert_eq!(state.reserve.target, 240);
        }
        assert_eq!(state.report.starved, 4 * 140);
    }

    #[test]
    fn held_padding_survives_voiced_decay_until_silence_repays_it() {
        let (mut tx, rx) = RingBuffer::new(8);
        let mut r = running_fast_render(rx);
        r.reserve = Reserve {
            floor: 240,
            limit: 480,
            target: 336,
            refill: true,
            ..Default::default()
        };
        let packet = |first, level| Output {
            first,
            len: 240,
            pcm: [level; MAX_OUTPUT + 1],
        };
        tx.push(packet(0., 0.)).ok().unwrap();
        r.fill_at(&mut [0.; 240], 1, false, 0.);
        assert_eq!(r.report.reserve_held, 96);
        for k in 1..=1200 {
            let t = k as f64 * 0.005;
            tx.push(packet(t, 0.25)).ok().unwrap();
            r.fill_at(&mut [0.; 240], 1, false, t);
            assert_eq!(r.report.reserve_target, 336);
            assert_eq!(r.report.reserve_held, 96);
        }
        for _ in 0..3 {
            tx.push(packet(6., 0.)).ok().unwrap();
        }
        for k in 1..=140 {
            let t = 6. + k as f64 * 0.005;
            tx.push(packet(t, 0.)).ok().unwrap();
            r.fill_at(&mut [0.; 240], 1, false, t);
        }
        assert_eq!(
            (
                r.report.reserve_target,
                r.report.reserve_held,
                r.report.reserve_released
            ),
            (240, 0, 96)
        );
    }

    #[test]
    fn microphone_test_contains_callback_pcm_including_starvation_and_dropped_prefix() {
        use crate::recording::{Endpoint, Recording};
        let (mut tx, rx) = RingBuffer::new(4);
        let mut state = running_fast_render(rx);
        let m = Arc::<Meters>::default();
        state.meters = Some(m.clone());
        let mut recording = Recording::new(1, 1., 960);
        m.taps.start(1);
        m.taps.push(Endpoint::Mic, 0, 1., &[0.5; 480], 1, false);
        let mut stereo = [0.; 480];
        state.fill_at(&mut stereo, 2, false, 1.);
        tx.push(Output {
            first: 1.010 - state.age_limit - 9.5 / 48000.,
            len: 384,
            pcm: core::array::from_fn(|i| i as f32),
        })
        .ok()
        .unwrap();
        state.fill_at(&mut stereo, 2, false, 1.005);
        m.taps.drain(Some(&mut recording));
        assert_eq!(state.report.stale, 10);
        assert_eq!(recording.voice.pcm[..240], [0.; 240]);
        for i in 0..240 {
            assert_eq!(recording.voice.pcm[240 + i], stereo[i * 2]);
        }
        assert_eq!(recording.voice.pcm[240], 10.);
        assert_eq!(recording.raw.pcm[..480], [0.5; 480]);
    }

    #[test]
    fn driver_discontinuity_resets_state_even_on_an_exact_block_boundary() {
        let meta = InputMetadata {
            at: 480,
            epoch: 1,
            filtered_at: 0,
            df_start_frame: 0,
        };
        assert!(meta.discontinuous(480, 0));
        assert!(!meta.discontinuous(480, 1));
        assert!(meta.discontinuous(0, 1));
    }
}
