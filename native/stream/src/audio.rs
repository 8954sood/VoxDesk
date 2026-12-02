//! Shared input queue and VAC playout policies. The host supplies the callback timestamp.
use crate::meters::{Meters, power};
use anyhow::Result;
use crossbeam_queue::ArrayQueue;
use rtrb::Consumer;
use serde::Serialize;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
pub const OUTPUT_CAPACITY: usize = 20;
pub struct PlaybackConfig {
    pub period: u32,
    pub buffer_ms: usize,
    pub chunk_ms: usize,
    pub fixed_buffer: bool,
    pub cpu: bool,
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
pub fn publish_input(queue: &ArrayQueue<Input>, block: Input, recover: bool) -> Result<()> {
    if recover {
        queue.force_push(block);
    } else {
        queue
            .push(block)
            .map_err(|_| anyhow::anyhow!("Audio input ring full"))?;
    }
    Ok(())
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
}
pub struct Render {
    meters: Option<Arc<Meters>>,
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
        Self {
            meters,
            prefill: if settings.chunk_ms <= 8 && !settings.fixed_buffer {
                settings.buffer_ms.min(5)
            } else {
                settings.buffer_ms
            } * 48,
            reserve_limit: settings.buffer_ms * 48,
            cpu: settings.cpu,
            last_callback: None,
            age_limit: 0.0995
                + (settings.buffer_ms + settings.chunk_ms.saturating_sub(8)) as f64 / 1000.,
            finished,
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
                .store(power(dst).to_bits(), Ordering::Relaxed);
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
    fn partial_shortage_adds_only_remaining_reserve_budget() {
        let (mut tx, rx) = RingBuffer::new(2);
        let mut render = running_fast_render(rx);
        render.reserve_limit = 260;
        render.report.buffered_frames = 240;
        tx.push(Output {
            first: 1.,
            len: 100,
            pcm: [0.2; MAX_OUTPUT + 1],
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
