//! Endpoint clock and playout-delay correction sampled outside the device callbacks.
use crate::audio::{Output, RecoveryPolicy};

/// Publication budget in 48 kHz frames, based on the age of a hop's first sample.
#[derive(Default)]
pub struct PublicationTiming {
    last: Option<f64>,
    window_end: f64,
    previous_peak: usize,
    peak: usize,
    typical_age: Option<f64>,
    recovering: bool,
    gap_margin: usize,
    max_recovery_budget: Option<usize>,
    interrupted: bool,
}

impl PublicationTiming {
    pub fn with_cpu_filter_delay(
        delay_frames: Option<usize>,
        policy: RecoveryPolicy,
        period: u32,
    ) -> Self {
        Self {
            gap_margin: delay_frames
                .filter(|&n| n <= 480)
                .map_or(0, |n| 3 * crate::audio::HOP + n),
            // The controller adds two endpoint periods to this budget. Keep
            // its steady target within the normal Fast expiry threshold.
            max_recovery_budget: (policy == RecoveryPolicy::LowLatencyCpu)
                .then(|| crate::audio::FAST_AGE_LIMIT_FRAMES.saturating_sub(2 * period as usize)),

            ..Self::default()
        }
    }

    pub fn observe(&mut self, now: f64, first_sample: f64, observed_ppm: Option<f64>) -> usize {
        const WINDOW: f64 = 180.;
        const HOP_FRAMES: f64 = (3 * crate::audio::HOP) as f64;
        let age = ((now - first_sample).max(0.) * 48000.).ceil();
        let typical = self.typical_age.get_or_insert(age);
        if now >= self.window_end {
            self.previous_peak = if now < self.window_end + WINDOW {
                self.peak
            } else {
                0
            };
            self.peak = 0;
            self.window_end = now + WINDOW;
        }
        // Include consecutive slow hops. A service interruption and the old
        // audio draining after it belong to gap recovery, not the steady delay.
        // A slow CPU hop can take longer than 64 ms including capture and
        // denoising. Keep its measured duration in the bounded steady budget.
        let interruption = if self.max_recovery_budget.is_some() {
            crate::audio::FAST_AGE_LIMIT_FRAMES as f64 / 48000.
        } else {
            0.064
        };
        if self
            .last
            .replace(now)
            .is_some_and(|last| now - last > interruption)
        {
            self.recovering = true;
            self.interrupted |= age > *typical + HOP_FRAMES;
        }
        if age <= *typical + HOP_FRAMES {
            self.recovering = false;
        }
        if !self.recovering {
            self.peak = self.peak.max(age as usize);
        }
        *typical += (age - *typical).clamp(-HOP_FRAMES, HOP_FRAMES) / 128.;
        let margin = if !self.interrupted {
            0
        } else if self.max_recovery_budget.is_some() {
            // Protect one 10 ms filter block plus 20 s of measured VAC-minus-mic
            // clock skew. Use endpoint counts, independent of playout feedback.
            let skew_frames = observed_ppm.unwrap_or(0.).clamp(-500., 500.) * 20. * 48000. / 1e6;
            (480. + skew_frames).clamp(240., 960.).round() as usize
        } else {
            self.gap_margin
        };
        let budget = self.peak.max(self.previous_peak) + margin;
        self.max_recovery_budget
            .map_or(budget, |limit| budget.min(limit))
    }

    pub fn target_age(reserve: usize, publication_budget: usize, period: u32) -> usize {
        // Render's reported age includes one endpoint period. A hop may also
        // miss the start of a callback by up to a period. The chosen reserve
        // serves the same deadline and only adds delay if it exceeds both.
        publication_budget + (2 * period as usize).max(reserve)
    }
}

#[derive(Default)]
pub struct Drift {
    last: Option<(f64, u64, u64, u64)>,
    window: Option<(f64, f64)>,
    difference: f64,
    playout_age: f64,
    previous_ppm: Option<f64>,
    clock_ppm: f64,
    uncertain_windows: u8,
    tracking: bool,
    pub ppm: f64,
    pub observed_ppm: Option<f64>,
}

impl Drift {
    pub fn observe(
        &mut self,
        now: f64,
        input: u64,
        output: u64,
        capture_epoch: u64,
        age_frames: usize,
        target_age: usize,
    ) {
        let difference = output as f64 - input as f64;
        let Some((last, mic, vac, epoch)) = self.last.replace((now, input, output, capture_epoch))
        else {
            self.window = Some((now, difference));
            self.difference = difference;
            self.playout_age = age_frames as f64;
            return;
        };
        let dt = now - last;
        let nominal = dt * 48000.;
        if capture_epoch != epoch
            || dt <= 0.
            || dt > 2.
            || input < mic
            || output < vac
            || ((input - mic) as f64 - nominal).abs() > 3840.
            || ((output - vac) as f64 - nominal).abs() > 3840.
        {
            self.window = Some((now, difference));
            self.difference = difference;
            self.playout_age = age_frames as f64;
            self.previous_ppm = None;
            self.tracking = false;
            self.observed_ppm = None;
            self.clock_ppm = 0.;
            self.uncertain_windows = 0;
        } else {
            // Smooth packet quantization before differentiating endpoint counts.
            let weight = 1. - (-dt / 3.).exp();
            self.difference += weight * (difference - self.difference);
            self.playout_age += (1. - (-dt / 1.5).exp()) * (age_frames as f64 - self.playout_age);
            let (start, initial) = self.window.unwrap();
            if now - start >= 30. {
                let estimate = (self.difference - initial) / ((now - start) * 48000.) * 1e6;
                self.observed_ppm = Some(estimate);
                self.window = Some((now, self.difference));
                if let Some(old) = self.previous_ppm {
                    if (old - estimate).abs() <= 120. {
                        self.uncertain_windows = 0;
                        let clock = (old + estimate) * 0.5;
                        self.clock_ppm = if clock.abs() >= 15. { clock } else { 0. };
                        self.tracking |= self.clock_ppm != 0.;
                    } else {
                        // One inconsistent estimate can be scheduler jitter. Give
                        // the next observation a chance to confirm the change.
                        self.uncertain_windows = self.uncertain_windows.saturating_add(1);
                        if self.uncertain_windows >= 2 {
                            self.clock_ppm = 0.;
                        }
                    }
                }
                self.previous_ppm = Some(estimate);
            }
        }
        // Start correcting only after a confirmed clock mismatch. Once tracking,
        // continue to regulate the measured age through clock reversals.
        let target = if !self.tracking {
            0.
        } else {
            let error = target_age as f64 - self.playout_age;
            // A millisecond of timestamp jitter is inside the deadband. Recover
            // sustained delay error over four seconds subject to the slew limit.
            let feedback = error.signum() * (error.abs() - 48.).max(0.) * (1e6 / (48000. * 4.));
            (self.clock_ppm + feedback).clamp(-550., 550.)
        };
        let step = 48. * dt.clamp(0., 1.);
        self.ppm += (target - self.ppm).clamp(-step, step);
    }
}

/// DirectML managed sessions evaluate non-overlapping windows of 64 measured hops.
#[derive(Default)]
pub struct GpuHopBudget {
    heavy_windows: usize,
    work_ms: f64,
    timed: usize,
    late: usize,
}
impl GpuHopBudget {
    pub fn exceeded(&mut self, elapsed_ms: f64) -> bool {
        self.work_ms += elapsed_ms;
        self.timed += 1;
        self.late += usize::from(elapsed_ms > 8.);
        if self.timed < 64 {
            return false;
        }
        self.heavy_windows = if self.late >= 48 && self.work_ms > 64. * 8. {
            self.heavy_windows + 1
        } else {
            0
        };
        self.work_ms = 0.;
        self.timed = 0;
        self.late = 0;
        self.heavy_windows >= 2
    }
}

// Require pressure in consecutive one-second windows. Loss alone can be a
// device discontinuity; new output shortages or a growing backlog corroborate it.
#[derive(Default)]
pub struct InputLoad {
    baseline: Option<(f64, usize, u64, usize, u64)>,
    next_frame: usize,
    discarded: usize,
    heavy_windows: u8,
}
impl InputLoad {
    pub fn sustained(
        &mut self,
        now: f64,
        position: usize,
        shortages: u64,
        queue: usize,
        output_waits: u64,
    ) -> bool {
        self.discarded += position.saturating_sub(self.next_frame);
        self.next_frame = position + 480;
        let (start, lost, starved, depth, waits) =
            *self
                .baseline
                .get_or_insert((now, self.discarded, shortages, queue, output_waits));
        let elapsed = now - start;
        if elapsed >= 1. {
            let loss = self.discarded.saturating_sub(lost) as f64 / (48000. * elapsed);
            let pressure = shortages > starved || queue >= 5 || queue >= depth + 3;
            self.heavy_windows =
                if waits == output_waits && (loss >= 0.20 || (loss >= 0.06 && pressure)) {
                    self.heavy_windows.saturating_add(1)
                } else {
                    0
                };
            self.baseline = Some((now, self.discarded, shortages, queue, output_waits));
        }
        self.heavy_windows >= 2
    }
}

#[derive(Default)]
pub struct ClockConverter {
    phase: f64,
    previous: Option<f32>,
}
impl ClockConverter {
    pub fn convert(&mut self, input: &[f32], ppm: f64, out: &mut Output) {
        if ppm == 0. && self.phase == 0. {
            out.len = input.len();
            out.pcm[..out.len].copy_from_slice(input);
            self.previous = input.last().copied();
            return;
        }
        let ratio = 1. + ppm * 1e-6;
        out.len = 0;
        for (i, &sample) in input.iter().enumerate() {
            let prev = self.previous.replace(sample).unwrap_or(sample);
            let mut threshold = 1. - self.phase;
            while threshold <= ratio {
                let frac = threshold / ratio;
                if out.len == 0 {
                    out.first += (i as f64 + frac - 1.) / 48000.;
                }
                out.pcm[out.len] = prev + (sample - prev) * frac as f32;
                out.len += 1;
                threshold += 1.;
            }
            self.phase = 1. + ratio - threshold;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn publication_age_tracks_slow_hops_and_excludes_the_outage_backlog() {
        let mut timing = PublicationTiming::default();
        let sample = |t: &mut PublicationTiming, at: usize, age: usize| {
            t.observe(at as f64 / 48000., (at - age) as f64 / 48000., None)
        };
        sample(&mut timing, 4800, 960);
        sample(&mut timing, 5500, 1276);
        let peak = sample(&mut timing, 6200, 1592);
        assert!((1592..=1593).contains(&peak));
        assert_eq!(sample(&mut timing, 24000, 12000), peak);
        assert_eq!(sample(&mut timing, 24384, 9600), peak);
        sample(&mut timing, 25000, 960);
        assert_eq!(sample(&mut timing, 181 * 48000, 960), peak);
        assert!((960..=961).contains(&sample(&mut timing, 362 * 48000, 960)));
        assert_eq!(PublicationTiming::target_age(0, 1600, 240), 2080);
        assert_eq!(PublicationTiming::target_age(240, 1600, 240), 2080);
        assert_eq!(PublicationTiming::target_age(960, 1600, 240), 2560);
    }

    #[test]
    fn low_latency_filter_adds_one_restart_margin_only_after_a_late_publication() {
        for (delay, observed, margin) in [
            (None, Some(500.), 0),
            (Some(1440), Some(500.), 0),
            (Some(216), None, 480),
            (Some(216), Some(125.), 600),
            (Some(216), Some(-125.), 360),
            (Some(216), Some(-1000.), 240),
            (Some(216), Some(1000.), 960),
        ] {
            let mut timing = PublicationTiming::with_cpu_filter_delay(
                delay,
                RecoveryPolicy::for_cpu_filter(8, delay),
                240,
            );
            let normal = timing.observe(1., 0.98, observed);
            // A paused input returning with fresh samples needs no extra headroom.
            assert!(timing.observe(2., 1.98, observed).abs_diff(normal) <= 1);
            let late = timing.observe(3., 2.8, observed);
            assert!(late.abs_diff(normal + margin) <= 1);
            assert_eq!(timing.observe(3.008, 2.82, observed), late);
            assert_eq!(timing.observe(4., 3.8, observed), late);
        }
    }

    #[test]
    fn a_slow_hop_cannot_steer_playout_past_the_render_deadline() {
        for period in [48, 240, 480] {
            let mut timing = PublicationTiming::with_cpu_filter_delay(
                Some(216),
                RecoveryPolicy::LowLatencyCpu,
                period,
            );
            timing.observe(1., 0.98, None);
            // A late 85 ms publication must influence the steady budget.
            let budget = timing.observe(1.085, 0.960, Some(500.));
            let target = PublicationTiming::target_age(0, budget, period);
            assert_eq!(target, crate::audio::FAST_AGE_LIMIT_FRAMES);
            assert_eq!(timing.observe(2., 1.8, Some(500.)), budget);
        }
    }

    #[test]
    fn standard_chunk_preserves_its_fixed_recovery_margin() {
        let mut timing =
            PublicationTiming::with_cpu_filter_delay(Some(216), RecoveryPolicy::Standard, 240);
        let normal = timing.observe(1., 0.98, None);
        let late = timing.observe(3., 2.8, Some(-500.));
        assert!(late.abs_diff(normal + 600) <= 1);
    }

    #[test]
    fn playout_age_changes_correction_between_clock_estimates() {
        let mut drift = Drift::default();
        let tick = |d: &mut Drift, step: u64, queue| {
            let mic = step * 24000;
            d.observe(step as f64 * 0.5, mic, mic + mic / 10000, 0, queue, 768);
        };
        for step in 0..=240 {
            tick(&mut drift, step, 768);
        }
        let clock = drift.ppm;
        assert!((clock - 100.).abs() < 2.);
        for step in 241..=264 {
            tick(&mut drift, step, 0);
        }
        assert!(drift.ppm > clock + 100.);
        for step in 265..=298 {
            tick(&mut drift, step, 2048);
        }
        assert!(drift.ppm < clock);
    }

    #[test]
    fn aligned_clocks_keep_the_original_rate_until_skew_is_confirmed() {
        let mut drift = Drift::default();
        for step in 0..=360 {
            let frames = step * 24000;
            drift.observe(step as f64 / 2., frames, frames, 0, 1000, 1800);
            assert_eq!(drift.ppm, 0.);
        }
    }

    #[test]
    fn sustained_clock_mismatch_is_corrected_in_both_directions() {
        for delta in [-288, 288] {
            let mut estimate = Drift::default();
            for k in 0..=360 {
                let mic = 24000 * k;
                estimate.observe(
                    k as f64 * 0.5,
                    mic,
                    (mic as f64 * (1. + delta as f64 / 2880000.)).round() as u64,
                    0,
                    480,
                    480,
                );
            }
            assert!((estimate.ppm - delta as f64 / 2.88).abs() < 1.);
            let mut converter = ClockConverter::default();
            let mut out = Output {
                first: 0.,
                len: 0,
                pcm: [0.; crate::audio::MAX_OUTPUT + 1],
            };
            let n: usize = (0..7500)
                .map(|_| {
                    converter.convert(&[0.5; 384], delta as f64 / 2.88, &mut out);
                    out.len
                })
                .sum();
            assert!((n as i64 - (2880000 + delta)).abs() <= 1);
        }
    }
    #[test]
    fn changing_rates_preserve_ramp_phase_and_first_sample_timestamp() {
        let mut converter = ClockConverter::default();
        let mut source = 0;
        let mut last = -1.;
        let mut ideal = 0.;
        let mut produced = 0;
        for ppm in [0., 500., 100., 0., -500., 0., 550.] {
            for _ in 0..12 {
                let samples: [f32; 384] = std::array::from_fn(|i| (source + i) as f32);
                let mut out = Output {
                    first: source as f64 / 48000.,
                    len: 0,
                    pcm: [0.; crate::audio::MAX_OUTPUT + 1],
                };
                converter.convert(&samples, ppm, &mut out);
                assert!((out.first * 48000. - f64::from(out.pcm[0])).abs() < 0.003);
                for &sample in &out.pcm[..out.len] {
                    assert!((0.995..1.005).contains(&(sample - last)));
                    last = sample;
                }
                produced += out.len;
                ideal += 384. * (1. + ppm * 1e-6);
                assert!((produced as f64 - ideal).abs() <= 1.001);
                source += 384;
            }
        }
    }

    #[test]
    fn capture_discontinuities_discard_the_estimate_but_slew_the_applied_rate() {
        for offset in [-6i64, 6] {
            let mut drift = Drift::default();
            let mut sample = |k: i64, epoch| {
                drift.observe(
                    k as f64 * 0.5,
                    (24000 * k) as u64,
                    ((24000 + offset) * k) as u64,
                    epoch,
                    480,
                    480,
                );
                (drift.ppm, drift.observed_ppm)
            };
            for k in 0..360 {
                sample(k, 0);
            }
            let (before, _) = sample(360, 0);
            assert!((before.abs() - 250.).abs() < 1.);
            for k in 361..=365 {
                let (ppm, observed) = sample(k, (k - 360) as u64);
                assert_eq!(observed, None);
                assert!((ppm - (before - 24. * (k - 360) as f64 * before.signum())).abs() < 1e-6);
            }
            for k in 366..425 {
                sample(k, 5);
            }
            assert!(sample(425, 5).0.abs() <= 24.);
        }
    }

    #[test]
    fn startup_and_interrupted_clocks_do_not_drive_correction() {
        let mut d = Drift::default();
        for (time, mic, vac) in [
            (0., 0, 0),
            (60., 2880000, 2870000),
            (120., 5760000, 5750000),
            (180., 8640000, 8630000),
        ] {
            d.observe(time, mic, vac, 0, 480, 480);
            assert_eq!(d.ppm, 0.);
        }
    }
    #[test]
    fn isolated_backlog_is_recoverable_and_persistent_loss_clears_after_recovery() {
        let mut load = InputLoad::default();
        let mut position = 0;
        for (second, dropped, congested, heavy) in [
            (0, 0, 0, false),
            (1, 4800, 0, false),
            (2, 0, 0, false),
            (3, 4800, 0, false),
            (4, 4800, 0, true),
            (5, 4800, 1, false),
        ] {
            position += dropped;
            assert_eq!(
                load.sustained(second as f64, position, second, 5, congested),
                heavy
            );
            position += 480;
        }
    }
}

/// Capture timestamps are QPC seconds at the first frame. Keep an endpoint
/// position anchor so draining several queued packets does not collapse time.
#[derive(Default)]
pub struct CaptureClock {
    next: Option<(u64, f64)>,
    trusted: bool,
    // Last off-anchor (device position, QPC, consecutive confirmations).
    candidate: Option<(u64, f64, u8)>,
    // Difference between the reported sample time and the accepted QPC.
    slew: f64,
    previous_duration: f64,
}
impl CaptureClock {
    pub fn first(
        &mut self,
        position: Option<u64>,
        frames: usize,
        qpc: Option<f64>,
        arrived: f64,
        discontinuity: bool,
    ) -> (f64, Option<f64>) {
        let duration = frames as f64 / 48000.;
        let arrival_estimate = arrived - duration;
        let previous = self.next.filter(|_| !discontinuity);
        // A timestamp-error packet has neither a reliable QPC nor a device
        // index. Step forward by the previous packet length when contiguous.
        let device_position = position;
        let position = position.or_else(|| previous.map(|(next, _)| next));
        let predicted = previous
            .and_then(|(next, end)| {
                let gap = position?.checked_sub(next)?;
                (gap <= 48000).then_some(end + gap as f64 / 48000.)
            })
            .filter(|t| *t <= arrived && arrived - *t <= 1.);
        let plausible = qpc.filter(|&t| t > 0. && t <= arrived && arrived - t <= 1.);
        let mut valid = plausible;
        if let (true, Some(p), Some(t)) = (self.trusted, predicted, plausible)
            && (t - p).abs() > 0.002
        {
            valid = None;
            self.candidate = device_position.map(|at| {
                let confirmations = match self.candidate {
                    Some((prev, stamp, count))
                        if at > prev
                            && t > stamp
                            && ((at - prev) as f64 / 48000. - (t - stamp)).abs() <= 0.002 =>
                    {
                        count + 1
                    }
                    _ => 1,
                };
                (at, t, confirmations)
            });
            if self.candidate.is_some_and(|(_, _, count)| count >= 3) {
                valid = Some(t);
                self.candidate = None;
                self.slew += p - t;
            }
        } else {
            self.candidate = None;
        }
        let anchor = valid.or(predicted).unwrap_or(arrival_estimate);
        if predicted.is_none() {
            self.slew = 0.;
        }
        // Re-anchor the raw clock immediately. Move packet timestamps by at
        // most a quarter of a packet per step while paying back the offset.
        let step = self.previous_duration * 0.25;
        self.slew -= self.slew.clamp(-step, step);
        let first = (anchor + self.slew).min(arrived);
        self.previous_duration = duration;
        self.trusted = valid.is_some() || (self.trusted && predicted.is_some());
        self.next = position
            .and_then(|p| p.checked_add(frames as u64))
            .map(|p| (p, anchor + duration));
        (first, valid)
    }
}

/// Managed live and virtual workers wait for the same 10 ms input blocks.
pub fn waiting_for_chunk(chunk_ms: usize, processed: usize, queued: usize) -> bool {
    chunk_ms > 10 && processed % (chunk_ms * 48) < 480 && queued < chunk_ms.div_ceil(10)
}

#[cfg(test)]
mod policy_tests {
    use super::*;
    #[test]
    fn delayed_reads_use_sample_position_and_reject_bad_device_times() {
        let mut c = CaptureClock::default();
        assert_eq!(c.first(Some(0), 480, Some(10.), 10.2, false).0, 10.);
        assert_eq!(c.first(None, 480, None, 10.2, false).0, 10.01);
        let (t, q) = c.first(Some(960), 480, Some(10.19), 10.2, false);
        assert!((t - 10.02).abs() < 1e-8 && q.is_none());
        let (t, q) = c.first(Some(0), 480, Some(200.), 11., true);
        assert_eq!((t, q), (10.99, None));
        assert_eq!(
            c.first(Some(480), 480, Some(10.91), 11., false).1,
            Some(10.91)
        );
    }
    #[test]
    fn consistent_device_clock_recovers_from_a_bad_anchor() {
        for bias in [-0.050, 0.006, 0.050] {
            let mut clock = CaptureClock::default();
            let mut last = clock.first(Some(0), 480, Some(10. + bias), 10.1, false).0;
            let mut position = 480;
            for packet in 1..=1000 {
                let qpc = 10. + position as f64 / 48000.;
                let frames = if packet % 2 == 0 { 240 } else { 480 };
                let (first, accepted) =
                    clock.first(Some(position), frames, Some(qpc), qpc + 0.1, false);
                assert!(first > last, "timestamps reversed at {packet}");
                if packet <= 2 {
                    assert!(accepted.is_none());
                }
                if packet >= 50 {
                    assert_eq!(accepted, Some(qpc));
                    assert!((first - qpc).abs() < 1e-8);
                }
                position += frames as u64;
                last = first;
            }
        }
    }

    #[test]
    fn isolated_or_inconsistent_device_times_cannot_move_the_anchor() {
        let mut c = CaptureClock::default();
        c.first(Some(0), 480, Some(10.), 10.1, false);
        for i in 1..40 {
            let t = 10. + i as f64 * 0.01;
            let offset = if i % 2 == 0 { 0.008 } else { -0.008 };
            let (first, accepted) = c.first(Some(i * 480), 480, Some(t + offset), t + 0.1, false);
            assert!((first - t).abs() < 1e-8 && accepted.is_none());
        }
    }

    #[test]
    fn transient_or_fast_average_hops_do_not_trigger_fallback() {
        let mut b = GpuHopBudget::default();
        for k in 0..512 {
            assert!(!b.exceeded(if k % 128 < 64 { 10. } else { 2. }));
        }
        for k in 0..256 {
            assert!(!b.exceeded(if k % 64 < 48 { 8.1 } else { 2. }));
        }
        for _ in 0..127 {
            assert!(!b.exceeded(9.));
        }
        assert!(b.exceeded(9.));
    }
}
