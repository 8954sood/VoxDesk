//! Endpoint clocks and queue pressure sampled outside the device callbacks.
use crate::audio::Output;

#[derive(Default)]
pub struct Drift {
    last: Option<(f64, u64, u64)>,
    window: Option<(f64, f64)>,
    difference: f64,
    queue: f64,
    previous_ppm: Option<f64>,
    target: f64,
    uncertain_windows: u8,
    pub ppm: f64,
    pub observed_ppm: Option<f64>,
}

impl Drift {
    pub fn observe(
        &mut self,
        now: f64,
        input: u64,
        output: u64,
        queued: usize,
        target_queue: usize,
    ) {
        let difference = output as f64 - input as f64;
        let Some((last, mic, vac)) = self.last.replace((now, input, output)) else {
            self.window = Some((now, difference));
            self.difference = difference;
            self.queue = queued as f64;
            return;
        };
        let dt = now - last;
        let nominal = dt * 48000.;
        if dt <= 0.
            || dt > 2.
            || input < mic
            || output < vac
            || ((input - mic) as f64 - nominal).abs() > 3840.
            || ((output - vac) as f64 - nominal).abs() > 3840.
        {
            self.window = Some((now, difference));
            self.difference = difference;
            self.queue = queued as f64;
            self.previous_ppm = None;
            self.observed_ppm = None;
            self.target = 0.;
        } else {
            // Smooth packet quantization before differentiating endpoint counts.
            let weight = 1. - (-dt / 3.).exp();
            self.difference += weight * (difference - self.difference);
            self.queue += weight * (queued as f64 - self.queue);
            let (start, initial) = self.window.unwrap();
            if now - start >= 30. {
                let estimate = (self.difference - initial) / ((now - start) * 48000.) * 1e6;
                self.observed_ppm = Some(estimate);
                self.window = Some((now, self.difference));
                if let Some(old) = self.previous_ppm {
                    if (old - estimate).abs() <= 120. {
                        self.uncertain_windows = 0;
                        let clock = (old + estimate) * 0.5;
                        let error = target_queue as f64 - self.queue;
                        let feedback = error.signum() * (error.abs() - 192.).max(0.) * 0.12;
                        self.target = if clock.abs() >= 15. {
                            (clock + feedback.clamp(-100., 100.)).clamp(-550., 550.)
                        } else {
                            0.
                        };
                    } else {
                        // One inconsistent estimate can be scheduler jitter. Give
                        // the next observation a chance to confirm the change.
                        self.uncertain_windows = self.uncertain_windows.saturating_add(1);
                        if self.uncertain_windows >= 2 {
                            self.target = 0.;
                        }
                    }
                }
                self.previous_ppm = Some(estimate);
            }
        }
        let step = 12. * dt.clamp(0., 1.);
        self.ppm += (self.target - self.ppm).clamp(-step, step);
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
    fn sustained_clock_mismatch_is_corrected_in_both_directions() {
        for delta in [-288, 288] {
            let mut estimate = Drift::default();
            for k in 0..=360 {
                let mic = 24000 * k;
                estimate.observe(
                    k as f64 * 0.5,
                    mic,
                    (mic as f64 * (1. + delta as f64 / 2880000.)).round() as u64,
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
    fn startup_and_interrupted_clocks_do_not_drive_correction() {
        let mut d = Drift::default();
        for (time, mic, vac) in [
            (0., 0, 0),
            (60., 2880000, 2870000),
            (120., 5760000, 5750000),
            (180., 8640000, 8630000),
        ] {
            d.observe(time, mic, vac, 480, 480);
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
        let position = position.or_else(|| previous.map(|(next, _)| next));
        let predicted = previous
            .and_then(|(next, end)| {
                let gap = position?.checked_sub(next)?;
                (gap <= 48000).then_some(end + gap as f64 / 48000.)
            })
            .filter(|t| *t <= arrived && arrived - *t <= 1.);
        // Reject impossible ages and jumps from an otherwise contiguous device
        // clock. A fresh stream/discontinuity is free to establish a new anchor.
        let valid = qpc.filter(|&t| {
            t > 0.
                && t <= arrived
                && arrived - t <= 1.
                && (!self.trusted || predicted.is_none_or(|p| (t - p).abs() <= 0.002))
        });
        let first = valid.or(predicted).unwrap_or(arrival_estimate);
        self.trusted = valid.is_some() || (self.trusted && predicted.is_some());
        self.next = position
            .and_then(|p| p.checked_add(frames as u64))
            .map(|p| (p, first + duration));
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
