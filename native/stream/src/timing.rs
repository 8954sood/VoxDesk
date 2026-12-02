//! Clock estimates use endpoint frame counts over common wall-clock windows.
//! Two agreeing windows reject startup, isolated scheduler stalls and restarts.
#[derive(Default)]
pub struct Drift {
    origin: Option<(f64, u64, u64)>,
    previous_ppm: Option<f64>,
    pub ppm: f64,
    pub observed_ppm: Option<f64>,
}
impl Drift {
    pub fn observe(&mut self, now: f64, input: u64, output: u64) {
        let (start, mic, vac) = *self.origin.get_or_insert((now, input, output));
        if now - start < 60. {
            return;
        }
        self.origin = Some((now, input, output));
        let a = input.saturating_sub(mic) as f64;
        let b = output.saturating_sub(vac) as f64;
        let nominal = (now - start) * 48000.;
        if (a - nominal).abs() > nominal * 0.002 || (b - nominal).abs() > nominal * 0.002 {
            self.previous_ppm = None;
            self.observed_ppm = None;
            self.ppm = 0.;
            return;
        }
        let estimate = (b / a - 1.) * 1e6;
        self.observed_ppm = Some(estimate);
        if let Some(last) = self.previous_ppm {
            if last.signum() == estimate.signum()
                && (last - estimate).abs() < 100.
                && estimate.abs() > 15.
            {
                self.ppm = (0.5 * (last + estimate)).clamp(-300., 300.);
            } else {
                self.ppm = 0.;
            }
        }
        self.previous_ppm = Some(estimate);
    }
}

/// DirectML managed sessions evaluate non-overlapping windows of 64 measured hops.
#[derive(Default)]
pub struct GpuHopBudget {
    timed: usize,
    late: usize,
}
impl GpuHopBudget {
    pub fn exceeded(&mut self, elapsed_ms: f64) -> bool {
        self.timed += 1;
        self.late += usize::from(elapsed_ms > 8.);
        if self.timed < 64 {
            return false;
        }
        let exceeded = self.late >= 48;
        *self = Self::default();
        exceeded
    }
}

// Count losses over two consecutive five-second windows. A single burst can
// span the boundary, so require a full second of lost input in each window.
#[derive(Default)]
pub struct InputLoad {
    baseline: Option<(f64, usize)>,
    heavy_windows: u8,
}
impl InputLoad {
    pub fn sustained(&mut self, now: f64, discarded: usize) -> bool {
        let (start, lost) = *self.baseline.get_or_insert((now, discarded));
        let elapsed = now - start;
        if elapsed >= 5. {
            let loss = discarded.saturating_sub(lost) as f64 / (48000. * elapsed);
            self.heavy_windows = if loss >= 0.2 {
                self.heavy_windows.saturating_add(1)
            } else {
                0
            };
            self.baseline = Some((now, discarded));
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
    pub fn convert(&mut self, input: &[f32], ppm: f64, output: &mut [f32]) -> usize {
        let step = 1. / (1. + ppm * 1e-6);
        let mut n = 0;
        for &sample in input {
            let prev = self.previous.replace(sample).unwrap_or(sample);
            while self.phase < 1. {
                // Interpolate across packet boundaries with one frame of history.
                output[n] = prev + (sample - prev) * self.phase as f32;
                n += 1;
                self.phase += step;
            }
            self.phase -= 1.;
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sustained_clock_mismatch_is_corrected_in_both_directions() {
        for delta in [-288, 288] {
            let mut estimate = Drift::default();
            for k in 0..=2 {
                estimate.observe(
                    60. * k as f64,
                    2880000 * k,
                    ((2880000 + delta) * k as i64) as u64,
                );
            }
            assert!((estimate.ppm - delta as f64 / 2.88).abs() < 0.001);
            let mut converter = ClockConverter::default();
            let mut out = [0.; 482];
            let n: usize = (0..6000)
                .map(|_| converter.convert(&[0.5; 480], estimate.ppm, &mut out))
                .sum();
            assert!((n as i64 - (2880000 + delta)).abs() <= 1);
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
            d.observe(time, mic, vac);
            assert_eq!(d.ppm, 0.);
        }
    }
    #[test]
    fn isolated_backlog_is_recoverable_and_persistent_loss_clears_after_recovery() {
        let mut load = InputLoad::default();
        for (t, loss, heavy) in [
            (0., 0, false),
            (5., 60000, false),
            (10., 60000, false),
            (15., 120000, false),
            (20., 180000, true),
            (25., 180000, false),
        ] {
            assert_eq!(load.sustained(t, loss), heavy);
        }
    }
}
