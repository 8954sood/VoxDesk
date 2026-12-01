//! Control messages belong to the GUI session. Audio only leaves the engine for an explicit mic test.
use anyhow::Result;
use std::{
    io::{self, BufRead},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
};

#[derive(Default)]
pub struct Meters {
    pub debug: AtomicBool,
    pub requested: AtomicU64,
    pub played: AtomicU64,
    pub starved_samples: AtomicU64,
    pub latency_us: AtomicU64,
    pub starves: AtomicU64,
    pub underflows: AtomicU64,
    pub stale: AtomicU64,
    pub output_power: AtomicU64,
}
pub fn power(x: &[f32]) -> f64 {
    x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len().max(1) as f64
}
fn db(p: f64) -> f64 {
    10. * p.max(1e-9).log10()
}

struct Recording {
    start: usize,
    limit: usize,
    raw: Vec<f32>,
    voice: Vec<f32>,
}
impl Recording {
    fn append(dest: &mut Vec<f32>, samples: &[f32], at: usize, start: usize, limit: usize) {
        let first = at.max(start);
        let end = (at + samples.len()).min(start + limit);
        if first < end {
            dest.extend_from_slice(&samples[first - at..end - at]);
        }
    }
}

pub struct Control {
    commands: mpsc::Receiver<String>,
    recording: Option<Recording>,
    pub meters: Arc<Meters>,
    last: Option<std::time::Instant>,
    pub threads: usize,
    pub input_discarded: usize,
    pub input_overflows: usize,
    pub slow_blocks: u64,
    pub max_processor_us: u64,
}
impl Control {
    pub fn new() -> Self {
        let (tx, commands) = mpsc::channel();
        thread::spawn(move || {
            for line in io::stdin().lock().lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    return;
                }
            }
            // The GUI closed or crashed. Release both devices even if inference is stalled.
            std::process::exit(0);
        });
        Self {
            commands,
            recording: None,
            meters: Arc::default(),
            last: None,
            threads: 1,
            input_discarded: 0,
            input_overflows: 0,
            slow_blocks: 0,
            max_processor_us: 0,
        }
    }
    pub fn input(
        &mut self,
        samples: &[f32],
        at: usize,
        dir: &Path,
        gpu: bool,
        generated: usize,
        queued: usize,
        source_time: f64,
    ) -> Result<()> {
        while let Ok(line) = self.commands.try_recv() {
            if let Some(secs) = line
                .strip_prefix("record ")
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|v| (1..=20).contains(v))
            {
                let limit = secs * 48000;
                self.recording = Some(Recording {
                    start: at,
                    limit,
                    raw: Vec::with_capacity(limit),
                    voice: Vec::with_capacity(limit),
                });
            } else if line == "debug on" || line == "debug off" {
                self.meters
                    .debug
                    .store(line == "debug on", Ordering::Relaxed);
                self.slow_blocks = 0;
                self.max_processor_us = 0;
            } else if line == "finish" {
                if let Some(rec) = self.recording.take() {
                    let len = rec.raw.len().min(rec.voice.len());
                    let dir = dir.to_owned();
                    thread::spawn(move || {
                        let result = crate::write_floats(&dir.join("mic.f32"), &rec.raw[..len])
                            .and_then(|_| {
                                crate::write_floats(&dir.join("voice.f32"), &rec.voice[..len])
                            });
                        println!("{}", serde_json::json!({"recorded":result.is_ok()}));
                    });
                } else {
                    println!("{{\"recorded\":false}}");
                }
            }
        }
        if let Some(r) = &mut self.recording {
            Recording::append(&mut r.raw, samples, at, r.start, r.limit);
        }
        if self.last.is_none_or(|t| t.elapsed().as_millis() >= 100) {
            self.last = Some(std::time::Instant::now());
            let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
            let m = &self.meters;
            let mut status = serde_json::json!({"state":"running","provider":if gpu {"DmlExecutionProvider"} else {"CPUExecutionProvider"},
                "input_db":db(power(samples)), "output_db":db(f64::from_bits(get(&m.output_power))),
                "latency_ms": get(&m.latency_us) as f64 / 1000., "underruns":get(&m.starves),
                "output_underflows":get(&m.underflows),"output_discarded":get(&m.stale),"input_discarded":self.input_discarded});
            if m.debug.load(Ordering::Relaxed) {
                status["audio_health"] = serde_json::json!({
                    "inference_mmcss":(!gpu).then(||crate::scheduling::snapshot(self.threads)),
                    "input_queue_overflows": self.input_overflows, "stale_output_samples":get(&m.stale),
                    "backend":"rust", "worker_input_samples":at, "generated_samples":generated,
                    "requested_samples":get(&m.requested), "played_samples":get(&m.played),
                    "starved_samples":get(&m.starved_samples), "input_queue_blocks":queued,
                    "worker_input_age_ms":(crate::live::clock()-source_time)*1000.,
                    "slow_blocks":self.slow_blocks, "peak_worker_block_ms":self.max_processor_us as f64/1000.
                });
            }
            println!("{}", status);
        }
        Ok(())
    }
    pub fn output(&mut self, samples: &[f32], at: usize) {
        if let Some(r) = &mut self.recording {
            Recording::append(&mut r.voice, samples, at, r.start, r.limit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_commands_toggle_health_metrics_without_starting_a_recording() {
        let (tx, rx) = mpsc::channel();
        let mut control = Control {
            commands: rx,
            recording: None,
            meters: Arc::default(),
            last: Some(std::time::Instant::now()),
            threads: 1,
            input_discarded: 0,
            input_overflows: 0,
            slow_blocks: 0,
            max_processor_us: 0,
        };
        assert!(!control.meters.debug.load(Ordering::Relaxed));
        for (command, enabled) in [("debug on", true), ("debug off", false)] {
            tx.send(command.to_owned()).unwrap();
            control
                .input(&[0.; 480], 0, Path::new("."), false, 0, 0, 0.)
                .unwrap();
            assert_eq!(control.meters.debug.load(Ordering::Relaxed), enabled);
            assert!(control.recording.is_none());
        }
    }

    #[test]
    fn mic_test_clips_independent_block_sizes_to_same_source_interval() {
        let mut raw = Vec::new();
        let mut separated = Vec::new();
        Recording::append(&mut raw, &[0., 1., 2., 3.], 0, 3, 4);
        Recording::append(&mut raw, &[4., 5., 6., 7., 8.], 4, 3, 4);
        Recording::append(&mut separated, &[0., -1., -2.], 0, 3, 4);
        Recording::append(&mut separated, &[-3., -4., -5.], 3, 3, 4);
        Recording::append(&mut separated, &[-6., -7.], 6, 3, 4);
        assert_eq!(raw, [3., 4., 5., 6.]);
        assert_eq!(separated, [-3., -4., -5., -6.]);
    }
}
