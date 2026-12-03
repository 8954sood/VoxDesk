//! Control messages belong to the GUI session. Audio only leaves the engine for an explicit mic test.
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use std::{
    io::{self, BufRead},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
};
use voxdesk_stream::{
    recording::commands,
    telemetry::{Latest, write_pending},
};

use voxdesk_stream::meters::OutputExpiry;
pub use voxdesk_stream::meters::{Meters, power};
fn monitor(meters: &Arc<Meters>, progress: Arc<Latest<(f64, [u64; 4])>>) {
    let weak = Arc::downgrade(meters);
    thread::spawn(move || {
        let mut drift = crate::timing::Drift::default();
        loop {
            thread::sleep(std::time::Duration::from_millis(500));
            let Some(m) = weak.upgrade() else { return };
            let get = |v: &AtomicU64| v.load(Ordering::Relaxed);
            let captured = get(&m.captured);
            let requested = get(&m.requested);
            let gaps = get(&m.capture_gaps);
            drift.observe(
                crate::live::clock(),
                captured,
                requested,
                gaps,
                get(&m.published).saturating_sub(get(&m.consumed)) as usize,
                get(&m.reserve_target) as usize + 768,
            );
            m.observed_ppm.store(
                drift.observed_ppm.map_or(i64::MIN, |p| p.round() as i64),
                Ordering::Relaxed,
            );
            m.drift_ppm
                .store(drift.ppm.round() as i64, Ordering::Relaxed);
            progress.publish((
                crate::live::clock(),
                [captured, get(&m.filtered), get(&m.generated), requested],
            ));
        }
    });
}
fn db(p: f64) -> f64 {
    10. * p.max(1e-9).log10()
}

struct Status {
    sampled_at: f64,
    gpu: bool,
    generated: usize,
    at: usize,
    input_power: f64,
    queued: usize,
    age_ms: f64,
    threads: usize,
    discarded: usize,
    overflows: usize,
    overloaded: bool,
    slow_blocks: u64,
    peak_us: u64,
}
impl Status {
    fn message(&self, m: &Meters, last_expiry: &mut Option<OutputExpiry>) -> Value {
        let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let mut status = json!({"sampled_at":self.sampled_at,"state":"running","provider":if self.gpu {"DmlExecutionProvider"} else {"CPUExecutionProvider"},
            "overloaded":self.overloaded,"capture_overflows":get(&m.capture_gaps),"input_db":db(self.input_power),
            "output_db":db(f64::from_bits(get(&m.output_power))),"latency_ms":get(&m.latency_us) as f64/1000.,
            "underruns":get(&m.starves),"output_underflows":get(&m.underflows),"output_discarded":get(&m.stale),
            "input_discarded":self.discarded});
        if m.debug.load(Ordering::Relaxed) {
            if let Some(event) = m.last_expiry.take() {
                *last_expiry = Some(event);
            }
            let expiry = last_expiry
                .filter(|event| event.debug_epoch == m.debug_epoch.load(Ordering::Acquire));
            let observed = m.observed_ppm.load(Ordering::Relaxed);
            status["audio_health"] = json!({
                "last_output_expiry":expiry,"raw_queue":m.queues.raw.snapshot(),"denoised_queue":m.queues.denoised.snapshot(),
                "inference_mmcss":(!self.gpu).then(||crate::scheduling::snapshot(self.threads)),
                "input_queue_overflows":self.overflows,"stale_output_samples":get(&m.stale),"backend":"rust",
                "worker_input_samples":self.at,"generated_samples":self.generated,"captured_samples":get(&m.captured),
                "denoised_samples":get(&m.filtered),"output_queue_samples":get(&m.published).saturating_sub(get(&m.consumed)),
                "clock_drift_ppm":(observed!=i64::MIN).then_some(observed),"clock_correction_ppm":m.drift_ppm.load(Ordering::Relaxed),
                "requested_samples":get(&m.requested),"played_samples":get(&m.played),"starved_samples":get(&m.starved_samples),
                "reserve_target_frames":get(&m.reserve_target),"reserve_held_frames":get(&m.reserve_held),
                "input_queue_blocks":self.queued,"peak_df_ms":get(&m.df_us) as f64/1000.,
                "peak_inference_ms":get(&m.model_us) as f64/1000.,"worker_input_age_ms":self.age_ms,
                "slow_blocks":self.slow_blocks,"peak_worker_block_ms":self.peak_us as f64/1000.
            });
        }
        status
    }
}

pub struct Control {
    pub meters: Arc<Meters>,
    status: Arc<Latest<Status>>,
    replies: Option<mpsc::Receiver<(u64, bool)>>,
    last: Option<Instant>,
    pub threads: usize,
    pub input_discarded: usize,
    pub input_overflows: usize,
    pub overloaded: bool,
    debug_epoch: u64,
    pub slow_blocks: u64,
    pub max_processor_us: u64,
}
impl Control {
    pub fn new(directory: PathBuf) -> Self {
        let meters = Arc::<Meters>::default();
        let (tx, rx) = mpsc::sync_channel(32);
        let receiver = Arc::clone(&meters);
        let (ack, replies) = mpsc::sync_channel(32);
        thread::spawn(move || commands(receiver, directory, crate::live::clock, rx, ack));
        thread::spawn(move || {
            for line in io::stdin().lock().lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    std::process::exit(1);
                }
            }
            std::process::exit(0);
        });
        Self {
            meters,
            status: Arc::default(),
            replies: Some(replies),
            last: None,
            threads: 1,
            input_discarded: 0,
            input_overflows: 0,
            overloaded: false,
            debug_epoch: 0,
            slow_blocks: 0,
            max_processor_us: 0,
        }
    }
    pub fn start_monitor(&mut self) {
        let progress = Arc::new(Latest::default());
        monitor(&self.meters, progress.clone());
        let weak = Arc::downgrade(&self.meters);
        let status = self.status.clone();
        let replies = self.replies.take().expect("one writer per session");
        thread::spawn(move || {
            let mut last_expiry = None;
            loop {
                let Some(m) = weak.upgrade() else { return };
                if write_pending(&m, &replies, &progress, &status, |s| {
                    s.message(&m, &mut last_expiry)
                })
                .is_err()
                {
                    return;
                }
                thread::sleep(Duration::from_millis(10));
            }
        });
    }
    pub fn input(
        &mut self,
        samples: &[f32],
        at: usize,
        gpu: bool,
        generated: usize,
        queued: usize,
        source_time: f64,
    ) {
        let epoch = self.meters.debug_epoch.load(Ordering::Acquire);
        if epoch != self.debug_epoch {
            self.slow_blocks = 0;
            self.max_processor_us = 0;
            self.debug_epoch = epoch;
        }
        if self
            .last
            .is_none_or(|t| t.elapsed() >= Duration::from_millis(100))
        {
            self.last = Some(Instant::now());
            self.status.publish(Status {
                sampled_at: crate::live::clock(),
                gpu,
                generated,
                at,
                queued,
                input_power: power(samples),
                age_ms: (crate::live::clock() - source_time) * 1000.,
                threads: self.threads,
                discarded: self.input_discarded,
                overflows: self.input_overflows,
                overloaded: self.overloaded,
                slow_blocks: self.slow_blocks,
                peak_us: self.max_processor_us,
            });
        }
    }
}
