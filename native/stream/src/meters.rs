use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
/// Single producer and single consumer update independent counters. Times use
/// the same monotonic clock as the device trace. No audio is retained.
#[derive(Default)]
pub struct QueueMeter {
    published: AtomicU64,
    last_publish_us: AtomicU64,
    taken: AtomicU64,
    peak_blocks: AtomicU64,
    full: AtomicU64,
    last_full_sample: AtomicU64,
    last_full_us: AtomicU64,
    last_full_consumer_start_us: AtomicU64,
    last_full_consumer_finish_us: AtomicU64,
    entered_us: AtomicU64,
    finished_us: AtomicU64,
    peak_service_us: AtomicU64,
    service_us: AtomicU64,
    over_10ms: AtomicU64,
}
impl QueueMeter {
    pub fn publish(&self, depth: usize, sample: usize, now: u64, full: bool) {
        self.last_publish_us.store(now, Relaxed);
        self.published.fetch_add(1, Relaxed);
        self.peak_blocks.fetch_max(depth as u64, Relaxed);
        if full {
            self.last_full_sample.store(sample as u64, Relaxed);
            self.last_full_us.store(now, Relaxed);
            self.last_full_consumer_start_us
                .store(self.entered_us.load(Relaxed), Relaxed);
            self.last_full_consumer_finish_us
                .store(self.finished_us.load(Relaxed), Relaxed);
            self.full.fetch_add(1, Relaxed);
        }
    }
    pub fn enter(&self, now: u64) {
        self.taken.fetch_add(1, Relaxed);
        self.entered_us.store(now, Relaxed);
    }
    pub fn finish(&self, now: u64) {
        self.finished_us.store(now, Relaxed);
        let start = self.entered_us.load(Relaxed);
        if start != 0 {
            let elapsed = now.saturating_sub(start);
            self.peak_service_us.fetch_max(elapsed, Relaxed);
            self.service_us.fetch_add(elapsed, Relaxed);
            self.over_10ms
                .fetch_add(u64::from(elapsed > 10_000), Relaxed);
        }
    }
    pub fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({"publish_attempts":self.published.load(Relaxed),
            "last_publish_us":self.last_publish_us.load(Relaxed),"taken":self.taken.load(Relaxed),"peak_blocks":self.peak_blocks.load(Relaxed),
            "full":self.full.load(Relaxed),
            "last_full":(self.full.load(Relaxed)>0).then(|| serde_json::json!({
                "sample":self.last_full_sample.load(Relaxed),"at_us":self.last_full_us.load(Relaxed),
                "consumer_start_us":self.last_full_consumer_start_us.load(Relaxed),
                "consumer_finish_us":self.last_full_consumer_finish_us.load(Relaxed)})),"consumer_start_us":self.entered_us.load(Relaxed),
            "consumer_finish_us":self.finished_us.load(Relaxed),"peak_service_us":self.peak_service_us.load(Relaxed),"service_us":self.service_us.load(Relaxed),"blocks_over_10ms":self.over_10ms.load(Relaxed)})
    }
}
#[derive(Default)]
pub struct InputQueues {
    pub raw: QueueMeter,
    pub denoised: QueueMeter,
}
/// The most overdue discarded prefix in one VAC callback. Contains no PCM.
#[derive(Clone, Copy, serde::Serialize)]
pub struct OutputExpiry {
    #[serde(skip)]
    pub debug_epoch: u64,
    pub callback_qpc_s: f64,
    pub callback_interval_ms: Option<f64>,
    pub requested_frames: usize,
    pub age_ms: f64,
    pub deadline_ms: f64,
    pub dropped_frames: usize,
    pub later_hops: usize,
}
#[derive(Default)]
pub struct Meters {
    pub taps: crate::recording::Taps,
    pub queues: InputQueues,
    pub capture_period: AtomicU64,
    pub captured: AtomicU64,
    pub filtered: AtomicU64,
    pub generated: AtomicU64,
    pub consumed: AtomicU64,
    pub published: AtomicU64,
    pub capture_gaps: AtomicU64,
    pub observed_ppm: std::sync::atomic::AtomicI64,
    pub drift_ppm: std::sync::atomic::AtomicI64,
    pub model_us: AtomicU64,
    pub df_us: AtomicU64,
    pub debug: AtomicBool,
    pub debug_epoch: AtomicU64,
    pub reserve_target: AtomicU64,
    pub reserve_held: AtomicU64,
    pub requested: AtomicU64,
    pub played: AtomicU64,
    pub starved_samples: AtomicU64,
    pub latency_us: AtomicU64,
    pub starves: AtomicU64,
    pub underflows: AtomicU64,
    pub stale: AtomicU64,
    pub last_expiry: crate::telemetry::Latest<OutputExpiry>,
    pub output_power: AtomicU64,
}
pub fn power(x: &[f32]) -> f64 {
    x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len().max(1) as f64
}
