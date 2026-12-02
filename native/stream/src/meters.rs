use std::sync::atomic::{AtomicBool, AtomicU64};
#[derive(Default)]
pub struct Meters {
    pub taps: crate::recording::Taps,
    pub capture_period: AtomicU64,
    pub captured: AtomicU64,
    pub filtered: AtomicU64,
    pub generated: AtomicU64,
    pub consumed: AtomicU64,
    pub published: AtomicU64,
    pub publication_budget_frames: AtomicU64,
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
    pub output_power: AtomicU64,
}
pub fn power(x: &[f32]) -> f64 {
    x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len().max(1) as f64
}
