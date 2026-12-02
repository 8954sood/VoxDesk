use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Microphone,
    Denoise,
    Inference,
    Output,
    IpcDrop,
    IpcDelay,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Fault {
    pub stage: Stage,
    pub at_ms: u64,
    pub duration_ms: u64,
}
impl Fault {
    pub fn start(&self) -> u64 {
        self.at_ms * MS
    }
    pub fn end(&self) -> u64 {
        self.start() + self.duration_ms * MS
    }
}

/// Play the startup prefix once, then loop the entire steady-state recording.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StageTrace {
    pub startup_us: Vec<u32>,
    pub steady_us: Vec<u32>,
}

impl StageTrace {
    pub fn costs(&self) -> impl Iterator<Item = &u32> {
        self.startup_us.iter().chain(self.steady_us.iter().cycle())
    }

    fn valid(&self) -> bool {
        !self.steady_us.is_empty()
            && self
                .startup_us
                .iter()
                .chain(&self.steady_us)
                .all(|&us| us > 0)
    }
}

/// Measured input requirements are in 48 kHz source frames, before filter delay.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineTrace {
    pub denoise: StageTrace,
    pub inference: StageTrace,
    pub first_input_frames: usize,
    pub first_output_frames: usize,
    pub lookahead_frames: usize,
    pub filter_delay_frames: usize,
    pub fir_delay_frames: usize,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Scenario {
    pub seconds: u64,
    pub seed: u64,
    pub gpu: bool,
    pub chunk_ms: usize,
    pub fixed_buffer: bool,
    pub buffer_ms: usize,
    pub packet_frames: Vec<usize>,
    pub output_period: u32,
    pub capture_jitter_us: u32,
    pub output_jitter_us: u32,
    pub inference_us: [u32; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inference_trace_us: Option<Vec<u32>>,
    pub denoise_us: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline_trace: Option<PipelineTrace>,
    pub output_ppm: i32,
    pub clock_changes: Vec<ClockChange>,
    pub quiet_ms_per_second: usize,
    pub faults: Vec<Fault>,
    pub quality: Option<QualityLimits>,
}
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct QualityLimits {
    pub max_lost_frames: usize,
    pub max_starved_frames: usize,
    pub max_age_ms: f64,
    pub min_played_fraction: f64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClockChange {
    pub at_ms: u64,
    pub ppm: i32,
}

impl Default for Scenario {
    fn default() -> Self {
        Self {
            seconds: 10,
            seed: 1,
            gpu: false,
            chunk_ms: 8,
            fixed_buffer: false,
            buffer_ms: 5,
            packet_frames: vec![480],
            output_period: 240,
            capture_jitter_us: 0,
            output_jitter_us: 0,
            inference_us: [3000, 3000],
            inference_trace_us: None,
            denoise_us: 500,
            pipeline_trace: None,
            output_ppm: 0,
            clock_changes: vec![],
            quiet_ms_per_second: 0,
            faults: vec![],
            quality: None,
        }
    }
}
pub const MS: u64 = 1_000_000;
pub const SECOND: u64 = 1_000_000_000;
pub const NEVER: u64 = u64::MAX;
pub fn sample_time(frame: usize) -> u64 {
    (frame as u64 * 1_000_000) / 48
}
impl Scenario {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=86400).contains(&self.seconds),
            "seconds must be 1..86400"
        );
        ensure!(
            matches!(self.chunk_ms, 8 | 16 | 24 | 32 | 40 | 48)
                && self.buffer_ms <= 60
                && (48..=480).contains(&self.output_period),
            "unsupported playout configuration"
        );
        ensure!(
            !self.packet_frames.is_empty()
                && self.packet_frames.iter().all(|n| (1..=4800).contains(n)),
            "packet_frames must contain packet sizes in 1..4800"
        );
        ensure!(
            self.capture_jitter_us <= 30000 && self.output_jitter_us <= 30000,
            "jitter exceeds 30 ms"
        );
        ensure!(
            self.inference_us[0] <= self.inference_us[1]
                && self.inference_us[1] <= 500000
                && self.denoise_us <= 500000,
            "invalid processing cost"
        );
        ensure!(
            self.inference_trace_us
                .as_ref()
                .is_none_or(|trace| !trace.is_empty() && trace.iter().all(|&micros| micros > 0)),
            "inference trace must contain positive hop durations in microseconds"
        );
        ensure!(
            self.quiet_ms_per_second <= 1000 && self.output_ppm.unsigned_abs() <= 500,
            "invalid quiet interval or clock rate"
        );
        if let Some(t) = &self.pipeline_trace {
            ensure!(
                self.inference_trace_us.is_none(),
                "choose one inference or pipeline trace"
            );
            ensure!(
                t.denoise.valid() && t.inference.valid(),
                "pipeline trace must contain positive durations for both stages"
            );
            ensure!(
                (1..=voxdesk_stream::audio::MAX_OUTPUT).contains(&t.first_output_frames)
                    && (t.first_output_frames..=4800).contains(&t.first_input_frames)
                    && t.lookahead_frames <= 4800
                    && t.filter_delay_frames <= 4800
                    && t.fir_delay_frames <= 4800,
                "invalid pipeline frame counts"
            );
        }
        if let Some(q) = &self.quality {
            ensure!(
                q.max_age_ms.is_finite()
                    && q.max_age_ms >= 0.
                    && (0.0..=1.0).contains(&q.min_played_fraction),
                "invalid quality limits"
            );
        }
        for (i, c) in self.clock_changes.iter().enumerate() {
            ensure!(
                c.ppm.unsigned_abs() <= 500
                    && c.at_ms < self.seconds * 1000
                    && (i == 0 || c.at_ms > self.clock_changes[i - 1].at_ms),
                "invalid clock_changes"
            );
        }
        for (i, f) in self.faults.iter().enumerate() {
            ensure!(
                f.duration_ms > 0
                    && f.at_ms < self.seconds * 1000
                    && f.duration_ms <= self.seconds * 1000 - f.at_ms,
                "fault outside simulation interval"
            );
            ensure!(
                !self.faults[..i].iter().any(|other| other.stage == f.stage
                    && other.start() < f.end()
                    && f.start() < other.end()),
                "overlapping faults for one stage"
            );
        }
        Ok(())
    }
    pub fn active(&self, stage: Stage, now: u64) -> Option<&Fault> {
        self.faults
            .iter()
            .find(|f| f.stage == stage && f.start() <= now && now < f.end())
    }
    // Faults pause an in-flight job too. Input order in the scenario is immaterial.
    pub fn completion(&self, stage: Stage, mut now: u64, mut work: u64) -> u64 {
        while let Some(f) = self
            .faults
            .iter()
            .filter(|f| f.stage == stage && f.end() > now && f.start() <= now + work)
            .min_by_key(|f| f.at_ms)
        {
            work = work.saturating_sub(f.start().saturating_sub(now));
            now = f.end();
        }
        now + work
    }
}
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn below(&mut self, max: u32) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) % (u64::from(max) + 1)
    }
}
