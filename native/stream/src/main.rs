mod control;
use voxdesk_stream::timing;

#[derive(Debug, Clone, Copy)]
enum Fault {
    Denoise,
    Input,
    Output,
    Model,
}
impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Fault {}
mod live;
mod model;
mod native48;
mod portaudio;
mod scheduling;

use anyhow::{Result, ensure};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct Config {
    #[serde(default)]
    native48: bool,
    #[serde(default)]
    clarity: bool,
    ort_library: PathBuf,
    df_library: PathBuf,
    weights: PathBuf,
    chunk: PathBuf,
    enroll: PathBuf,
    reference: PathBuf,
    gpu: bool,
    threads: usize,
    fir: Vec<f32>,
    win: Vec<f32>,
    #[serde(default = "enabled")]
    denoise: bool,
    #[serde(default = "default_df_delay")]
    df_delay: usize,
    #[serde(default = "default_df_advance")]
    df_advance: usize,
    #[serde(default = "default_advance")]
    advance: usize,
    #[serde(default)]
    prewarm: bool,
    live: Option<live::Settings>,
    input_gain: f32,
    output_gain: f32,
    stimulus: Option<PathBuf>,
    result: PathBuf,
}
impl Config {
    fn synthesis_delay(&self) -> usize {
        if self.native48 { 0 } else { self.fir.len() - 1 }
    }
}
fn enabled() -> bool {
    true
}
fn default_df_delay() -> usize {
    480
}
fn default_df_advance() -> usize {
    264
}
fn default_advance() -> usize {
    312
}

fn floats(p: &Path) -> Result<Vec<f32>> {
    let raw = std::fs::read(p)?;
    ensure!(raw.len() % 4 == 0, "Unaligned float file");
    Ok(raw
        .chunks_exact(4)
        .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
        .collect())
}
pub use voxdesk_stream::recording::write_floats;
fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err:#}");
            std::process::ExitCode::from(match err.downcast_ref::<Fault>() {
                Some(Fault::Denoise) => 23,
                Some(Fault::Input) => 20,
                Some(Fault::Output) => 21,
                Some(Fault::Model) => 22,
                None => 1,
            })
        }
    }
}
fn run() -> Result<()> {
    let c: Config = serde_json::from_reader(std::fs::File::open(
        std::env::args_os()
            .nth(1)
            .ok_or_else(|| anyhow::anyhow!("config path required"))?,
    )?)?;
    ensure!(
        (1..=8).contains(&c.threads) && c.input_gain.is_finite() && c.output_gain.is_finite(),
        "Invalid processing parameters"
    );
    ensure!(
        matches!(c.df_delay, 480 | 1440)
            && matches!(c.df_advance, 0 | 264)
            && (c.df_advance == 0 || c.df_delay == 480)
            && matches!(c.advance, 0 | 288 | 312),
        "Invalid model timing"
    );
    if let Some(s) = &c.live {
        s.validate(c.stimulus.is_some())?;
    }
    if let Some(mode) = std::env::args_os().nth(2) {
        if mode == "--probe-native48" {
            return native48::probe(&c);
        }
        ensure!(mode == "--probe", "Unknown mode");
        use ort::ep::ExecutionProvider;
        let _env = ort::init_from(&c.ort_library)?
            .with_telemetry(false)
            .build()?;
        let gpu = ort::ep::DirectML::is_available()?;
        if c.denoise {
            let mut df = model::Denoiser::new(&c)?;
            let mut energy = 0.;
            for step in 0..40 {
                let frame =
                    std::array::from_fn(|i| (((step * 480 + i) as f32 * 0.025).sin()) * 0.12);
                let enhanced = df.process(&frame, 1.)?;
                energy += enhanced.iter().map(|v| v * v).sum::<f32>();
            }
            ensure!(
                energy.is_finite() && energy > 0.,
                "DeepFilterNet3 probe produced no signal"
            );
        }
        println!("{}", serde_json::json!({"directml":gpu}));
        return Ok(());
    }
    if let Some(s) = &c.live {
        let samples = c.stimulus.as_ref().map(|p| floats(p)).transpose()?;
        return live::run(&c, s, samples.as_deref());
    }
    let mut proc = model::Processor::new(&c)?;
    let audio = floats(
        c.stimulus
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Missing offline input"))?,
    )?;
    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create(&c.result)?);
    let mut skip = c.synthesis_delay();
    let mut written = 0;
    proc.file(&c, &audio, |pcm| {
        let cut = skip.min(pcm.len());
        skip -= cut;
        let take = (pcm.len() - cut).min(audio.len() - written);
        for x in &pcm[cut..cut + take] {
            out.write_all(&x.to_le_bytes())?;
        }
        written += take;
        Ok(())
    })?;
    ensure!(written == audio.len(), "Incomplete file synthesis");
    out.flush()?;
    Ok(())
}
