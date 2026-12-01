mod live;
mod model;
mod portaudio;

use anyhow::{Result, ensure};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct Config {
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
    live: Option<live::Settings>,
    input_gain: f32,
    output_gain: f32,
    stimulus: Option<PathBuf>,
    result: PathBuf,
}
fn floats(p: &Path) -> Result<Vec<f32>> {
    let raw = std::fs::read(p)?;
    ensure!(raw.len() % 4 == 0, "Unaligned float file");
    Ok(raw
        .chunks_exact(4)
        .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
        .collect())
}
pub fn write_floats(path: &Path, samples: &[f32]) -> Result<()> {
    use std::io::Write;
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    for x in samples {
        w.write_all(&x.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}
fn main() -> Result<()> {
    let c: Config = serde_json::from_reader(std::fs::File::open(
        std::env::args_os()
            .nth(1)
            .ok_or_else(|| anyhow::anyhow!("config path required"))?,
    )?)?;
    ensure!(
        (1..=8).contains(&c.threads) && c.input_gain.is_finite() && c.output_gain.is_finite(),
        "Invalid processing parameters"
    );
    if let Some(s) = &c.live {
        s.validate(c.stimulus.is_some())?;
    }
    let mut proc = model::Processor::new(&c)?;
    if let Some(s) = &c.live {
        let samples = c.stimulus.as_ref().map(|p| floats(p)).transpose()?;
        return live::run(&c, s, samples.as_deref(), proc);
    }
    let audio = floats(
        c.stimulus
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Missing offline input"))?,
    )?;
    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create(&c.result)?);
    ensure!(
        audio.len().is_multiple_of(480),
        "Offline streaming fixture must end on a 480-sample boundary"
    );
    let mut denoiser = model::Denoiser::new(&c)?;
    for block in audio.chunks_exact(480) {
        proc.process(&denoiser.process(block.try_into()?, c.input_gain)?, |s| {
            for x in s {
                out.write_all(&x.to_le_bytes())?;
            }
            Ok(())
        })?;
    }
    Ok(())
}
