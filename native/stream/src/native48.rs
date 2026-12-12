//! RefSeparate48. The recurrent state and both FFT plans live on the inference thread.
use crate::{Config, floats};
use anyhow::{Context, Result, ensure};
use ort::{
    session::{IoBinding, Session},
    value::{DynValue, Tensor},
};
use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use std::{sync::Arc, time::Instant};
const N: usize = 1536;
const H: usize = N / 4;
const B: usize = N / 2 + 1;

pub struct Native {
    startup: crate::model::Startup,
    bindings: [IoBinding; 2],
    session: Session,
    wave: Tensor<f32>,
    zeros: Tensor<f32>,
    gate: Tensor<f32>,
    state: Option<[DynValue; 3]>,
    next: usize,
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex32>,
    bins: Vec<Complex32>,
    hann: [f32; N],
    window: [f32; N],
    signal: [f32; N],
    weight: [f32; N],
    filled: usize,
    trim: usize,
    gain: f32,
    advance: usize,
    eq: [f32; B],
}
impl Drop for Native {
    fn drop(&mut self) {
        for b in &mut self.bindings {
            b.clear_inputs();
        }
    }
}
impl Native {
    pub fn new(c: &Config) -> Result<Self> {
        ensure!(!c.gpu, "Native 48 kHz supports CPU inference only");
        let env = ort::init_from(&c.ort_library)?
            .with_telemetry(false)
            .build()?;
        let err =
            |e: ort::Error<ort::session::builder::SessionBuilder>| anyhow::anyhow!(e.to_string());
        let builder = || -> Result<_> {
            Session::builder(&env)?
                .with_intra_threads(c.threads)
                .map_err(err)?
                .with_inter_threads(1)
                .map_err(err)?
                .with_config_entry("session.intra_op.allow_spinning", "0")
                .map_err(err)
        };
        let voice = floats(&c.reference)?;
        ensure!(
            voice.len() == 144000
                && voice.iter().all(|x| x.is_finite())
                && voice.iter().any(|x| x.abs() > 1e-5),
            "Expected 3 seconds of native 48 kHz speech"
        );
        let mut encoder = builder()?.commit_from_file(&c.enroll)?;
        let profile =
            encoder.run(ort::inputs!["enroll"=>Tensor::from_array(([1,144000],voice))?])?;
        let mut options = builder()?;
        if c.threads > 1 && c.live.is_some() {
            options = options
                .with_thread_manager(crate::scheduling::AudioWorkers)
                .map_err(err)?;
        }
        let session = options.commit_from_file(&c.chunk)?;
        let mut bindings = [session.create_binding()?, session.create_binding()?];
        let a = ort::memory::Allocator::default();
        for b in &mut bindings {
            for key in ["mag", "k", "v", "rel", "shape", "energy"] {
                b.bind_input(key, &profile[key])?;
            }
            b.bind_output("frames", Tensor::<f32>::new(&a, [1, 1, 2 * B])?)?;
            for key in ["h_out", "c_out"] {
                b.bind_output(key, Tensor::<f32>::new(&a, [6_usize, 32, 256])?)?;
            }
            b.bind_output("g_out", Tensor::<f32>::new(&a, [1_usize, 1, 64])?)?;
        }
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(N);
        let ifft = planner.plan_fft_inverse(N);
        let scratch = vec![
            Complex32::default();
            fft.get_inplace_scratch_len()
                .max(ifft.get_inplace_scratch_len())
        ];
        let mut m = Self {
            startup: Default::default(),
            bindings,
            session,
            wave: Tensor::from_array(([1, 1, 2 * B], vec![0.; 2 * B]))?,
            zeros: Tensor::from_array(([6, 32, 256], vec![0.; 6 * 32 * 256]))?,
            gate: Tensor::from_array(([1, 1, 64], vec![0.; 64]))?,
            state: None,
            next: 0,
            fft,
            ifft,
            scratch,
            bins: vec![Complex32::default(); N],
            hann: std::array::from_fn(|i| {
                (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / N as f64).cos()) as f32
            }),
            window: [0.; N],
            signal: [0.; N],
            weight: [0.; N],
            filled: 0,
            trim: N / 2,
            gain: c.output_gain,
            // Advance by complete native hops. Never expose unstable window edges.
            advance: if c.advance == 0 { 0 } else { N / 2 },
            // Smooth +1.5 dB consonant shelf from 3 to 8 kHz on separated bins only.
            eq: std::array::from_fn(|k| {
                if c.clarity {
                    let t = ((k as f32 * 48000. / N as f32 - 3000.) / 5000.).clamp(0., 1.);
                    1. + (10f32.powf(1.5 / 20.) - 1.) * t * t * (3. - 2. * t)
                } else {
                    1.
                }
            }),
        };
        for _ in 0..12 {
            m.hop(&mut |_| Ok(()))?;
        }
        m.reset();
        Ok(m)
    }
    pub fn reset(&mut self) {
        self.startup = Default::default();
        self.state = None;
        self.next = 0;
        self.filled = 0;
        self.trim = N / 2 - self.advance;
        self.window.fill(0.);
        self.signal.fill(0.);
        self.weight.fill(0.);
    }
    fn lead(c: &Config) -> Result<Vec<f32>> {
        if !c.prewarm {
            return Ok(Vec::new());
        }
        let voice = floats(&c.reference)?;
        ensure!(voice.len() == 144000, "Invalid 48 kHz enrollment");
        let mut prefix = voice[96000..].to_vec();
        prefix.resize(141 * H, 0.);
        Ok(prefix)
    }
    pub fn prime(&mut self, c: &Config) -> Result<()> {
        let prefix = Self::lead(c)?;
        self.trim += prefix.len();
        self.push(
            &prefix,
            |_| anyhow::bail!("Unexpected profile output"),
            |_| {},
        )
    }
    fn drain(&mut self, emit: &mut impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
        if self.trim > 0 {
            self.trim -= H;
        } else {
            let mut out: [f32; H] = std::array::from_fn(|i| {
                let i = i + self.advance;
                (self.gain * self.signal[i] / self.weight[i].max(1e-8)).clamp(-0.98, 0.98)
            });
            ensure!(
                out.iter().all(|x| x.is_finite()),
                "Invalid native 48 kHz output"
            );
            self.startup.apply(&mut out, self.gain);
            emit(&out)?;
        }
        for buf in [&mut self.signal, &mut self.weight] {
            buf.copy_within(H.., 0);
            buf[N - H..].fill(0.);
        }
        Ok(())
    }
    fn hop(&mut self, emit: &mut impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
        // The ONNX graph applies its two analysis windows in the spectral domain.
        for (z, x) in self.bins.iter_mut().zip(&self.window) {
            *z = Complex32::new(*x, 0.);
        }
        self.fft
            .process_with_scratch(&mut self.bins, &mut self.scratch);
        let w = self.wave.try_extract_tensor_mut::<f32>()?.1;
        for i in 0..B {
            w[i] = self.bins[i].re;
            w[i + B] = self.bins[i].im;
        }
        let b = &mut self.bindings[self.next];
        b.bind_input("wav", &self.wave)?;
        if let Some(state) = &self.state {
            for (key, v) in ["h", "c", "g"].into_iter().zip(state) {
                b.bind_input(key, v)?;
            }
        } else {
            b.bind_input("h", &self.zeros)?;
            b.bind_input("c", &self.zeros)?;
            b.bind_input("g", &self.gate)?;
        }
        let mut outputs = self.session.run_binding(b)?;
        let y = outputs["frames"].try_extract_tensor::<f32>()?.1;
        for i in 0..B {
            self.bins[i] = Complex32::new(y[i], y[i + B]) * self.eq[i];
        }
        self.bins[0].im = 0.;
        self.bins[N / 2].im = 0.;
        for i in 1..N / 2 {
            self.bins[N - i] = self.bins[i].conj();
        }
        self.state = Some([
            outputs.remove("h_out").context("h_out")?,
            outputs.remove("c_out").context("c_out")?,
            outputs.remove("g_out").context("g_out")?,
        ]);
        drop(outputs);
        self.next ^= 1;
        self.ifft
            .process_with_scratch(&mut self.bins, &mut self.scratch);
        for i in 0..N {
            let w = self.hann[i];
            self.signal[i] += self.bins[i].re * (w / N as f32);
            self.weight[i] += w * w;
        }
        self.drain(emit)
    }
    pub fn push(
        &mut self,
        input: &[f32],
        mut emit: impl FnMut(&[f32]) -> Result<()>,
        mut timed: impl FnMut(f64),
    ) -> Result<()> {
        for &x in input {
            if self.filled == N / 2 {
                self.window.copy_within(..N / 2, N / 2);
                self.window[0] = x;
                for i in 1..N / 2 {
                    self.window[i] = self.window[N - i];
                }
                let t = Instant::now();
                self.hop(&mut emit)?;
                timed(t.elapsed().as_secs_f64() * 1000.);
                self.window.copy_within(H.., 0);
                self.filled = N - H;
            }
            self.window[self.filled] = x;
            self.filled += 1;
            if self.filled == N {
                let t = Instant::now();
                self.hop(&mut emit)?;
                timed(t.elapsed().as_secs_f64() * 1000.);
                self.window.copy_within(H.., 0);
                self.filled = N - H;
            }
        }
        Ok(())
    }
    pub fn file(
        &mut self,
        c: &Config,
        audio: &[f32],
        mut emit: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        self.reset();
        if audio.is_empty() {
            return Ok(());
        }
        let mut input = Self::lead(c)?;
        self.trim += input.len();
        input.reserve(audio.len());
        let delay = if c.denoise {
            c.df_delay - c.df_advance
        } else {
            0
        };
        let mut df = crate::model::Denoiser::optional(c)?;
        for start in (0..audio.len() + delay).step_by(480) {
            let mut block = [0.; 480];
            let n = audio.len().saturating_sub(start).min(480);
            if n > 0 {
                block[..n].copy_from_slice(&audio[start..start + n]);
            }
            let out = crate::model::filter(&mut df, &block, c.input_gain)?;
            let begin = delay.saturating_sub(start).min(480);
            let end = (audio.len() + delay - start).min(480);
            input.extend_from_slice(&out[begin..end]);
        }
        let audio = &input;
        let period = 2 * (audio.len().saturating_sub(1)).max(1);
        for start in (0..=audio.len()).step_by(H) {
            for (i, x) in self.window.iter_mut().enumerate() {
                let p = (start + i).abs_diff(N / 2) % period;
                *x = audio[p.min(period - p).min(audio.len() - 1)];
            }
            self.hop(&mut emit)?;
        }
        for _ in 0..(N / 2 - self.advance) / H {
            self.drain(&mut emit)?;
        }
        Ok(())
    }
}

pub fn probe(c: &Config) -> Result<()> {
    use crate::model::Processor;
    let audio = floats(c.stimulus.as_ref().context("Missing stimulus")?)?;
    ensure!(
        audio.len() >= 48000 && c.native48,
        "48 kHz probe needs at least one second"
    );
    let mut p = Processor::new(c)?;
    let mut expected = Vec::new();
    p.file(c, &audio, |x| {
        expected.extend_from_slice(x);
        Ok(())
    })?;
    p.restart_after_gap(c, 0)?;
    p.prime_native(c)?;
    let mut df = crate::model::Denoiser::optional(c)?;
    p.enable_trace();
    let mut live = Vec::new();
    let mut arrivals = Vec::with_capacity(audio.len() / H + 1);
    let mut ready = 0f64;
    let t = Instant::now();
    for (i, x) in audio.chunks_exact(480).enumerate() {
        // Replay measured publication times against the production render ring.
        // Capture is periodic here. The jitter scenario exercises clock variation.
        let start = Instant::now();
        let at = ready.max((i + 1) as f64 * 0.010);
        let block = crate::model::filter(&mut df, x.try_into()?, c.input_gain)?;
        p.process(&block, false, |y| {
            arrivals.push(at + start.elapsed().as_secs_f64());
            live.extend_from_slice(y);
            Ok(())
        })?;
        ready = at + start.elapsed().as_secs_f64();
    }
    let rtf = t.elapsed().as_secs_f64() * 48000. / audio.len() as f64;
    ensure!(
        live.len() + N + 480 + if c.denoise { c.df_delay } else { 0 } >= audio.len()
            && live.len() <= audio.len(),
        "Missing live output"
    );
    let peak = live.iter().map(|x| x.abs()).fold(0f32, f32::max);
    let error = live
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    ensure!(
        peak > 1e-5 && error < 1e-5,
        "Stream mismatch {error}, peak {peak}"
    );
    let mut playback = Vec::new();
    for (fixed, ms) in [(false, 20), (true, 10), (true, 15), (true, 20)] {
        use voxdesk_stream::audio::{MAX_OUTPUT, OUTPUT_CAPACITY, Output, PlaybackConfig, Render};
        let (mut tx, rx) = rtrb::RingBuffer::new(OUTPUT_CAPACITY);
        let mut render = Render::new(
            PlaybackConfig {
                period: 240,
                chunk_ms: 8,
                buffer_ms: ms,
                fixed_buffer: fixed,
                trace: false,
                stage_timing: false,
            },
            rx,
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
            None,
            audio.len() + 48000,
        );
        let mut tick = 0;
        for (i, (&time, hop)) in arrivals.iter().zip(live.chunks_exact(H)).enumerate() {
            while tick as f64 * 0.005 < time {
                render.fill_at(&mut [0.; 240], 1, false, tick as f64 * 0.005);
                tick += 1;
            }
            let mut packet = Output {
                first: i as f64 * H as f64 / 48000.,
                len: H,
                pcm: [0.; MAX_OUTPUT + 1],
            };
            packet.pcm[..H].copy_from_slice(hop);
            ensure!(tx.push(packet).is_ok(), "Render full");
        }
        let q = &render.report;
        playback.push(serde_json::json!({"fixed":fixed,"buffer_ms":ms,"starved":q.starved,"stale":q.stale,"priming":q.priming,"played":q.played}));
    }
    let times = &mut p.inference;
    times.sort_by(f64::total_cmp);
    println!(
        "{}",
        serde_json::json!({"playback":playback,"rtf":rtf,"hops":times.len(),"ms50":times[times.len()/2],"ms99":times[times.len()*99/100],"max":times.last(),"over8":times.iter().filter(|x|**x>8.).count(),"peak":peak,"samples":live.len(),"max_diff":error})
    );
    Ok(())
}
