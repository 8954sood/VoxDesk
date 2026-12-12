use crate::{Config, floats};
use anyhow::{Context, Result, ensure};
use libloading::Library;
use ort::{
    ep,
    memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType},
    session::{IoBinding, Session},
    value::Tensor,
};
use std::{ffi::c_void, time::Instant};

// VoxLock was trained with a centered 512-sample window and 128-sample hops.
use voxdesk_stream::audio::{FFT, HOP, MAX_OUTPUT};

// Only the last eight downsampled inputs of one tapered analysis window are estimated.
const PREVIEW_SAMPLES: usize = 8;

type Frame = unsafe extern "C" fn(*mut c_void, *const f32, *mut f32) -> bool;
type Free = unsafe extern "C" fn(*mut c_void);

pub struct Denoiser {
    handle: *mut c_void,
    frame: Frame,
    free: Free,
    reset: unsafe extern "C" fn(*mut c_void) -> bool,
    _library: Library,
}
impl Denoiser {
    pub fn optional(c: &Config) -> Result<Option<Self>> {
        c.denoise.then(|| Self::new(c)).transpose()
    }
    pub fn new(c: &Config) -> Result<Self> {
        let weights = std::fs::read(&c.weights)?;
        // The launcher resolves the bundled weight-free library and checks model hashes.
        unsafe {
            let library = Library::new(&c.df_library)?;
            let create =
                library
                    .get::<unsafe extern "C" fn(*const u8, usize, usize, usize) -> *mut c_void>(
                        b"vox_df3_create_stream",
                    )?;
            let frame = *library.get(b"vox_df3_frame")?;
            let free = *library.get(b"vox_df3_free")?;
            let reset = *library.get(b"vox_df3_reset")?;
            let handle = create(weights.as_ptr(), weights.len(), c.df_delay, c.df_advance);
            ensure!(!handle.is_null(), "DeepFilterNet3 initialization failed");
            Ok(Self {
                handle,
                frame,
                free,
                reset,
                _library: library,
            })
        }
    }
}
impl Denoiser {
    pub fn reset(&mut self) -> Result<()> {
        ensure!(
            unsafe { (self.reset)(self.handle) },
            "DeepFilterNet3 reset failed"
        );
        Ok(())
    }
    pub fn process(&mut self, block: &[f32; 480], gain: f32) -> Result<[f32; 480]> {
        let input = block.map(|x| x * gain);
        let mut result = [0.; 480];
        ensure!(
            unsafe { (self.frame)(self.handle, input.as_ptr(), result.as_mut_ptr()) },
            "DeepFilterNet3 frame failed"
        );
        Ok(result)
    }
}
pub fn filter(df: &mut Option<Denoiser>, samples: &[f32; 480], gain: f32) -> Result<[f32; 480]> {
    match df {
        Some(denoiser) => denoiser.process(samples, gain),
        None => Ok(samples.map(|x| x * gain)),
    }
}
impl Drop for Denoiser {
    fn drop(&mut self) {
        unsafe { (self.free)(self.handle) }
    }
}

struct FrameSession {
    session: Session,
    bindings: [IoBinding; 2],
    waveform: Tensor<f32>,
}
struct Separator {
    _env: ort::environment::Environment,
    single: FrameSession,
    pair: Option<FrameSession>,
    current: usize,
    zeros: Tensor<f32>,
    state: Option<[ort::value::DynValue; 2]>,
}
impl Drop for Separator {
    fn drop(&mut self) {
        // Inputs of either graph may alias the other graph's preallocated
        // recurrent outputs. Unbind every reader while all outputs are alive.
        self.state = None;
        for graph in std::iter::once(&mut self.single).chain(self.pair.as_mut()) {
            for binding in &mut graph.bindings {
                binding.clear_inputs();
            }
        }
    }
}

impl Separator {
    fn new(c: &Config) -> Result<Self> {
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
                .map_err(err)?
                .with_config_entry("session.inter_op.allow_spinning", "0")
                .map_err(err)
        };
        let mut encoder = builder()?.commit_from_file(&c.enroll)?;
        let voice = floats(&c.reference)?;
        ensure!(voice.len() == 48000, "Expected a three-second enrollment");
        let sample = Tensor::from_array(([1, 48000], voice))?;
        let features = encoder.run(ort::inputs!["enroll"=>sample])?;
        let mut options = builder()?;
        if !c.gpu && c.live.is_some() {
            options = options
                .with_thread_manager(crate::scheduling::AudioWorkers)
                .map_err(err)?;
            if c.chunk.file_stem().is_some_and(|s| s == "chunk_int8")
                && c.live.as_ref().is_some_and(|s| {
                    s.chunk_ms == 8
                        && s.buffer_ms == 0
                        && (c.threads == 3
                            || (c.threads == 2 && s.period == 240 && !s.fixed_buffer))
                })
                && c.denoise
                && c.df_advance != 0
            {
                options = options
                    .with_config_entry("session.intra_op.allow_spinning", "1")
                    .map_err(err)?
                    .with_config_entry("session.force_spinning_stop", "1")
                    .map_err(err)?;
            }
        }
        if c.gpu {
            options = options
                .with_memory_pattern(false)
                .map_err(err)?
                .with_parallel_execution(false)
                .map_err(err)?
                .with_execution_providers([ep::DirectML::default()
                    .with_device_id(0)
                    .build()
                    .error_on_failure()])
                .map_err(err)?;
        }
        let eligible = c.gpu
            && c.threads == 1
            && c.denoise
            && c.df_advance == 264
            && c.chunk.file_name().is_some_and(|n| n == "chunk_fp16.onnx")
            && c.live.as_ref().is_some_and(|s| {
                s.chunk_ms == 8 && s.buffer_ms == 0 && !s.fixed_buffer && s.period == 240
            });
        let zeros = Tensor::from_array(([6, 32, 256], vec![0f32; 6 * 32 * 256]))?;
        let make_session = |options: ort::session::builder::SessionBuilder,
                            hops: usize|
         -> Result<FrameSession> {
            let samples = FFT + (hops - 1) * HOP;
            let session = options
                .with_dimension_override("S", samples as i64)
                .map_err(err)?
                .commit_from_file(&c.chunk)?;
            let device = if c.gpu {
                AllocationDevice::DIRECTML
            } else {
                AllocationDevice::CPU
            };
            let memory = MemoryInfo::new(device, 0, AllocatorType::Device, MemoryType::Default)?;
            let allocator = ort::memory::Allocator::new(&session, memory)?;
            let mut bindings = [session.create_binding()?, session.create_binding()?];
            for b in &mut bindings {
                for (i, key) in ["enroll_n", "k", "v"].iter().enumerate() {
                    b.bind_input(*key, &features[i])?;
                }
                b.bind_output(
                    "frames",
                    Tensor::<f32>::new(&ort::memory::Allocator::default(), [1, hops, FFT])?,
                )?;
                for key in ["h_out", "c_out"] {
                    b.bind_output(key, Tensor::<f32>::new(&allocator, [6_i64, 32, 256])?)?;
                }
            }
            Ok(FrameSession {
                session,
                bindings,
                waveform: Tensor::from_array(([1, samples], vec![0.; samples]))?,
            })
        };
        // Clone after registering the EP: the fixed graphs use the same DML
        // provider factory, adapter and command queue. Both bindings keep the
        // producing OrtValues alive while the next graph consumes h and c.
        let pair = if eligible {
            match make_session(options.clone(), 2) {
                Ok(session) => Some(session),
                Err(error) => {
                    eprintln!(
                        "DirectML paired graph unavailable, using single-hop inference: {error:#}"
                    );
                    None
                }
            }
        } else {
            None
        };
        let single = make_session(options, 1)?;
        let mut separator = Self {
            _env: env,
            single,
            pair,
            current: 0,
            zeros,
            state: None,
        };
        // First-run kernel setup must finish before either endpoint starts.
        for _ in 0..12 {
            separator.run(&[0.; 512], &mut [0.; 512])?;
        }
        if separator.pair.is_some() {
            for _ in 0..2 {
                separator.run(&[0.; FFT + HOP], &mut [0.; FFT * 2])?;
            }
        }
        separator.reset();
        Ok(separator)
    }
    fn reset(&mut self) {
        self.state = None;
    }
    fn run(&mut self, input: &[f32], out: &mut [f32]) -> Result<()> {
        let active = if input.len() == FFT {
            &mut self.single
        } else {
            self.pair.as_mut().context("Paired session unavailable")?
        };
        active
            .waveform
            .try_extract_tensor_mut::<f32>()?
            .1
            .copy_from_slice(input);
        let binding = &mut active.bindings[self.current];
        binding.bind_input("wav", &active.waveform)?;
        for (idx, key) in ["h", "c"].into_iter().enumerate() {
            if let Some(s) = &self.state {
                binding.bind_input(key, &s[idx])?;
            } else {
                binding.bind_input(key, &self.zeros)?;
            }
        }
        let mut outputs = active.session.run_binding(binding)?;
        out.copy_from_slice(outputs["frames"].try_extract_tensor::<f32>()?.1);
        self.state = Some([
            outputs.remove("h_out").unwrap(),
            outputs.remove("c_out").unwrap(),
        ]);
        self.current ^= 1;
        Ok(())
    }
}

// Double-length delay line keeps the inner FIR loops contiguous at wraparound.
struct Fir {
    taps: Vec<f32>,
    data: Vec<f32>,
    index: usize,
}
impl Fir {
    fn new(taps: Vec<f32>, size: usize) -> Self {
        Self {
            taps,
            data: vec![0.; size * 2],
            index: 0,
        }
    }
    fn put(&mut self, x: f32) {
        let n = self.data.len() / 2;
        self.index = if self.index == 0 {
            n - 1
        } else {
            self.index - 1
        };
        self.data[self.index] = x;
        self.data[self.index + n] = x;
    }
    fn value_after_hold(&self, samples: usize) -> f32 {
        let history = &self.data[self.index..];
        self.taps
            .iter()
            .enumerate()
            .map(|(j, tap)| tap * history[j.saturating_sub(samples)])
            .sum()
    }
    fn value(&self, phase: usize, step: usize) -> f32 {
        self.taps[phase..]
            .iter()
            .step_by(step)
            .zip(&self.data[self.index..])
            .map(|(a, b)| a * b)
            .sum()
    }
}
// One shot, using only the already synthesized 48 kHz block. Never re-arm
// between words. Test before output gain so raising playback volume doesn't
// turn a faint startup tick into a detected onset.
#[derive(Default)]
pub(crate) struct Startup {
    elapsed: usize,
}

impl Startup {
    pub(crate) fn apply(&mut self, block: &mut [f32], gain: f32) {
        const LIMIT: usize = 120 * 48;
        const RELEASE: usize = 8 * 48;
        const FLOOR: f32 = 1. / 32.;
        if self.elapsed >= LIMIT || block.is_empty() {
            return;
        }
        // A peak above -56 dBFS or sustained sound above -68 dBFS
        // opens the path permanently. Use only quiet samples already in
        // this block to ramp up, never fade the onset or buffer another hop.
        let onset = block.iter().position(|x| x.abs() >= 0.00158 * gain);
        let power = block.iter().map(|x| x * x).sum::<f32>();
        let curve = |t: f32| FLOOR + (1. - FLOOR) * t * t * (3. - 2. * t);
        let release = |n: usize| curve(n.saturating_sub(LIMIT - RELEASE) as f32 / RELEASE as f32);
        if onset.is_some() || power >= (0.0004 * gain).powi(2) * block.len() as f32 {
            if self.elapsed > 0 {
                let n = onset
                    .unwrap_or(block.len())
                    .min(48)
                    .min(LIMIT - self.elapsed);
                let from = release(self.elapsed);
                for (i, x) in block[..n].iter_mut().enumerate() {
                    let t = (i + 1) as f32 / n as f32;
                    *x *= from + (1. - from) * t * t * (3. - 2. * t);
                }
            }
            self.elapsed = LIMIT;
            return;
        }
        for x in block.iter_mut().take(LIMIT - self.elapsed) {
            self.elapsed += 1;
            *x *= release(self.elapsed);
        }
    }
}

pub struct Processor {
    startup: Startup,
    sep: Option<Separator>,
    native: Option<Box<crate::native48::Native>>,
    down: Fir,
    up: Fir,
    phase: usize,
    skip: usize,
    window: [f32; 512],
    filled: usize,
    first: bool,
    win: Vec<f32>,
    advance: usize,
    head_trim: usize,
    overlap: [f32; FFT],
    envelope: [f32; FFT],
    gain_out: f32,
    record_times: bool,
    preview_window_tail: bool,
    pub batch_ahead: bool,
    pending_window: Option<[f32; FFT]>,
    pub paired_calls: usize,
    watch_gpu: bool,
    hop_budget: crate::timing::GpuHopBudget,
    pub monitor_inference: bool,
    pub peak_inference_us: u64,
    pub inference: Vec<f64>,
    stage_timing: bool,
    pub model_times: Vec<(usize, f64, f64, f64)>,
}
impl Processor {
    pub fn new(c: &Config) -> Result<Self> {
        ensure!(
            matches!(c.fir.len(), 63 | 161) && c.win.len() == 512,
            "Invalid DSP coefficients"
        );
        let sep = if c.native48 {
            None
        } else {
            Some(Separator::new(c).context("VoxLock initialization")?)
        };
        let mut proc = Self {
            startup: Startup::default(),
            sep,
            native: if c.native48 {
                Some(Box::new(crate::native48::Native::new(c)?))
            } else {
                None
            },
            down: Fir::new(c.fir.clone(), c.fir.len()),
            up: Fir::new(c.fir.clone(), c.fir.len().div_ceil(3)),
            phase: 0,
            skip: if c.denoise {
                c.df_delay - c.df_advance
            } else {
                0
            },
            window: [0.; 512],
            filled: 0,
            first: true,
            win: c.win.clone(),
            advance: c.advance,
            head_trim: FFT / 2 + if c.prewarm { 18000 } else { 0 },
            overlap: [0.; FFT],
            envelope: [0.; FFT],
            gain_out: c.output_gain,
            stage_timing: c.live.as_ref().is_some_and(|s| s.stage_timing),
            model_times: Vec::with_capacity(
                c.live
                    .as_ref()
                    .filter(|s| s.stage_timing)
                    .map_or(0, |s| s.samples / 384 + 2),
            ),
            batch_ahead: false,
            pending_window: None,
            paired_calls: 0,
            preview_window_tail: matches!(
                (
                    c.gpu,
                    c.threads,
                    c.chunk.file_name().and_then(|n| n.to_str())
                ),
                (true, 1, Some("chunk_fp16.onnx")) | (false, 2 | 3, Some("chunk_int8.onnx"))
            ) && c.denoise
                && !c.prewarm
                && c.advance == 312
                && c.df_advance == 264
                && c.fir.len() == 63
                && c.live.as_ref().is_some_and(|s| {
                    s.chunk_ms == 8 && s.period == 240 && s.buffer_ms == 0 && !s.fixed_buffer
                }),
            watch_gpu: c.gpu && c.live.as_ref().is_some_and(|s| s.managed),
            hop_budget: Default::default(),
            record_times: c.live.as_ref().is_some_and(|s| s.trace),
            monitor_inference: false,
            peak_inference_us: 0,
            inference: Vec::with_capacity(
                c.live
                    .as_ref()
                    .filter(|s| s.trace)
                    .map_or(0, |s| s.samples / 384 + 2),
            ),
        };
        if c.prewarm && c.live.is_some() && c.native48 {
            proc.prime_native(c)?;
        } else if c.prewarm && c.live.is_some() {
            let lead = Self::lead(c)?;
            let mut padded: Vec<_> = lead[1..=FFT / 2].iter().rev().copied().collect();
            padded.extend(lead);
            let mut used = 0;
            for frame in padded.windows(FFT).step_by(HOP) {
                let mut fr = [0.; FFT];
                proc.sep
                    .as_mut()
                    .context("Missing 16 kHz model")?
                    .run(frame.try_into()?, &mut fr)?;
                proc.synthesize(&fr, &mut |_| anyhow::bail!("Unexpected enrollment output"))?;
                proc.first = false;
                used += HOP;
            }
            proc.filled = padded.len() - used;
            proc.window[..proc.filled].copy_from_slice(&padded[used..]);
        }
        Ok(proc)
    }
    pub fn prime_native(&mut self, c: &Config) -> Result<()> {
        self.native
            .as_mut()
            .context("Missing 48 kHz model")?
            .prime(c)
    }
    pub fn restart_after_gap(&mut self, c: &Config, filtered_since_reset: usize) -> Result<()> {
        if let Some(n) = &mut self.native {
            n.reset();
            self.skip = if c.denoise {
                (c.df_delay - c.df_advance).saturating_sub(filtered_since_reset)
            } else {
                0
            };
            return Ok(());
        }
        self.sep.as_mut().context("Missing 16 kHz model")?.reset();
        self.startup = Startup::default();
        self.pending_window = None;
        self.down.data.fill(0.);
        self.up.data.fill(0.);
        self.phase = 0;
        self.first = true;
        self.filled = 0;
        self.window.fill(0.);
        self.head_trim = FFT / 2;
        self.overlap.fill(0.);
        self.envelope.fill(0.);
        self.skip = if c.denoise {
            (c.df_delay - c.df_advance).saturating_sub(filtered_since_reset)
        } else {
            0
        };
        Ok(())
    }
    fn lead(c: &Config) -> Result<Vec<f32>> {
        let reference = floats(&c.reference)?;
        let mut lead = reference[reference.len() - 16000..].to_vec();
        lead.resize(18000, 0.);
        Ok(lead)
    }
    fn synthesize(
        &mut self,
        fr: &[f32; FFT],
        emit: &mut impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let mut out = [0.; MAX_OUTPUT];
        let begin = if self.first { 0 } else { self.advance };
        let end = self.advance + HOP;
        for (t, value) in fr.iter().enumerate().skip(begin) {
            self.overlap[t] += value;
            self.envelope[t] += self.win[t];
        }
        let trim = self.head_trim.min(end - begin);
        self.head_trim -= trim;
        let count = end - begin - trim;
        for (i, t) in (begin + trim..end).enumerate() {
            let w = self.envelope[t];
            let value = if w > 1e-11 {
                self.overlap[t] / w
            } else {
                self.overlap[t]
            };
            {
                self.up.put(value * -1.5);
                for p in 0..3 {
                    out[3 * i + p] = (self.up.value(p, 3) * self.gain_out).clamp(-0.98, 0.98);
                }
            }
        }
        let chunk = &mut out[..3 * count];
        ensure!(
            chunk.iter().all(|v| v.is_finite()),
            "Nonfinite separator output"
        );
        if !chunk.is_empty() {
            self.startup.apply(chunk, self.gain_out);
            emit(chunk)?;
        }
        self.overlap.copy_within(HOP.., 0);
        self.envelope.copy_within(HOP.., 0);
        self.overlap[FFT - HOP..].fill(0.);
        self.envelope[FFT - HOP..].fill(0.);
        Ok(())
    }

    pub fn file(
        &mut self,
        c: &Config,
        audio: &[f32],
        mut emit: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        ensure!(audio.iter().all(|v| v.is_finite()), "Nonfinite file input");
        if let Some(n) = &mut self.native {
            return n.file(c, audio, emit);
        }
        if audio.is_empty() {
            return Ok(());
        }
        let mut df = Denoiser::optional(c)?;
        let mut model_input = Vec::with_capacity((audio.len() + c.fir.len()).div_ceil(3));
        if c.prewarm {
            model_input.extend(Self::lead(c)?);
        }
        let mut down = |x| {
            self.down.put(x);
            if self.phase == 0 {
                model_input.push(self.down.value(0, 1));
            }
            self.phase = (self.phase + 1) % 3;
        };
        // Flush exactly the denoiser delay, then the combined group delay of the two FIRs.
        let delay = self.skip;
        for start in (0..audio.len() + delay).step_by(480) {
            let mut block = [0.; 480];
            let n = audio.len().saturating_sub(start).min(480);
            if n != 0 {
                block[..n].copy_from_slice(&audio[start..start + n]);
            }
            let out = filter(&mut df, &block, c.input_gain)?;
            let begin = delay.saturating_sub(start).min(480);
            let end = (delay + audio.len() - start).min(480);
            for &v in &out[begin..end] {
                down(v);
            }
        }
        for _ in 0..c.fir.len() - 1 {
            down(0.);
        }
        // Center padding reflects the true end, including files shorter than a model window.
        let len = model_input.len();
        let reflected = |i: isize| {
            let cycle = (2 * len - 2) as isize;
            let pos = i.rem_euclid(cycle) as usize;
            model_input[if pos < len { pos } else { 2 * len - 2 - pos }]
        };
        for start in (0..=len).step_by(HOP) {
            let window: [f32; FFT] = std::array::from_fn(|i| reflected((start + i) as isize - 256));
            let mut fr = [0.; FFT];
            self.sep
                .as_mut()
                .context("Missing 16 kHz model")?
                .run(&window, &mut fr)
                .context("VoxLock inference")?;
            self.synthesize(&fr, &mut emit)?;
            self.first = false;
        }
        let mut tail = Vec::with_capacity((FFT - self.advance) * 3);
        // The accumulated final window starts at the synthesis advance.
        if !c.prewarm {
            self.head_trim = 0;
        }
        for t in self.advance..FFT {
            if self.head_trim != 0 {
                self.head_trim -= 1;
                continue;
            }
            let w = self.envelope[t];
            let y = self.overlap[t] / if w > 1e-11 { w } else { 1. };
            {
                self.up.put(-1.5 * y);
                for phase in 0..3 {
                    tail.push((self.up.value(phase, 3) * self.gain_out).clamp(-0.98, 0.98));
                }
            }
        }
        self.startup.apply(&mut tail, self.gain_out);
        emit(&tail)
    }

    pub fn can_batch(&self) -> bool {
        self.sep.as_ref().is_some_and(|s| s.pair.is_some())
    }

    fn process_hop(
        &mut self,
        input_end: usize,
        next_window_ready: bool,
        emit: &mut impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        // The next window must fit in this block or a continuous block already owned by the worker.
        // A preview may end a pair, but its estimated tail cannot start one.
        let pending = self.pending_window.take();
        if pending.is_none()
            && (self.batch_ahead || next_window_ready)
            && !self.first
            && self.filled == FFT
        {
            self.pending_window = Some(self.window);
            self.window.copy_within(HOP..self.filled, 0);
            self.filled -= HOP;
            return Ok(());
        }
        let entered = if self.stage_timing {
            crate::live::clock()
        } else {
            0.
        };
        let mut result = [0.; FFT * 2];
        let start = Instant::now();
        let count = if let Some(previous) = pending {
            let mut input = [0.; FFT + HOP];
            input[..FFT].copy_from_slice(&previous);
            input[FFT..].copy_from_slice(&self.window[FFT - HOP..]);
            self.sep
                .as_mut()
                .context("Missing 16 kHz model")?
                .run(&input, &mut result)
                .context("Paired VoxLock inference")?;
            self.paired_calls += 1;
            2
        } else {
            self.sep
                .as_mut()
                .context("Missing 16 kHz model")?
                .run(&self.window, &mut result[..FFT])
                .context("VoxLock inference")?;
            1
        };
        if self.record_times || self.watch_gpu || self.monitor_inference {
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            if self.monitor_inference {
                self.peak_inference_us = self.peak_inference_us.max((elapsed * 1000.) as u64);
            }
            if self.record_times {
                self.inference.push(elapsed);
            }
            for _ in 0..if self.watch_gpu { count } else { 0 } {
                ensure!(
                    !self.hop_budget.exceeded(elapsed / count as f64),
                    "VoxLock inference repeatedly exceeded the 8 ms hop budget"
                );
            }
        }
        let inferred = if self.stage_timing {
            crate::live::clock()
        } else {
            0.
        };
        for frame in result[..count * FFT].chunks_exact(FFT) {
            let fr = frame.try_into().unwrap();
            if self.stage_timing {
                let mut finished = None;
                self.synthesize(fr, &mut |pcm| {
                    finished = Some(crate::live::clock());
                    emit(pcm)
                })?;
                if let Some(ready) = finished {
                    self.model_times.push((input_end, entered, inferred, ready));
                }
            } else {
                self.synthesize(fr, emit)?;
            }
        }
        // Carry only observed samples. The next block supplies the true tail.
        self.window.copy_within(HOP..self.filled, 0);
        self.filled -= HOP;
        Ok(())
    }

    pub fn enable_trace(&mut self) {
        self.record_times = true;
    }
    pub fn process(
        &mut self,
        denoised: &[f32; 480],
        final_block: bool,
        mut emit: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        if let Some(n) = &mut self.native {
            let skip = self.skip.min(denoised.len());
            self.skip -= skip;
            return n.push(&denoised[skip..], emit, |ms| {
                if self.record_times {
                    self.inference.push(ms);
                }
                if self.monitor_inference {
                    self.peak_inference_us = self.peak_inference_us.max((ms * 1000.) as u64);
                }
            });
        }
        let skip = self.skip.min(denoised.len());
        self.skip -= skip;
        for (offset, &x) in denoised[skip..].iter().enumerate() {
            self.down.put(x);
            if self.phase == 0 {
                let y = self.down.value(0, 1);
                if self.first && self.filled == 256 {
                    // The 257th real sample completes the reflected start padding.
                    self.window.copy_within(0..256, 256);
                    self.window[0] = y;
                    for i in 1..256 {
                        self.window[i] = self.window[512 - i];
                    }
                    self.filled = 512;
                } else {
                    self.window[self.filled] = y;
                    self.filled += 1;
                }
                if self.filled == 512 {
                    let remaining = (denoised.len() - skip - offset - 1) / 3;
                    let local_pair = self.can_batch()
                        && (remaining >= HOP
                            || (self.preview_window_tail
                                && !final_block
                                && remaining == HOP - PREVIEW_SAMPLES));
                    self.process_hop(skip + offset + 1, local_pair, &mut emit)?;
                    // Sample 256 was part of the reflection AND is next in the real input.
                    if self.first {
                        self.first = false;
                        self.window[384] = y;
                        self.filled = 385;
                    }
                }
            }
            self.phase = (self.phase + 1) % 3;
        }
        if self.preview_window_tail
            && !final_block
            && !self.first
            && self.filled == FFT - PREVIEW_SAMPLES
        {
            // On this phase only 22 more 48 kHz samples would require waiting for
            // the next 480-sample DF3 block. Extend the FIR with its last input
            // for this analysis only. The decimator and real overlap stay intact.
            let first = 1 + (3 - self.phase) % 3;
            for (i, value) in self.window[self.filled..].iter_mut().enumerate() {
                *value = self.down.value_after_hold(first + 3 * i);
            }
            self.process_hop(denoised.len(), false, &mut emit)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn startup_ticks_before_a_quiet_gap_are_reduced_at_any_output_gain() {
        // 48 kHz, 8 ms hops, sparse peaks at 6.85 and 10.75 ms before speech.
        for gain in [1., 7.943282] {
            let mut guard = Startup::default();
            let mut audio = [0.0f32; 12_288];
            audio[329] = 0.00049 * gain;
            audio[516] = -0.00107 * gain;
            audio[10810..].fill(0.04 * gain);
            let original = audio;
            for block in audio.chunks_mut(384) {
                guard.apply(block, gain);
            }
            assert!(audio[516].abs() < 0.00004 * gain);
            assert_eq!(audio[329], original[329] / 32.);
            assert_eq!(audio[10810..], original[10810..]);
        }
    }

    #[test]
    fn startup_release_uses_only_the_leading_quiet_samples() {
        let mut guard = Startup::default();
        guard.apply(&mut [0.0001; 384], 1.);
        let mut block = [0.0001; 384];
        block[30] = 0.04;
        guard.apply(&mut block, 1.);
        assert!(block[0] < 0.000004);
        assert!(block[..30].windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!(block[30], 0.04);
        assert!(block[31..].iter().all(|&x| x == 0.0001));
    }

    #[test]
    fn startup_leaves_speech_and_later_pauses_untouched() {
        for start in [0, 96, 380, 384, 880, 5600, 5760] {
            let mut guard = Startup::default();
            let mut audio = [0.0f32; 8192];
            for (i, x) in audio[start..start + 768].iter_mut().enumerate() {
                *x = 0.008 * (i as f32 * 0.1).cos();
            }
            audio[start + 900] = 0.0003;
            let original = audio;
            for block in audio.chunks_mut(384) {
                guard.apply(block, 1.);
            }
            assert_eq!(audio, original);
        }
        let mut quiet = [0.0006; 384];
        Startup::default().apply(&mut quiet, 1.);
        assert_eq!(quiet, [0.0006; 384]);
    }

    #[test]
    fn fir_preview_matches_a_held_input_without_consuming_history() {
        let taps: Vec<_> = (0..63).map(|i| (i as f32 - 31.) / 63.).collect();
        let mut fir = Fir::new(taps.clone(), 63);
        let mut held = Fir::new(taps, 63);
        for i in 0..81 {
            let x = (i as f32 * 0.43).sin();
            fir.put(x);
            held.put(x);
        }
        let before = fir.value(0, 1);
        for ahead in 1..=24 {
            held.put((80_f32 * 0.43).sin());
            assert_eq!(fir.value_after_hold(ahead), held.value(0, 1));
        }
        assert_eq!(fir.value(0, 1), before);
    }

    #[test]
    #[ignore = "requires Windows DirectML FP16; run in a separate process"]
    fn release_recurrent_state_shared_between_directml_sessions() -> Result<()> {
        let cfg: Config = serde_json::from_reader(std::fs::File::open(std::env::var(
            "VOXDESK_DIRECTML_TEST_CONFIG",
        )?)?)?;
        let mut separator = Separator::new(&cfg)?;
        assert!(separator.pair.is_some());
        // Leave both graphs holding recurrent tensors allocated by the other.
        separator.run(&[0.; FFT + HOP], &mut [0.; 2 * FFT])?;
        separator.run(&[0.; FFT], &mut [0.; FFT])?;
        separator.run(&[0.; FFT + HOP], &mut [0.; 2 * FFT])?;
        drop(separator);
        Ok(())
    }

    #[test]
    #[ignore = "requires the Windows DirectML FP16 and low-latency DF3 models"]
    fn paired_hops_preserve_scalar_audio_across_queue_transitions() -> Result<()> {
        let cfg: Config = serde_json::from_reader(std::fs::File::open(std::env::var(
            "VOXDESK_DIRECTML_TEST_CONFIG",
        )?)?)?;
        let mut processor = Processor::new(&cfg)?;
        let pair = processor
            .sep
            .as_mut()
            .unwrap()
            .pair
            .take()
            .context("Expected a paired DirectML session")?;
        let mut filter = Denoiser::new(&cfg)?;
        let run = |p: &mut Processor, f: &mut Denoiser, backlog: bool| -> Result<Vec<f32>> {
            let mut out = Vec::new();
            for block in 0..161 {
                let input = std::array::from_fn(|i| {
                    let n = (480 * block + i) as f32;
                    0.1 * (n * 0.025).sin() + 0.04 * (n * 0.073).sin()
                });
                p.batch_ahead = backlog && block < 160 && block % 9 < 4;
                p.process(&f.process(&input, 1.)?, block == 160, |pcm| {
                    out.extend_from_slice(pcm);
                    Ok(())
                })?;
            }
            assert!(p.pending_window.is_none());
            Ok(out)
        };
        let reference = run(&mut processor, &mut filter, false)?;
        processor.sep.as_mut().unwrap().pair = Some(pair);
        filter.reset()?;
        processor.restart_after_gap(&cfg, 0)?;
        let paired = run(&mut processor, &mut filter, true)?;
        assert!(processor.paired_calls > 0);
        assert_eq!(paired.len(), reference.len());
        let signal: f64 = reference.iter().map(|x| f64::from(*x).powi(2)).sum();
        let error: f64 = reference
            .iter()
            .zip(paired)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum();
        let relative_db = 10. * (error / signal).log10();
        assert!(
            signal > 0. && relative_db < -40.,
            "Paired waveform error {relative_db} dB"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires the Windows DirectML FP16 and low-latency DF3 models"]
    fn directml_short_window_publishes_before_the_capture_boundary() -> Result<()> {
        let cfg: Config = serde_json::from_reader(std::fs::File::open(std::env::var(
            "VOXDESK_DIRECTML_TEST_CONFIG",
        )?)?)?;
        check_short_window(cfg)
    }

    #[test]
    #[ignore = "requires Windows VoxLock INT8 and low-latency DF3 models"]
    fn cpu_short_window_publishes_before_the_capture_boundary() -> Result<()> {
        let cfg: Config = serde_json::from_reader(std::fs::File::open(std::env::var(
            "VOXDESK_CPU_TEST_CONFIG",
        )?)?)?;
        assert!(!cfg.gpu && matches!(cfg.threads, 2 | 3));
        check_short_window(cfg)
    }

    fn check_short_window(cfg: Config) -> Result<()> {
        let mut processor = Processor::new(&cfg)?;
        let mut filter = Denoiser::new(&cfg)?;
        assert!(processor.preview_window_tail);
        let run = |processor: &mut Processor, filter: &mut Denoiser| -> Result<_> {
            let mut blocks = Vec::new();
            let mut output = Vec::new();
            // Finish on a preview-eligible block. A finite stream must not add a hop.
            for block in 0..81 {
                let input = std::array::from_fn(|i| {
                    let n = (block * 480 + i) as f32;
                    (0.11 * (n * 0.031).sin() + 0.04 * (n * 0.079).sin())
                        * (0.5 + 0.5 * (n * 0.0007).sin())
                });
                processor.process(&filter.process(&input, 1.)?, block == 80, |pcm| {
                    blocks.push(block);
                    output.extend_from_slice(pcm);
                    Ok(())
                })?;
            }
            Ok((blocks, output))
        };
        let (early, actual) = run(&mut processor, &mut filter)?;
        filter.reset()?;
        processor.restart_after_gap(&cfg, 0)?;
        let (after_reset, repeated) = run(&mut processor, &mut filter)?;
        assert_eq!(early, after_reset);
        assert_eq!(actual.len(), repeated.len());
        assert!(
            actual
                .iter()
                .zip(repeated)
                .all(|(a, b)| (a - b).abs() < 1e-4)
        );
        filter.reset()?;
        processor.restart_after_gap(&cfg, 0)?;
        processor.preview_window_tail = false;
        let (usual, reference) = run(&mut processor, &mut filter)?;
        assert_eq!(actual.len(), reference.len());
        assert_eq!(early.len(), usual.len());
        assert_eq!((usual[5], early[5]), (6, 5));
        for (i, (&before, &after)) in usual.iter().zip(&early).enumerate() {
            assert_eq!(before - after, usize::from(i > 0 && i % 5 == 0));
        }
        let power: f64 = reference.iter().map(|x| f64::from(*x).powi(2)).sum();
        let error: f64 = actual
            .iter()
            .zip(&reference)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum();
        assert!(
            power > 1e-5 && error < power * 1e-4,
            "wave error {error} / {power}"
        );
        Ok(())
    }
    #[test]
    #[ignore = "run by the Windows release model regression with installed INT8 and DF3 weights"]
    fn reset_matches_a_fresh_model() -> Result<()> {
        let cfg: Config =
            serde_json::from_reader(std::fs::File::open(std::env::var("VOXDESK_RESET_CONFIG")?)?)?;
        let mut processor = Processor::new(&cfg)?;
        let mut denoiser = Denoiser::new(&cfg)?;
        let run = |processor: &mut Processor, denoiser: &mut Denoiser| -> Result<Vec<f32>> {
            let mut out = Vec::new();
            for frame in 0..64 {
                let input =
                    std::array::from_fn(|i| ((frame * 480 + i) as f32 * 0.037).sin() * 0.18);
                let block = denoiser.process(&input, 1.)?;
                processor.process(&block, frame == 63, |pcm| {
                    out.extend_from_slice(pcm);
                    Ok(())
                })?;
            }
            Ok(out)
        };
        let expected = run(&mut processor, &mut denoiser)?;
        denoiser.reset()?;
        processor.restart_after_gap(&cfg, 0)?;
        let actual = run(&mut processor, &mut denoiser)?;
        ensure!(
            expected.iter().any(|x| x.abs() > 1e-6) && actual.len() == expected.len(),
            "invalid reset output length or silence"
        );
        ensure!(
            actual
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-4),
            "post-gap model waveform changed"
        );
        Ok(())
    }

    #[test]
    fn wrapped_history_matches_scalar_fir_for_all_phases() {
        let taps: Vec<_> = (0..63).map(|i| (i as f32 - 16.) / 71.).collect();
        for step in [1, 3] {
            let mut fir = Fir::new(taps.clone(), taps.len().div_ceil(step));
            let mut history = vec![0.; 63];
            for i in 0..244 {
                history.rotate_right(1);
                history[0] = ((i * 31) % 109) as f32 / 109.;
                fir.put(history[0]);
                for phase in 0..step {
                    let expected: f32 = taps[phase..]
                        .iter()
                        .step_by(step)
                        .zip(&history)
                        .map(|(a, b)| a * b)
                        .sum();
                    assert_eq!(fir.value(phase, step), expected);
                }
            }
        }
    }
}
