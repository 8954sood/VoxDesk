use crate::{Config, floats};
use anyhow::{Result, ensure};
use libloading::Library;
use ort::{
    ep,
    memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType},
    session::{IoBinding, Session},
    value::Tensor,
};
use std::{ffi::c_void, time::Instant};

// Same trained framing and low-latency overlap as voxlock_core.py and deepfilter.py.
const FFT: usize = 512;
const HOP: usize = 128;
const ADVANCE: usize = 312;
const END: usize = ADVANCE + HOP;
const CARRY: usize = FFT - END;
const DF_ADVANCE: usize = 264;
pub const MAX_OUTPUT: usize = 3 * (END - FFT / 2);

type Frame = unsafe extern "C" fn(*mut c_void, *const f32, *mut f32) -> bool;
type Free = unsafe extern "C" fn(*mut c_void);

pub struct Denoiser {
    handle: *mut c_void,
    frame: Frame,
    free: Free,
    _library: Library,
}
impl Denoiser {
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
            let handle = create(weights.as_ptr(), weights.len(), 480, DF_ADVANCE);
            ensure!(!handle.is_null(), "DeepFilterNet3 initialization failed");
            Ok(Self {
                handle,
                frame,
                free,
                _library: library,
            })
        }
    }
}
impl Denoiser {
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
impl Drop for Denoiser {
    fn drop(&mut self) {
        unsafe { (self.free)(self.handle) }
    }
}

struct Separator {
    session: Session,
    bindings: [IoBinding; 2],
    current: usize,
    waveform: Tensor<f32>,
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
        let mut options = builder()?.with_dimension_override("S", 512).map_err(err)?;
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
        let session = options.commit_from_file(&c.chunk)?;
        let device = if c.gpu {
            AllocationDevice::DIRECTML
        } else {
            AllocationDevice::CPU
        };
        let memory = MemoryInfo::new(device, 0, AllocatorType::Device, MemoryType::Default)?;
        let state_allocator = ort::memory::Allocator::new(&session, memory)?;
        let zeros = Tensor::from_array(([6, 32, 256], vec![0f32; 6 * 32 * 256]))?;
        let waveform = Tensor::from_array(([1, 512], vec![0f32; 512]))?;
        let mut bindings = [session.create_binding()?, session.create_binding()?];
        for b in &mut bindings {
            for (i, key) in ["enroll_n", "k", "v"].iter().enumerate() {
                b.bind_input(*key, &features[i])?;
            }
            for key in ["h", "c"] {
                b.bind_input(key, &zeros)?;
            }
            b.bind_output(
                "frames",
                Tensor::<f32>::new(&ort::memory::Allocator::default(), [1_i64, 1, 512])?,
            )?;
            for key in ["h_out", "c_out"] {
                b.bind_output(key, Tensor::<f32>::new(&state_allocator, [6_i64, 32, 256])?)?;
            }
        }
        let mut separator = Self {
            session,
            bindings,
            current: 0,
            waveform,
        };
        // First-run kernel setup must finish before either endpoint starts.
        for _ in 0..12 {
            separator.run(&[0.; 512], &mut [0.; 512])?;
        }
        for key in ["h", "c"] {
            separator.bindings[separator.current].bind_input(key, &zeros)?;
        }
        Ok(separator)
    }
    fn run(&mut self, input: &[f32; 512], out: &mut [f32; 512]) -> Result<()> {
        self.waveform
            .try_extract_tensor_mut::<f32>()?
            .1
            .copy_from_slice(input);
        let [a, b] = &mut self.bindings;
        let (read, write) = if self.current == 0 { (a, b) } else { (b, a) };
        read.bind_input("wav", &self.waveform)?;
        let outputs = self.session.run_binding(read)?;
        out.copy_from_slice(outputs["frames"].try_extract_tensor::<f32>()?.1);
        write.bind_input("h", &outputs["h_out"])?;
        write.bind_input("c", &outputs["c_out"])?;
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
    fn value(&self, phase: usize, step: usize) -> f32 {
        self.taps[phase..]
            .iter()
            .step_by(step)
            .zip(&self.data[self.index..])
            .map(|(a, b)| a * b)
            .sum()
    }
}
pub struct Processor {
    sep: Separator,
    down: Fir,
    up: Fir,
    phase: usize,
    skip: usize,
    window: [f32; 512],
    filled: usize,
    first: bool,
    win: Vec<f32>,
    tail: [f32; CARRY],
    gain_out: f32,
    record_times: bool,
    pub inference: Vec<f64>,
}
impl Processor {
    pub fn new(c: &Config) -> Result<Self> {
        ensure!(
            matches!(c.fir.len(), 63 | 161) && c.win.len() == 512,
            "Invalid DSP coefficients"
        );
        Ok(Self {
            sep: Separator::new(c)?,
            down: Fir::new(c.fir.clone(), c.fir.len()),
            up: Fir::new(c.fir.clone(), c.fir.len().div_ceil(3)),
            phase: 0,
            skip: 480 - DF_ADVANCE,
            window: [0.; 512],
            filled: 0,
            first: true,
            win: c.win.clone(),
            tail: [0.; CARRY],
            gain_out: c.output_gain,
            record_times: c.live.as_ref().is_some_and(|s| s.trace),
            inference: Vec::with_capacity(
                c.live
                    .as_ref()
                    .filter(|s| s.trace)
                    .map_or(0, |s| s.samples / 384 + 2),
            ),
        })
    }
    pub fn process(
        &mut self,
        denoised: &[f32; 480],
        mut emit: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        for &x in &denoised[self.skip..] {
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
                    let mut fr = [0.; 512];
                    let start = Instant::now();
                    self.sep.run(&self.window, &mut fr)?;
                    if self.record_times {
                        self.inference.push(start.elapsed().as_secs_f64() * 1000.);
                    }
                    let mut out = [0.; MAX_OUTPUT];
                    let begin = if self.first { 256 } else { ADVANCE };
                    for (i, t) in (begin..END).enumerate() {
                        let mut v = fr[t];
                        let mut w = self.win[t];
                        if !self.first && i < CARRY {
                            v += self.tail[i];
                            w += self.win[END + i];
                        }
                        self.up.put((v / w) * (-0.5) * 3.);
                        for p in 0..3 {
                            out[3 * i + p] =
                                (self.up.value(p, 3) * self.gain_out).clamp(-0.98, 0.98);
                        }
                    }
                    let chunk = &out[..3 * (END - begin)];
                    ensure!(
                        chunk.iter().all(|v| v.is_finite()),
                        "Nonfinite separator output"
                    );
                    emit(chunk)?;
                    self.tail.copy_from_slice(&fr[END..]);
                    self.window.copy_within(128..512, 0);
                    self.filled = 384;
                    self.first = false;
                    // Sample 256 was part of the reflection AND is next in the real input.
                    if begin == 256 {
                        self.window[384] = y;
                        self.filled = 385;
                    }
                }
            }
            self.phase = (self.phase + 1) % 3;
        }
        self.skip = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
