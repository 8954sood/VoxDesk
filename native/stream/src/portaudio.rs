use anyhow::{Context, Result, ensure};
use libloading::Library;
use std::ffi::{CStr, c_char, c_int, c_ulong, c_void};
use voxdesk_stream::audio::Render;

#[repr(C)]
struct Params {
    device: c_int,
    channels: c_int,
    format: c_ulong,
    latency: f64,
    host: *mut c_void,
}
#[repr(C)]
struct DeviceInfo {
    version: c_int,
    name: *const c_char,
    host: c_int,
    inputs: c_int,
    outputs: c_int,
    low_in: f64,
    low_out: f64,
    high_in: f64,
    high_out: f64,
    rate: f64,
}
#[repr(C)]
struct HostInfo {
    version: c_int,
    kind: c_int,
    name: *const c_char,
    devices: c_int,
    input: c_int,
    output: c_int,
}
type Callback = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    c_ulong,
    *const c_void,
    c_ulong,
    *mut c_void,
) -> c_int;
type StreamOp = unsafe extern "C" fn(*mut c_void) -> c_int;
unsafe extern "C" fn callback(
    _: *const c_void,
    out: *mut c_void,
    n: c_ulong,
    _: *const c_void,
    flags: c_ulong,
    ctx: *mut c_void,
) -> c_int {
    // PortAudio owns the callback until Pa_AbortStream/Pa_CloseStream return.
    let state = unsafe { &mut *(ctx as *mut Render) };
    let output = unsafe { std::slice::from_raw_parts_mut(out as *mut f32, n as usize * 2) };
    state.fill_at(output, 2, flags & 4 != 0, crate::live::clock());
    0
}
pub struct Stream {
    _lib: Library,
    terminate: unsafe extern "C" fn() -> c_int,
    start: StreamOp,
    abort: StreamOp,
    close: StreamOp,
    stream: *mut c_void,
    state: Option<Box<Render>>,
}
impl Stream {
    pub fn open(path: &std::path::Path, name: &str, period: u32, state: Render) -> Result<Self> {
        unsafe {
            let lib = Library::new(path)?;
            let init = *lib.get::<unsafe extern "C" fn() -> c_int>(b"Pa_Initialize")?;
            let terminate = *lib.get(b"Pa_Terminate")?;
            let abort = *lib.get(b"Pa_AbortStream")?;
            let close = *lib.get(b"Pa_CloseStream")?;
            let start = *lib.get::<StreamOp>(b"Pa_StartStream")?;
            let count = *lib.get::<unsafe extern "C" fn() -> c_int>(b"Pa_GetDeviceCount")?;
            let info =
                *lib.get::<unsafe extern "C" fn(c_int) -> *const DeviceInfo>(b"Pa_GetDeviceInfo")?;
            let host =
                *lib.get::<unsafe extern "C" fn(c_int) -> *const HostInfo>(b"Pa_GetHostApiInfo")?;
            let open = *lib.get::<unsafe extern "C" fn(
                *mut *mut c_void,
                *const Params,
                *const Params,
                f64,
                c_ulong,
                c_ulong,
                Callback,
                *mut c_void,
            ) -> c_int>(b"Pa_OpenStream")?;
            ensure!(init() == 0, "PortAudio initialization failed");
            let mut this = Self {
                _lib: lib,
                terminate,
                start,
                abort,
                close,
                stream: std::ptr::null_mut(),
                state: Some(Box::new(state)),
            };
            let mut matches = (0..count()).filter(|&i| {
                let Some(d) = info(i).as_ref() else {
                    return false;
                };
                let Some(h) = host(d.host).as_ref() else {
                    return false;
                };
                d.outputs >= 2 && h.kind == 11 && CStr::from_ptr(d.name).to_string_lossy() == name
            });
            let device = matches
                .next()
                .context("Selected VAC WDM-KS render endpoint is unavailable")?;
            ensure!(matches.next().is_none(), "Ambiguous VAC WDM-KS endpoint");
            let params = Params {
                device,
                channels: 2,
                format: 1,
                latency: period as f64 / 48000.,
                host: std::ptr::null_mut(),
            };
            let ctx = this.state.as_deref_mut().unwrap() as *mut Render;
            let rc = open(
                &mut this.stream,
                std::ptr::null(),
                &params,
                48000.,
                0,
                0,
                callback,
                ctx.cast(),
            );
            ensure!(rc == 0, "PortAudio VAC open failed ({rc})");
            Ok(this)
        }
    }
    pub fn start(&self) -> Result<()> {
        let rc = unsafe { (self.start)(self.stream) };
        ensure!(rc == 0, "PortAudio VAC start failed ({rc})");
        Ok(())
    }
    pub fn finish(mut self) -> Box<Render> {
        self.stop();
        self.state.take().unwrap()
    }
    fn stop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                (self.abort)(self.stream);
                (self.close)(self.stream);
            }
            self.stream = std::ptr::null_mut();
        }
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        self.stop();
        unsafe {
            (self.terminate)();
        }
    }
}
