use ort::environment::ThreadManager;
use std::{ffi::c_void, sync::Mutex, thread};

#[link(name = "avrt")]
unsafe extern "system" {
    fn AvSetMmThreadCharacteristicsW(name: *const u16, index: *mut u32) -> *mut c_void;
    fn AvRevertMmThreadCharacteristics(handle: *mut c_void) -> i32;
}
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThreadId() -> u32;
}

#[derive(Clone, serde::Serialize)]
struct Member {
    role: &'static str,
    tid: u32,
    win32_error: i32,
}
// One live session per engine process. Membership changes only at thread start/exit.
static MEMBERS: Mutex<Vec<Member>> = Mutex::new(Vec::new());
pub struct AudioTask {
    handle: *mut c_void,
    tid: Option<u32>,
}
impl AudioTask {
    pub fn register(role: Option<&'static str>) -> Self {
        let mut index = 0;
        let handle = unsafe {
            AvSetMmThreadCharacteristicsW([65u16, 117, 100, 105, 111, 0].as_ptr(), &mut index)
        };
        let error = if handle.is_null() {
            std::io::Error::last_os_error().raw_os_error().unwrap_or(-1)
        } else {
            0
        };
        let tid = role.map(|role| {
            let tid = unsafe { GetCurrentThreadId() };
            MEMBERS.lock().unwrap().push(Member {
                role,
                tid,
                win32_error: error,
            });
            tid
        });
        Self { handle, tid }
    }
}
impl Drop for AudioTask {
    fn drop(&mut self) {
        if let Some(tid) = self.tid {
            MEMBERS.lock().unwrap().retain(|m| m.tid != tid);
        }
        if !self.handle.is_null() {
            unsafe { AvRevertMmThreadCharacteristics(self.handle) };
        }
    }
}
pub fn snapshot(threads: usize) -> serde_json::Value {
    let members = MEMBERS.lock().unwrap();
    serde_json::json!({"profile":"Audio","expected_helpers":threads.saturating_sub(1),
        "registered_helpers":members.iter().filter(|m| m.role=="helper" && m.win32_error==0).count(),
        "caller_registered":members.iter().any(|m| m.role=="caller" && m.win32_error==0), "threads":*members})
}

pub struct AudioWorkers;
impl ThreadManager for AudioWorkers {
    type Thread = thread::JoinHandle<()>;
    fn create(&self, work: impl FnOnce() + Send + 'static) -> ort::Result<Self::Thread> {
        thread::Builder::new()
            .name("VoxDesk ONNX".into())
            .spawn(move || {
                let _audio = AudioTask::register(Some("helper"));
                work();
            })
            .map_err(|e| ort::Error::new(e.to_string()))
    }
    fn join(thread: Self::Thread) -> ort::Result<()> {
        thread
            .join()
            .map_err(|_| ort::Error::new("VoxDesk ONNX worker panicked"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a local runtime and VoxLock model configuration"]
    fn live_cpu_session_registers_and_releases_its_actual_helpers() -> anyhow::Result<()> {
        let path = std::env::var("VOXDESK_TEST_LIVE_CONFIG")?;
        let cfg: crate::Config = serde_json::from_reader(std::fs::File::open(path)?)?;
        anyhow::ensure!(!cfg.gpu && cfg.live.is_some() && cfg.threads == 3);
        let mut processor = crate::model::Processor::new(&cfg)?;
        let caller = AudioTask::register(Some("caller"));
        for _ in 0..8 {
            processor.process(&[0.03; 480], false, |_| Ok(()))?;
        }
        let status = snapshot(cfg.threads);
        assert_eq!(status["registered_helpers"], 2);
        assert_eq!(status["caller_registered"], true);
        assert!(
            status["threads"]
                .as_array()
                .unwrap()
                .iter()
                .all(|t| t["win32_error"] == 0)
        );
        drop(caller);
        drop(processor);
        assert!(snapshot(3)["threads"].as_array().unwrap().is_empty());
        Ok(())
    }
}
