//! Bounded taps for user-initiated comparisons on a common 48 kHz timeline.
use crate::meters::Meters;
use crossbeam_queue::ArrayQueue;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    thread,
    time::Duration,
};

#[derive(Clone, Copy)]
pub enum Endpoint {
    Mic,
    Vac,
}

struct Packet {
    id: u64,
    endpoint: Endpoint,
    position: usize,
    first: f64,
    discontinuity: bool,
    frames: usize,
    mono: [f32; 480],
}

pub struct Taps {
    active: AtomicU64,
    overflow: AtomicU64,
    packets: ArrayQueue<Packet>,
}

impl Default for Taps {
    fn default() -> Self {
        Self {
            active: AtomicU64::new(0),
            overflow: AtomicU64::new(0),
            packets: ArrayQueue::new(256),
        }
    }
}

impl Taps {
    pub fn start(&self, id: u64) {
        self.active.store(id, Ordering::Release);
    }
    pub fn stop(&self) {
        self.active.store(0, Ordering::Release);
    }
    pub fn push(
        &self,
        endpoint: Endpoint,
        position: usize,
        first: f64,
        samples: &[f32],
        channels: usize,
        discontinuity: bool,
    ) {
        let id = self.active.load(Ordering::Acquire);
        if id == 0 {
            return;
        }
        for (i, block) in samples.chunks(480 * channels).enumerate() {
            let offset = i * 480;
            let mut packet = Packet {
                id,
                endpoint,
                position: position + offset,
                first: first + offset as f64 / 48000.,
                discontinuity: discontinuity && i == 0,
                frames: block.len() / channels,
                mono: [0.; 480],
            };
            for (dest, frame) in packet.mono.iter_mut().zip(block.chunks_exact(channels)) {
                *dest = frame[0];
            }
            if self.packets.push(packet).is_err() {
                self.overflow.fetch_max(id, Ordering::Relaxed);
            }
        }
    }

    pub fn drain(&self, mut recording: Option<&mut Recording>) {
        while let Some(p) = self.packets.pop() {
            if let Some(r) = recording.as_deref_mut()
                && r.id == p.id
            {
                let track = match p.endpoint {
                    Endpoint::Mic => &mut r.raw,
                    Endpoint::Vac => &mut r.voice,
                };
                track.append(r.start, &p);
            }
        }
    }
    pub fn lost(&self, id: u64) -> bool {
        self.overflow.load(Ordering::Relaxed) == id
    }
}

pub struct Track {
    pub pcm: Vec<f32>,
    anchor: Option<(usize, i64)>,
    end: i64,
}

impl Track {
    fn new(limit: usize) -> Self {
        Self {
            pcm: vec![0.; limit],
            anchor: None,
            end: i64::MIN,
        }
    }
    fn append(&mut self, start: f64, packet: &Packet) {
        let wall = ((packet.first - start) * 48000.).round() as i64;
        let mut at = self.anchor.map_or(wall, |(source, offset)| {
            offset + packet.position as i64 - source as i64
        });
        // Use sample positions across callback jitter. Re-anchor after a
        // stopped clock, preserving the unserved interval as real silence.
        if self.anchor.is_none() || packet.discontinuity || (wall - at).abs() > 1440 {
            let missing = wall - at;
            at = if matches!(packet.endpoint, Endpoint::Vac)
                && !packet.discontinuity
                && missing > 1440
            {
                // WDM-KS requests a fixed period. A run of missing requests adds
                // whole periods; callback wake-up jitter is not part of the audio.
                let period = packet.frames as i64;
                at + ((missing + period / 2) / period) * period
            } else {
                wall
            }
            .max(self.end);
            self.anchor = Some((packet.position, at));
        }
        self.end = at + packet.frames as i64;
        let from = (-at).clamp(0, packet.frames as i64) as usize;
        let dest = at.max(0) as usize;
        let count = (packet.frames - from).min(self.pcm.len().saturating_sub(dest));
        if count > 0 {
            self.pcm[dest..dest + count].copy_from_slice(&packet.mono[from..from + count]);
        }
    }
}

pub struct Recording {
    pub id: u64,
    pub start: f64,
    pub raw: Track,
    pub voice: Track,
}
impl Recording {
    pub fn new(id: u64, start: f64, limit: usize) -> Self {
        Self {
            id,
            start,
            raw: Track::new(limit),
            voice: Track::new(limit),
        }
    }
    fn complete(&self, frames: usize) -> bool {
        self.raw.end >= frames as i64 && self.voice.end >= frames as i64
    }
    pub fn length(&self, finish: f64) -> usize {
        (((finish - self.start) * 48000.).round().max(0.) as usize).min(self.raw.pcm.len())
    }
}

pub fn write_floats(path: &Path, samples: &[f32]) -> std::io::Result<()> {
    use std::io::Write;
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    for x in samples {
        w.write_all(&x.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

pub fn commands(
    m: Arc<Meters>,
    dir: PathBuf,
    clock: impl Fn() -> f64,
    rx: mpsc::Receiver<String>,
    replies: mpsc::SyncSender<(u64, bool)>,
) {
    let mut recording: Option<Recording> = None;
    loop {
        m.taps.drain(recording.as_mut());
        let line = if recording.is_some() {
            match rx.recv_timeout(Duration::from_millis(5)) {
                Ok(line) => line,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => return,
            }
        } else {
            let Ok(line) = rx.recv() else { return };
            line
        };
        if line == "debug on" || line == "debug off" {
            m.debug.store(line == "debug on", Ordering::Relaxed);
            m.debug_epoch.fetch_add(1, Ordering::Release);
            continue;
        }
        let mut fields = line.split_whitespace();
        let command = fields.next();
        let Some(id) = fields
            .next()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|id| *id != 0)
        else {
            continue;
        };
        match command {
            Some("record") => {
                if let Some(seconds) = fields
                    .next()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|v| (1..=20).contains(v))
                {
                    recording = Some(Recording::new(id, clock(), seconds * 48000));
                    m.taps.start(id);
                }
            }
            Some("cancel") if recording.as_ref().is_some_and(|r| r.id == id) => {
                m.taps.stop();
                recording = None;
            }
            Some("finish") if recording.as_ref().is_some_and(|r| r.id == id) => {
                let mut rec = recording.take().unwrap();
                let now = clock();
                let finish = fields
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|t| t.is_finite())
                    .unwrap_or(now)
                    .min(now);
                let length = rec.length(finish);
                // end advances only after the consumer has copied a producer's
                // packet. Both endpoints must cross the same exclusive boundary.
                let timeout = std::time::Instant::now() + Duration::from_secs(1);
                while !rec.complete(length)
                    && !m.taps.lost(id)
                    && std::time::Instant::now() < timeout
                {
                    m.taps.drain(Some(&mut rec));
                    if !rec.complete(length) {
                        thread::sleep(Duration::from_millis(2));
                    }
                }
                m.taps.stop();
                let raw = dir.join(format!("mic-{id}.f32"));
                let voice = dir.join(format!("voice-{id}.f32"));
                let ok = rec.complete(length)
                    && !m.taps.lost(id)
                    && length > 0
                    && write_floats(&raw, &rec.raw.pcm[..length])
                        .and_then(|_| write_floats(&voice, &rec.voice.pcm[..length]))
                        .is_ok();
                if !ok {
                    let _ = std::fs::remove_file(&raw);
                    let _ = std::fs::remove_file(&voice);
                }
                if replies.send((id, ok)).is_err() {
                    return;
                }
            }
            Some("finish") => {
                if replies.send((id, false)).is_err() {
                    return;
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn commands_save_aligned_files_and_preserve_session_after_write_failure() {
        let meters = Arc::<Meters>::default();
        let (replies, ack) = mpsc::sync_channel(8);
        let ticks = AtomicU64::new(0);
        let (tx, rx) = mpsc::sync_channel(8);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("voxdesk-recording-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let wait = |condition: &dyn Fn() -> bool| {
            let start = std::time::Instant::now();
            while !condition() {
                assert!(start.elapsed() < Duration::from_secs(3));
                thread::yield_now();
            }
        };
        thread::scope(|scope| {
            let m = meters.clone();

            let output = dir.clone();
            let clock = || ticks.load(Ordering::Acquire) as f64 / 48000.;
            scope.spawn(move || commands(m, output, clock, rx, replies));
            tx.send("debug on".to_owned()).unwrap();
            wait(&|| meters.debug.load(Ordering::Relaxed));
            assert_eq!(meters.taps.active.load(Ordering::Acquire), 0);
            for id in [1, 2] {
                let start = clock();
                tx.send(format!("record {id} 1")).unwrap();
                wait(&|| meters.taps.active.load(Ordering::Acquire) == id);
                meters
                    .taps
                    .push(Endpoint::Mic, 0, start, &[0.5; 480], 1, false);
                meters
                    .taps
                    .push(Endpoint::Vac, 0, start, &[0.; 120], 1, false);
                ticks.fetch_add(480, Ordering::Release);
                let finish = clock();
                ticks.fetch_add(960, Ordering::Release); // Late command delivery
                tx.send(format!("finish {id} {finish}")).unwrap();
                // Finish is in flight while the final VAC callback is delayed.
                thread::sleep(Duration::from_millis(75));
                meters.taps.push(
                    Endpoint::Vac,
                    120,
                    start + 120. / 48000.,
                    &[0.25; 360],
                    1,
                    false,
                );
                assert_eq!(
                    ack.recv_timeout(Duration::from_secs(3)).unwrap(),
                    (id, id == 1)
                );
                if id == 1 {
                    let raw = std::fs::read(dir.join("mic-1.f32")).unwrap();
                    let voice = std::fs::read(dir.join("voice-1.f32")).unwrap();
                    assert_eq!(raw, 0.5f32.to_le_bytes().repeat(480));
                    assert_eq!(
                        voice,
                        [
                            0f32.to_le_bytes().repeat(120),
                            0.25f32.to_le_bytes().repeat(360)
                        ]
                        .concat()
                    );
                    std::fs::remove_dir_all(&dir).unwrap();
                }
            }
            // A stopped VAC cannot acknowledge the boundary. Report failure
            // and continue accepting control commands after the timeout.
            std::fs::create_dir(&dir).unwrap();
            tx.send("record 3 1".into()).unwrap();
            wait(&|| meters.taps.active.load(Ordering::Acquire) == 3);
            meters
                .taps
                .push(Endpoint::Mic, 0, clock(), &[0.5; 480], 1, false);
            ticks.fetch_add(480, Ordering::Release);
            tx.send("finish 3".into()).unwrap();
            assert_eq!(
                ack.recv_timeout(Duration::from_secs(3)).unwrap(),
                (3, false)
            );
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
            tx.send("debug off".into()).unwrap();
            wait(&|| !meters.debug.load(Ordering::Relaxed));
            std::fs::remove_dir(&dir).unwrap();
            drop(tx);
        });
    }

    #[test]
    fn missing_vac_requests_preserve_sample_phase_after_callback_wake_jitter() {
        for jitter in [-19, 19] {
            let taps = Taps::default();
            taps.start(1);
            let mut rec = Recording::new(1, 0., 12000);
            taps.push(Endpoint::Vac, 0, 0., &[0.25; 240], 1, false);
            // Skip 42 requests of 240 frames. The returning callback wakes
            // slightly early or late relative to its nominal device position.
            let resume = 43 * 240;
            let first = (resume as i64 + jitter) as f64 / 48000.;
            taps.push(Endpoint::Vac, 240, first, &[0.5; 240], 1, false);
            taps.push(Endpoint::Vac, 480, first + 0.005, &[0.75; 240], 1, false);
            taps.drain(Some(&mut rec));
            assert!(rec.voice.pcm[240..resume].iter().all(|&v| v == 0.));
            assert_eq!(rec.voice.pcm[resume..resume + 240], [0.5; 240]);
            assert_eq!(rec.voice.pcm[resume + 240..resume + 480], [0.75; 240]);
        }
    }

    #[test]
    fn callback_padding_clock_stops_and_stale_ids_keep_their_positions() {
        let taps = Taps::default();
        taps.start(1);
        taps.push(Endpoint::Mic, 0, 0., &[0.9], 1, false);
        taps.start(2);
        let mut rec = Recording::new(2, 1., 9600);
        taps.push(Endpoint::Mic, 100, 1., &[0.5; 480], 1, false);
        taps.push(Endpoint::Vac, 0, 1., &[0., 0., 0.2, 0.2], 2, false);
        taps.push(Endpoint::Vac, 2, 1.1, &[0.4, 0.4], 2, true);
        taps.drain(Some(&mut rec));
        assert_eq!(&rec.raw.pcm[..2], &[0.5; 2]);
        assert_eq!(rec.voice.pcm[1], 0.2);
        assert!(rec.voice.pcm[2..4800].iter().all(|x| *x == 0.));
        assert_eq!(rec.voice.pcm[4800], 0.4);
        assert_eq!(rec.length(1.15), 7200);
    }
}
