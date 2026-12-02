//! Do not read child stdout until its real render callback and command worker
//! have made progress. A large first status fills the anonymous OS pipe.
use crate::{
    audio::*,
    meters::Meters,
    recording::commands,
    telemetry::{Latest, write_pending},
};
use std::{
    io::BufRead,
    process::{Command, Stdio},
    sync::{Arc, mpsc},
    time::Duration,
};

#[test]
fn slow_stdout() {
    if std::env::var_os("VOXDESK_PIPE_CHILD").is_some() {
        let m = Arc::<Meters>::default();
        let status = Latest::default();
        let progress = Latest::default();
        let (tx, rx) = mpsc::sync_channel(4);
        let (cmd, lines) = mpsc::sync_channel(4);
        let (entered, waiting) = mpsc::channel();
        let (ready, finished) = mpsc::channel();
        status.publish("x".repeat(4 * 1024 * 1024));
        let (mut audio, consumer) = rtrb::RingBuffer::new(4);
        let mut render = Render::new(
            PlaybackConfig {
                recovery: RecoveryPolicy::Standard,
                chunk_ms: 8,
                buffer_ms: 0,
                fixed_buffer: false,
                period: 240,
                trace: false,
                stage_timing: false,
            },
            consumer,
            Arc::default(),
            None,
            0,
        );
        std::thread::scope(|s| {
            let m1 = m.clone();
            s.spawn(move || commands(m1, std::env::temp_dir(), || 0., lines, tx));
            let status = &status;
            let meters = m.clone();
            s.spawn(move || {
                write_pending(&meters, &rx, &progress, status, |s| {
                    entered.send(()).unwrap();
                    serde_json::json!({"status":s})
                })
                .unwrap();
                finished.recv().unwrap();
                for _ in 0..2 {
                    write_pending(
                        &meters,
                        &rx,
                        &progress,
                        status,
                        |s| serde_json::json!({"status":s}),
                    )
                    .unwrap();
                }
            });
            waiting.recv().unwrap();
            for frame in 0..1000 {
                let first = frame as f64 * 0.005;
                audio
                    .push(Output {
                        first,
                        len: 240,
                        pcm: [0.5; MAX_OUTPUT + 1],
                    })
                    .ok()
                    .unwrap();
                let mut dst = [0.; 240];
                render.fill_at(&mut dst, 1, false, first);
                assert_eq!(dst, [0.5; 240]);
                status.publish(frame.to_string());
            }
            for id in [41, 42] {
                cmd.send(format!("finish {id}")).unwrap();
            }
            // The debug command is a barrier after both mandatory replies.
            cmd.send("debug on".into()).unwrap();
            while !m.debug.load(std::sync::atomic::Ordering::Acquire) {
                std::thread::yield_now();
            }
            eprintln!("rendered 240000");
            ready.send(()).unwrap();
            drop(cmd);
        });
        return;
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "stdout_test::slow_stdout", "--nocapture"])
        .env("VOXDESK_PIPE_CHILD", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let err = child.stderr.take().unwrap();
    let (notify, observed) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in std::io::BufReader::new(err).lines().map_while(Result::ok) {
            if line == "rendered 240000" {
                let _ = notify.send(());
            }
        }
    });
    if observed.recv_timeout(Duration::from_secs(10)).is_err() {
        let _ = child.kill();
        let _ = child.wait();
        panic!("audio or commands blocked behind stdout");
    }
    let out = child.wait_with_output().unwrap();
    reader.join().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    let replies: Vec<_> = stdout
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter_map(|m| m.get("id")?.as_u64())
        .collect();
    assert_eq!(replies, [41, 42]);
    assert!(stdout.contains(r#"{"status":"999"}"#));
}
