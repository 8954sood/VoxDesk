"""Time-based engine supervision shared by the live controller and trace replay."""

import math

POLL_SECONDS = 0.5
STARTUP_TIMEOUT = 25
STATUS_TIMEOUT = 4


def sample_time(message, received, latest):
    """Rust QPC and Python monotonic share the Windows performance counter."""
    kind = "progress" if "progress" in message else "status"
    stamp = message.get("sampled_at", received)  # Also accept older engines.
    if (type(stamp) not in (int, float) or not math.isfinite(stamp)
            or not 0 <= received - stamp <= 1.5 or stamp <= latest.get(kind, -1)):
        return None
    latest[kind] = stamp
    return stamp


def observe(progress, counts, now, running):
    for name, count in counts.items():
        previous = progress.get(name)
        changed = (previous is None or count != previous[0] or not running
                   or now - previous[2] > 1.5)
        progress[name] = (count, now if changed else previous[1], now)


def failure(progress, running, initializing, deadline, now, last_progress):
    if not running:
        if now > deadline:
            return "Rust 엔진 초기화 시간 초과", 22 if initializing == "model" else None
        return None

    # Only a fresh progress packet can identify a stalled device or worker.
    if now - last_progress <= 1.5:
        fresh = {name for name, (_, _, received) in progress.items() if now - received <= 1.5}
        stalled = {name for name in fresh if now - progress[name][1] > 2.5}
        endpoints = stalled.intersection(("capture", "output"))
        if len(endpoints) == 2:
            return "Rust 입력·출력 동시 정지", 1
        # VAC requests advance independently of the model. A stopped VAC can
        # block publication while capture and denoise continue consuming input.
        for name, code in (("output", 21), ("capture", 20), ("denoise", 23), ("model", 22)):
            if name in stalled:
                if name == "model" and not {"output", "capture", "denoise"} <= fresh:
                    return "Rust 단계 진행 정보 불완전", 1
                return f"Rust 오디오 단계 정지: {name}", code
    if now > deadline and now - last_progress > STATUS_TIMEOUT:
        return "Rust IPC 응답 시간 초과", 1
    if now - last_progress > STATUS_TIMEOUT:
        return "Rust 진행 상태 메시지 시간 초과", 1
    if now > deadline + POLL_SECONDS:
        return "Rust 처리 상태 메시지 시간 초과", 1
    return None
