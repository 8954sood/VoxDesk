"""Time-based engine supervision shared by the live controller and trace replay."""

POLL_SECONDS = 0.5
STARTUP_TIMEOUT = 25
STATUS_TIMEOUT = 4


def observe(progress, counts, now, running):
    for name, count in counts.items():
        previous = progress.get(name)
        if previous is None or count != previous[0] or not running:
            progress[name] = count, now


def failure(progress, running, initializing, deadline, now):
    if running:
        for name, (_, at) in progress.items():
            if now - at > 2.5:
                code = {"capture": 20, "output": 21, "model": 22, "denoise": 23}.get(name, 1)
                return f"Rust 오디오 단계 정지: {name}", code
    if now > deadline:
        return "Rust 엔진 응답 시간 초과", 22 if initializing == "model" else None
    return None
