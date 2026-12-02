"""Replay simulated Rust stdout delivery times against the VoxDesk watchdog."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voxdesk import watchdog


def replay(rows):
    progress = {}
    latest = {}
    running = False
    deadline = watchdog.STARTUP_TIMEOUT
    interval = int(watchdog.POLL_SECONDS * 1_000_000_000)
    tick = interval
    last_progress = 0.0
    last = 0

    def poll(until):
        nonlocal tick
        while tick <= until:
            result = watchdog.failure(progress, running, None, deadline, tick / 1e9, last_progress)
            if result:
                reason, code = result
                return dict(at_ms=tick / 1e6, reason=reason, fault_code=code)
            tick += interval
        return None

    # Rows carry send and FIFO delivery times. If a pause extends beyond a
    # terminal event, polls must stop at EOF, even with earlier queued messages.
    pending = deque()

    def advance(until):
        nonlocal running, deadline, last_progress
        while pending and pending[0]["ns"] <= until:
            row = pending.popleft()
            result = poll(row["ns"] - 1)
            if result:
                return result
            now = row["ns"] / 1e9
            msg = row["message"]
            if "sampled_at" in msg:
                now = watchdog.sample_time(msg, now, latest)
                if now is None:
                    continue
            if "progress" in msg:
                last_progress = now
                watchdog.observe(progress, msg["progress"], now, running)
            elif msg.get("state") == "running":
                if not running:
                    last_progress = now
                running = True
                deadline = now + watchdog.STATUS_TIMEOUT
        return poll(until)

    for row in rows:
        if "end_ns" in row:
            return advance(row["end_ns"])
        sent = row["sent_ns"]
        if sent < last or row["ns"] < sent:
            raise ValueError("invalid IPC timestamps")
        last = sent
        pending.append(row)
        # Delay polls at exactly the send time until all same-time messages arrive.
        result = advance(sent - 1)
        if result:
            return result
    raise ValueError("incomplete trace: missing end_ns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    with args.trace.open(encoding="utf8") as source:
        print(json.dumps({"first_watchdog_failure": replay(json.loads(line) for line in source)},
                         ensure_ascii=False, indent=2))
