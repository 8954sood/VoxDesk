"""Summarize continuous windows in an opt-in VoxDesk audio-debug.jsonl log."""
import argparse
import json
from pathlib import Path


ENDPOINTS = ("captured_samples", "requested_samples")
COUNTERS = (*ENDPOINTS, "generated_samples", "played_samples", "starved_samples",
            "input_discarded", "output_discarded", "output_underflows", "capture_overflows")


def describe(rows, span):
    first, last = rows[0], rows[-1]
    delta = {key: last[key] - first[key] for key in COUNTERS
             if first.get(key) is not None and last.get(key) is not None}
    queue = [r["output_queue_samples"] for r in rows]
    ppm = [r["clock_correction_ppm"] for r in rows if r.get("clock_correction_ppm") is not None]
    return dict(stream_id=first["stream_id"], provider=first.get("provider"),
                start=first.get("time"), end=last.get("time"), seconds=round(span, 3),
                complete=span >= 60, captured_hz=round(delta["captured_samples"] / span, 2),
                requested_hz=round(delta["requested_samples"] / span, 2),
                queue_min=min(queue), queue_max=max(queue),
                queue_frames_per_second=round((queue[-1] - queue[0]) / span, 3),
                correction_ppm_range=[min(ppm), max(ppm)] if ppm else None, delta=delta)


def windows(records):
    rows = []
    span = 0.
    for row in records:
        valid = (row.get("state") == "running" and row.get("stream_id") is not None
                 and all(row.get(k) is not None for k in (*ENDPOINTS, "output_queue_samples")))
        interval = row.get("interval_s")
        continuous = False
        if rows and valid and interval is not None and 0 < interval <= 60:
            previous = rows[-1]
            # Recorded deltas distinguish adjacent rows from missing log rotations.
            changes = row.get("delta", {})
            continuous = (row["stream_id"] == previous["stream_id"]
                          and row.get("provider") == previous.get("provider")
                          and all(row[k] >= previous[k] and changes.get(k) == row[k] - previous[k]
                                  for k in ENDPOINTS)
                          and all(row[k] >= previous[k] for k in COUNTERS
                                  if row.get(k) is not None and previous.get(k) is not None))
        if not continuous:
            if span:
                yield describe(rows, span)
            rows = [row] if valid else []
            span = 0.
            continue
        rows.append(row)
        span += interval
        if span >= 60:
            yield describe(rows, span)
            rows = [row]
            span = 0.
    if span:
        yield describe(rows, span)


def records(paths):
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path} line {number}: {exc.msg}") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="+", help="One or more log files, oldest first")
    args = parser.parse_args()
    for window in windows(records(args.log)):
        print(json.dumps(window, allow_nan=False))
