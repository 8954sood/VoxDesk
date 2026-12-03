"""Opt-in, bounded audio health history. Called from the GUI, never an audio callback."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from . import __version__

COUNTERS = (
    "input_discarded", "output_discarded", "underruns", "capture_overflows", "output_underflows",
    "captured_samples", "worker_input_samples", "generated_samples", "played_samples",
    "requested_samples", "starved_samples", "stale_output_samples", "buffer_dropped_samples",
    "reset_output_samples", "slow_blocks", "input_queue_overflows",
)


class AudioDebugLog:
    limit = 8 * 1024 * 1024
    backups = 3

    def __init__(self, root: Path):
        self.directory = root / "logs"
        self.marker = root / "audio-debug.enabled"
        self.enabled = self.marker.is_file()
        self.last = None
        self.key = None
        self.previous = {}

    def enable(self, value):
        if value:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.marker.touch()
        else:
            self.marker.unlink(missing_ok=True)
        self.enabled = value
        self.last = self.key = None
        self.previous = {}

    def sample(self, status, engine, config):
        if not self.enabled:
            return
        now = time.monotonic()
        key = tuple(status.get(k) for k in ("state", "provider", "notice", "error", "stream_id", "retry"))
        transition = self.key != key
        if not transition and (key[0] != "running" or now - self.last < 1):
            return
        fields = {k: status[k] for k in ("state", "provider", "notice", "error", "retry", "retry_after_s", "fault_code", "overloaded", "input_db", "output_db",
                  "latency_ms", "stream_id", *COUNTERS) if k in status}
        health = dict(status.get("audio_health", {}))
        if hasattr(engine, "debug_snapshot"):
            health.update(engine.debug_snapshot())
        # Keep the on-disk schema explicit, including for older engine adapters.
        for name in (*COUNTERS, "backend", "stream_id", "epoch", "effective_threads", "effective_precision",
                     "peak_df_ms", "peak_inference_ms", "denoised_samples", "clock_drift_ppm", "clock_correction_ppm", "reserve_target_frames", "input_queue_blocks", "output_queue_samples", "worker_input_age_ms", "peak_worker_block_ms",
                     "source_age_limit_ms", "input_callback_age_ms", "output_callback_age_ms",
                     "recent_inference_peak_ms", "recent_capture_gap_peak_ms", "recent_render_gap_peak_ms",
                     "input_timing_age_ms", "output_timing_lead_ms", "input_backend", "output_backend", "inference_mmcss",
                     "raw_queue", "denoised_queue", "last_output_expiry"):
            if name in health:
                fields[name] = health[name]
        heartbeat = status.get("heartbeat_at")
        if heartbeat is not None:
            fields["heartbeat_age_ms"] = round(1000 * max(0, now - heartbeat), 1)
        stream = fields.get("stream_id")
        transition = transition or stream != self.previous.get("stream_id")
        counts = {k: fields[k] for k in COUNTERS if k in fields}
        delta = {k: v - self.previous[k] for k, v in counts.items()
                 if not transition and k in self.previous and v >= self.previous[k]}
        row = dict(time=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                   version=__version__, interval_s=None if transition else round(now - self.last, 3),
                   **fields, delta=delta)
        if transition:
            cfg = config()
            row["config"] = {k: getattr(cfg, k) for k in ("device", "precision", "threads", "chunk_ms",
                "buffer_ms", "denoise", "noise_model", "low_latency_denoise", "short_output_period")}
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "audio-debug.jsonl"
        payload = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        if path.exists() and path.stat().st_size + len(payload) > self.limit:
            for i in range(self.backups, 0, -1):
                old = path if i == 1 else path.with_name(f"{path.name}.{i-1}")
                if old.exists():
                    old.replace(path.with_name(f"{path.name}.{i}"))
        with path.open("ab") as log:
            log.write(payload)
        self.previous = dict(counts, stream_id=stream)
        self.key, self.last = key, now
