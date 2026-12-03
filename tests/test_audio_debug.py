import json
from types import SimpleNamespace

from voxdesk import audio_debug
from voxdesk.engine import EngineConfig


def test_debug_history_opt_in_delta_restart_rotation(tmp_path, monkeypatch):
    tick = [10.]
    monkeypatch.setattr(audio_debug.time, "monotonic", lambda: tick[0])
    log = audio_debug.AudioDebugLog(tmp_path)
    s = dict(state="running", provider="CPUExecutionProvider", underruns=10, stream_id=7,
             raw=[12345], profile="private", audio_health={"played_samples":480})
    s["audio_health"].update(raw_queue={"full": 0}, denoised_queue={"full": 1, "last_full": {"sample": 9600}})
    s["audio_health"]["last_output_expiry"] = {"requested_frames": 9600, "dropped_frames": 10}
    engine = SimpleNamespace()
    log.sample(s, engine, EngineConfig)
    assert list(tmp_path.iterdir()) == []
    log.enable(True)
    assert audio_debug.AudioDebugLog(tmp_path).enabled
    log.sample(s, engine, EngineConfig)
    s.update(underruns=12)
    tick[0] += .5
    log.sample(s, engine, EngineConfig)
    tick[0] += .5
    log.sample(s, engine, EngineConfig)
    s.update(stream_id=8, underruns=0, notice="DirectML → CPU 분리 · test")
    log.sample(s, engine, EngineConfig)
    path = log.directory / "audio-debug.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]
    assert len(rows) == 3 and rows[1]["delta"]["underruns"] == 2
    assert rows[2]["delta"] == {} and rows[2]["notice"].endswith("test")
    assert rows[0]["raw_queue"]["full"] == 0
    assert rows[0]["denoised_queue"]["last_full"] == {"sample": 9600}
    assert rows[0]["last_output_expiry"] == {"requested_frames": 9600, "dropped_frames": 10}
    assert "profile" not in rows[0] and "raw" not in rows[0]
    log.limit = 1
    for i in range(8):
        tick[0] += 2
        log.sample(s, engine, EngineConfig)
    assert len(list(log.directory.iterdir())) == 1 + log.backups
    log.enable(False)
    before = path.read_bytes()
    tick[0] += 2
    log.sample(s, engine, EngineConfig)
    assert path.read_bytes() == before and not audio_debug.AudioDebugLog(tmp_path).enabled
