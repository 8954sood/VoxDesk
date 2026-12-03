import os
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from voxdesk import engine


@pytest.fixture
def backend(monkeypatch, tmp_path):
    mic = engine.Device(1, "Mic", 1, 0, "Windows WASAPI", 48000)
    out = engine.Device(2, "VAC", 0, 2, "Windows WDM-KS", 48000)
    monkeypatch.setattr(engine, "devices", lambda: [mic, out])
    monkeypatch.setattr(engine, "prepare_reference", lambda paths: [])
    monkeypatch.setattr(engine.native_vac, "model_config",
                        lambda directory, models, ref, cfg: {"gpu": cfg.device == "gpu"})
    monkeypatch.setattr(engine.native_vac, "live_settings", lambda *args: {})
    return engine.LiveEngine(tmp_path)


@pytest.mark.parametrize("at_recovery", [False, True])
def test_stop_and_device_change_during_initialization_or_fallback(backend, monkeypatch, at_recovery):
    from concurrent.futures import ThreadPoolExecutor
    spawned = threading.Event()
    processes = []
    paths = []

    def spawn(directory, cfg, **pipes):
        script = ('import sys; sys.exit(22)' if at_recovery
                  else 'import sys; print(\'{"initializing":"model"}\'); sys.stdin.read()')
        proc = subprocess.Popen([sys.executable, "-u", "-c", script], text=True, **pipes)
        processes.append(proc)
        paths.append(directory)
        spawned.set()
        return proc

    monkeypatch.setattr(engine.native_vac, "spawn", spawn)
    with ThreadPoolExecutor(1) as pool:
        starting = pool.submit(backend.start, 1, 2, [], engine.EngineConfig(device="gpu"))
        try:
            assert spawned.wait(3)
            if at_recovery:
                # Entry to the cancellable backoff is a deterministic barrier.
                with backend.lock:
                    session = backend.session
                session.proc.wait(timeout=3)
                for _ in range(500):
                    if backend.status()["state"] == "recovering":
                        break
                    threading.Event().wait(.001)
                assert backend.status()["state"] == "recovering"
                backend.devices_changed()
        finally:
            backend.stop()
        starting.result(timeout=3)
    assert backend.status() == {"state": "stopped"}
    assert len(processes) == 1
    assert all(p.poll() is not None and p.stdin.closed and p.stdout.closed for p in processes)
    assert all(not p.exists() for p in paths)


def test_new_start_or_stop_supersedes_preparation(backend, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    entered, release = threading.Event(), threading.Event()

    def prepare(paths):
        entered.set()
        assert release.wait(3)
        return []

    monkeypatch.setattr(engine, "prepare_reference", prepare)
    spawn = Mock()
    monkeypatch.setattr(engine.native_vac, "spawn", spawn)
    with ThreadPoolExecutor(1) as pool:
        old = pool.submit(backend.start, 1, 2, [], engine.EngineConfig())
        assert entered.wait(3)
        backend.stop()
        backend.devices_changed()
        release.set()
        old.result(timeout=3)
    spawn.assert_not_called()
    assert backend.status()["state"] == "stopped"


def test_repeated_failures_exhaust_retry_budget_with_virtual_waits(backend):
    def proc():
        return SimpleNamespace(stdout=['{"state":"running"}'], pid=123, returncode=1, wait=lambda: None)
    waits = []
    session = SimpleNamespace(proc=proc(), ready=threading.Event(), cancel=Mock(), retries=0,
                              cfg={"gpu": True}, notice="", capture={}, failure="", fault=None,
                              last_progress=0., running_since=None, test_event=threading.Event(),
                              error=lambda: "process exited", close=Mock())

    def restart():
        session.proc = proc()
        session.running_since = None

    session.restart = Mock(side_effect=restart)
    session.cancel.is_set.return_value = False
    session.cancel.wait.side_effect = lambda t: waits.append(t) or False
    backend._monitor(session, backend.serial)
    assert [sum(waits[n:n+2]) for n in range(0, len(waits), 2)] == [1, 2, 4, 8]
    assert session.restart.call_count == 4 and session.cfg["gpu"]
    assert backend.status()["state"] == "error"
    session.close.assert_called_once()


def test_old_process_reply_and_exit_cannot_replace_new_status(backend):
    old = SimpleNamespace(proc=SimpleNamespace(stdout=['{"state":"running"}']),
                          ready=threading.Event(), close=Mock())
    backend.serial = 2
    backend.state = {"state": "starting"}
    backend._monitor(old, 1)
    assert backend.status() == {"state": "starting"}
    old.close.assert_called_once()


def test_second_portable_instance_exits_while_first_owns_data_directory(tmp_path):
    from PySide6.QtCore import QLockFile
    from pathlib import Path

    lock = QLockFile(str(tmp_path / "app.lock"))
    assert lock.tryLock(0)
    try:
        env = dict(os.environ, VOXDESK_DATA_DIR=str(tmp_path))
        # --self-test would create diagnostics.json if the lock were bypassed.
        result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/run.py"), "--tray", "--self-test"],
                                env=env, capture_output=True, timeout=10)
        assert result.returncode == 0, result.stderr
        assert not (tmp_path / "diagnostics.json").exists()
    finally:
        lock.unlock()


def test_replacement_settings_win_while_old_session_releases_device(backend, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    # Both start requests must wait for the same device owner. Release the
    # cleanup barrier only after the second request has reserved its generation.
    first_waiter, second_waiter, released = (threading.Event() for _ in range(3))
    counter = []

    def wait_for_close(timeout):
        counter.append(True)
        (first_waiter if len(counter) == 1 else second_waiter).set()
        return released.wait(timeout)

    old = SimpleNamespace(closed=SimpleNamespace(wait=wait_for_close), test_event=threading.Event(),
                          stop=Mock(), device_change=threading.Event())
    backend.session = old
    backend.state = {"state": "recovering"}
    backend.devices_changed()
    assert old.device_change.is_set()
    calls = []

    def spawn(directory, cfg, **pipes):
        calls.append(cfg["gpu"])
        script = 'import sys; print(\'{"state":"running"}\'); sys.stdin.read()'
        return subprocess.Popen([sys.executable, "-u", "-c", script], text=True, **pipes)

    monkeypatch.setattr(engine.native_vac, "spawn", spawn)
    try:
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(backend.start, 1, 2, [], engine.EngineConfig(device="gpu"))
            assert first_waiter.wait(3)
            latest = pool.submit(backend.start, 1, 2, [], engine.EngineConfig(device="cpu"))
            assert second_waiter.wait(3)
            released.set()
            first.result(timeout=3)
            latest.result(timeout=3)
        assert calls == [False] and backend.status()["state"] == "running"
    finally:
        released.set()
        backend.stop()


def test_error_log_failure_still_starts_and_closes_child(monkeypatch):
    import tempfile
    from pathlib import Path

    original = Path.open

    def deny_log(path, *args, **kwargs):
        if path.name == "error.log":
            raise OSError("unavailable log")
        return original(path, *args, **kwargs)

    def spawn(directory, cfg, **pipes):
        assert pipes["stderr"] == subprocess.DEVNULL
        return subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                                text=True, **pipes)

    monkeypatch.setattr(Path, "open", deny_log)
    monkeypatch.setattr(engine.native_vac, "spawn", spawn)
    with tempfile.TemporaryDirectory() as outer:
        session = engine._Session(tempfile.TemporaryDirectory(dir=outer), {})
        try:
            assert session.proc.poll() is None and session.error()
        finally:
            session.close()
        assert not session.directory.exists() and session.closed.is_set()


def test_restarted_child_without_log_reports_its_own_fault(tmp_path, monkeypatch):
    import tempfile
    from pathlib import Path

    def spawn(directory, cfg, **pipes):
        script = ("import sys; print('previous input fault', file=sys.stderr); sys.exit(20)"
                  if cfg["first"] else "import sys; sys.exit(22)")
        return subprocess.Popen([sys.executable, "-c", script], text=True, **pipes)

    monkeypatch.setattr(engine.native_vac, "spawn", spawn)
    session = engine._Session(tempfile.TemporaryDirectory(dir=tmp_path), {"first": True})
    try:
        assert session.proc.wait(timeout=5) == 20
        assert session.error() == "previous input fault"
        session.cfg["first"] = False
        original = Path.open

        def readonly(path, mode="r", *args, **kw):
            if path.name == "error.log" and mode == "w":
                raise PermissionError("locked")
            return original(path, mode, *args, **kw)

        monkeypatch.setattr(Path, "open", readonly)
        session.restart()
        assert session.proc.wait(timeout=5) == 22
        assert "VoxLock" in session.error() and "22" in session.error()
    finally:
        session.close()


def test_cleanup_after_parent_exit_only_removes_owned_session_files(tmp_path):
    root = tmp_path / "live-sessions"
    abandoned = root / "VoxDesk-live-example"
    abandoned.mkdir(parents=True)
    (abandoned / ".voxdesk-session").touch()
    for name in ("stream.json", "enrollment.f32", "error.log", "voice-12.f32", "mic-12.f32"):
        (abandoned / name).write_bytes(b"session")
    foreign = root / "VoxDesk-live-other"
    foreign.mkdir()
    (foreign / "personal.wav").touch()
    (foreign / "error.log").touch()
    sibling = tmp_path / "VoxDesk-live-outside"
    sibling.mkdir()
    (sibling / "enrollment.f32").touch()
    engine.clean_abandoned_sessions(root)
    assert not abandoned.exists()
    assert (foreign / "personal.wav").exists() and (foreign / "error.log").exists()
    assert (sibling / "enrollment.f32").exists()


@pytest.fixture
def recording_backend(backend, monkeypatch):
    script = """
import json, struct, sys
from pathlib import Path
print('{"state":"running"}', flush=True)
for line in sys.stdin:
    cmd, ident, *_ = line.split()
    if cmd == "finish":
        for track in ("mic", "voice"):
            Path(f"{track}-{ident}.f32").write_bytes(struct.pack("<f", 0.25))
        print(json.dumps({"recorded": True, "id": int(ident)}), flush=True)
"""
    def spawn(directory, cfg, **pipes):
        return subprocess.Popen([sys.executable, "-u", "-c", script], cwd=directory, text=True, **pipes)

    monkeypatch.setattr(engine.native_vac, "spawn", spawn)
    backend.start(1, 2, [], engine.EngineConfig())
    try:
        yield backend
    finally:
        backend.stop()


def test_slow_recording_read_allows_status_and_stop(recording_backend, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    backend = recording_backend
    session = backend.session
    token = backend.begin_test()
    entered, release = threading.Event(), threading.Event()
    read = engine.np.fromfile

    def slow_read(path, *args, **kwargs):
        entered.set()
        assert release.wait(5)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(engine.np, "fromfile", slow_read)
    with ThreadPoolExecutor(2) as pool:
        result = pool.submit(backend.end_test, token)
        try:
            assert entered.wait(3)
            assert pool.submit(backend.status).result(timeout=1)["state"] == "running"
            pool.submit(backend.stop).result(timeout=2)
            assert session.proc.poll() is not None
            assert session.directory.is_dir()
        finally:
            release.set()
        with pytest.raises(RuntimeError):
            result.result(timeout=2)
    assert not session.directory.exists()


def test_replacing_recording_wakes_previous_finish(recording_backend, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    live = recording_backend
    session = live.session
    token = live.begin_test()
    sent = threading.Event()
    send = session.send

    def delay_first_finish(command):
        if command.startswith(f"finish {token} "):
            sent.set()
        else:
            send(command)

    monkeypatch.setattr(session, "send", delay_first_finish)
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(live.end_test, token)
        assert sent.wait(2)
        next_token = live.begin_test()
        with pytest.raises(RuntimeError, match="중단"):
            result.result(timeout=1)
        assert all(len(track) == 1 for track in live.end_test(next_token))


def test_cancel_with_disconnected_child_releases_recording(recording_backend, monkeypatch):
    live = recording_backend
    token = live.begin_test()
    session = live.session
    with monkeypatch.context() as patch:
        patch.setattr(session, "send", Mock(side_effect=BrokenPipeError()))
        live.cancel_test(token)
    assert session.test_id is None and session.test_event.is_set()
    assert all(len(track) == 1 for track in live.end_test(live.begin_test()))


def test_failed_recording_read_cleans_files_and_allows_next_test(recording_backend, monkeypatch):
    live = recording_backend
    token = live.begin_test()
    read = engine.np.fromfile

    def fail_voice(path, *args, **kwargs):
        if path.name.startswith("voice-"):
            raise OSError("voice read failed")
        return read(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(engine.np, "fromfile", fail_voice)
        with pytest.raises(OSError, match="voice read failed"):
            live.end_test(token)
    assert not list(live.session.directory.glob(f"*-{token}.f32"))
    raw, voice = live.end_test(live.begin_test())
    assert raw.tolist() == voice.tolist() == [0.25]

@pytest.mark.skipif(sys.platform != "win32", reason="Windows delete sharing")
def test_session_cleanup_after_short_lived_error_log_lock(monkeypatch):
    import tempfile

    def spawn(directory, cfg, **pipes):
        return subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                                text=True, **pipes)

    monkeypatch.setattr(engine.native_vac, "spawn", spawn)
    with tempfile.TemporaryDirectory() as outer:
        tmp = tempfile.TemporaryDirectory(dir=outer)
        session = engine._Session(tmp, {})
        # A second reader can outlive the child. Release its real Windows file
        # handle immediately after the first confirmed sharing violation.
        reader = (session.directory / "error.log").open("rb")
        cleanup = tmp.cleanup
        failures = []

        def cleanup_with_reader():
            try:
                cleanup()
            except PermissionError as exc:
                failures.append(exc.winerror)
                reader.close()
                raise

        monkeypatch.setattr(tmp, "cleanup", cleanup_with_reader)
        try:
            session.close()
        finally:
            reader.close()
        assert failures == [32]
        assert session.closed.is_set() and not session.directory.exists()
