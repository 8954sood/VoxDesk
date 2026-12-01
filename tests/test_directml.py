from dataclasses import replace
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from test_engine import FakeStream
from voxdesk import engine
from voxdesk.voxlock_core import HOP, NFFT, PAD, PRECISIONS, VoxLock


GPU = "DmlExecutionProvider"
CPU = "CPUExecutionProvider"
CONFIG = engine.EngineConfig(device="gpu", chunk_ms=8, buffer_ms=0)
FRAMES = engine.RATE * CONFIG.chunk_ms // 1000


class Clock:
    now = 0.

    def __call__(self):
        return self.now


def voice():
    t = np.arange(48000, dtype=np.float32) / 16000
    return (.1 * (np.sin(2*np.pi*173*t) + .35*np.sin(2*np.pi*520*t))
            * (.2 + .8*np.sin(2*np.pi*3*t)**2)).astype(np.float32)


@pytest.mark.parametrize(("gain", "seconds", "error"), [
    (.1, .003, None),
    (0., .001, "유효한 분리 음성"),
    (.1, .024, "실시간 처리 지연"),
    (np.nan, .001, "유효하지 않은 출력"),
])
def test_startup_probe_distinguishes_signal_silence_and_delay(gain, seconds, error):
    clock = Clock()
    reference = voice()
    reference[:16000] = 0.

    def push(x):
        clock.now += seconds
        return x * gain

    model = SimpleNamespace(stream=lambda _: SimpleNamespace(push=push))
    if error:
        with pytest.raises(RuntimeError, match=error):
            engine.probe_directml(model, reference, CONFIG, clock=clock)
    else:
        engine.probe_directml(model, reference, CONFIG, clock=clock)


def test_probe_rejects_missing_chunks_even_if_other_chunks_make_up_samples():
    chunks = iter([np.zeros(HOP, np.float32)] * 6 + [np.empty(0, np.float32), np.ones(2 * HOP, np.float32)])
    model = SimpleNamespace(stream=lambda _: SimpleNamespace(push=lambda _: next(chunks)))
    with pytest.raises(RuntimeError, match="청크 길이"):
        engine.probe_directml(model, voice(), CONFIG)


@pytest.fixture
def live(monkeypatch):
    app = engine.LiveEngine(".")
    calls = []
    streams = []

    class AudioStream:
        def __init__(self, device, channels, callback, **kwargs):
            self.device = device
            self.callback = callback
            self.closed = False
            streams.append(self)

        def start(self):
            pass

        def abort(self, **kwargs):
            pass

        def close(self, **kwargs):
            self.closed = True

    monkeypatch.setattr(engine, "_sd", lambda: SimpleNamespace(
        InputStream=AudioStream, OutputStream=AudioStream, WasapiSettings=lambda **_: None))
    monkeypatch.setattr(engine, "devices", lambda **_: [
        engine.Device(1, "mic", 1, 0, "host", engine.RATE),
        engine.Device(2, "Line 1 (Virtual Audio Cable)", 0, 2, "Windows WASAPI", engine.RATE),
    ])
    monkeypatch.setattr(engine, "prepare_reference", lambda _: voice())
    try:
        yield app, calls, streams
    finally:
        app.stop()


def model_factory(calls, *, probe=None, runtime=None):
    def create(_, config, *, live=False):
        calls.append((config.device, live))
        provider = GPU if config.device == "gpu" else CPU
        streams = 0

        def stream(_):
            nonlocal streams
            streams += 1
            fake = FakeStream()
            special = probe if streams == 1 else runtime
            if provider == GPU and special is not None:
                fake.push = special
            return fake

        return SimpleNamespace(provider=provider, stream=stream)
    return create


def capture(p, *, status=None):
    x = (.2 * np.sin(np.arange(FRAMES, dtype=np.float32) * 321 * 2*np.pi / engine.RATE))[:, None]
    p.audio_in.callback(x, FRAMES, None, status)
    return x


def playout(p, *, status=None):
    y = np.ones((FRAMES, 2), dtype=np.float32)
    p.audio_out.callback(y, FRAMES, None, status)
    return y


def wait_until(check, timeout=3):
    deadline = time.monotonic() + timeout
    while not check() and time.monotonic() < deadline:
        time.sleep(.002)
    assert check()


@pytest.mark.parametrize(("probe_gain", "provider"), [(.1, GPU), (0., CPU)])
def test_live_start_publishes_provider_and_plays_only_separated_audio(monkeypatch, live, probe_gain, provider):
    app, calls, streams = live

    def probe(x):
        assert not streams  # The startup check runs before either callback is opened.
        return probe_gain * x

    monkeypatch.setattr(engine, "create_model", model_factory(calls, probe=probe))
    app.start(1, 2, [], CONFIG)
    p = app._active
    assert [stream.device for stream in streams] == [2, 1]
    assert app.status()["provider"] == provider
    if provider == CPU:
        assert "유효한 분리 음성" in app.status()["notice"]
        assert calls == [("gpu", True), ("cpu", False)]
    else:
        assert app.status()["notice"] == ""
        assert calls == [("gpu", True)]
    assert not playout(p).any()
    assert app.status()["output_db"] == -90.
    x = capture(p)
    wait_until(lambda: p.output.size >= FRAMES)
    y = playout(p)
    np.testing.assert_array_equal(y[:, 0], y[:, 1])
    assert .002 < np.max(np.abs(y)) < .2 * np.max(np.abs(x))
    assert app.status()["output_db"] > -60.
    app.stop()
    assert not playout(p).any()


@pytest.mark.parametrize(("stage", "native_message", "reason"), [
    ("startup", b"Exception(2) tid(14b0) 887A0005 GPU \xc0", "DXGI_ERROR_DEVICE_REMOVED, 0x887A0005"),
    ("runtime", b"HRESULT 0x887a0007 \xc0", "HRESULT 0x887A0007"),
    ("startup", b"ORT \xc0", "DirectML 오류 메시지를 해석할 수 없습니다"),
])
def test_localized_directml_failure_shows_native_reason_and_active_cpu(monkeypatch, live, stage, native_message, reason):
    app, calls, _ = live

    def fail(_):
        native_message.decode("utf-8")

    monkeypatch.setattr(engine, "create_model", model_factory(
        calls, probe=fail if stage == "startup" else None, runtime=fail if stage == "runtime" else None))
    app.start(1, 2, [], CONFIG)
    if stage == "runtime":
        assert app.status()["provider"] == GPU
        capture(app._active)
    wait_until(lambda: app.status()["provider"] == CPU)
    assert reason in app.status()["notice"]
    assert calls == [("gpu", True), ("cpu", False)]


def test_valid_live_silence_does_not_trigger_directml_fallback(monkeypatch, live):
    app, calls, _ = live
    monkeypatch.setattr(engine, "create_model", model_factory(calls, runtime=np.zeros_like))
    app.start(1, 2, [], CONFIG)
    p = app._active
    capture(p)
    wait_until(lambda: p.output.size == FRAMES)
    assert not playout(p).any()
    status = app.status()
    assert status["output_db"] == -90. and status["input_db"] > -60.
    assert status["input_discarded"] == status["output_discarded"] == 0
    assert not p.directml_problem()


def test_late_output_and_audio_callback_flags_are_counted_separately(monkeypatch, live):
    app, calls, _ = live
    clock = Clock()
    clock.now = 10.
    monkeypatch.setattr(engine, "time", SimpleNamespace(perf_counter=clock, monotonic=time.monotonic,
                                                       sleep=time.sleep))

    def late(x):
        if not p.output_discarded:
            clock.now += .140
        return x * .1

    monkeypatch.setattr(engine, "create_model", model_factory(calls, runtime=late))
    app.start(1, 2, [], CONFIG)
    p = app._active
    capture(p)
    wait_until(lambda: p.output.size == FRAMES)
    assert not playout(p).any()
    status = app.status()
    assert status["output_db"] == -90. and status["input_db"] > -60.
    assert status["output_discarded"] == FRAMES
    assert status["input_discarded"] == status["capture_overflows"] == 0
    capture(p)
    wait_until(lambda: p.output.size == FRAMES)
    assert not playout(p, status=SimpleNamespace(output_underflow=True)).any()
    capture(p, status=SimpleNamespace(input_overflow=True))
    status = app.status()
    assert status["output_discarded"] == 2 * FRAMES
    assert status["output_underflows"] == status["capture_overflows"] == 1
    assert status["input_discarded"] == status["underruns"] == 0
    assert "마이크 입력" in p.stalled()


def test_blocked_live_inference_mutes_and_falls_back_without_reusing_worker(monkeypatch, live):
    app, calls, streams = live
    entered = threading.Event()
    release = threading.Event()

    def blocked(x):
        entered.set()
        release.wait(5)
        return x * .1

    monkeypatch.setattr(engine, "create_model", model_factory(calls, runtime=blocked))
    app.start(1, 2, [], CONFIG)
    p = app._active
    try:
        capture(p)
        assert entered.wait(2)
        for _ in range(p.pending.maxsize + 1):
            capture(p)
        assert not playout(p).any()
        status = app.status()
        assert status["input_discarded"] == FRAMES * p.pending.maxsize
        assert status["capture_overflows"] == 0 and status["output_db"] == -90.
        wait_until(lambda: app.status()["provider"] == CPU)
        assert p.worker.is_alive()
        assert all(stream.closed for stream in streams[:2])
        assert [stream.device for stream in streams] == [2, 1, 2, 1]
        assert "응답하지" in app.status()["notice"]
        assert app.status()["input_discarded"] == status["input_discarded"]
        assert calls == [("gpu", True), ("cpu", False)]
    finally:
        release.set()
        p.worker.join(2)
    assert not playout(p).any()
    assert p.output.size == 0


def test_repeated_slow_results_trigger_fallback_without_a_hung_run(monkeypatch, live):
    app, calls, _ = live
    clock = Clock()
    clock.now = 10.
    monkeypatch.setattr(engine, "time", SimpleNamespace(perf_counter=clock, monotonic=time.monotonic,
                                                       sleep=time.sleep))

    def slow(x):
        clock.now += .05
        return .1 * x

    monkeypatch.setattr(engine, "create_model", model_factory(calls, runtime=slow))
    app.start(1, 2, [], CONFIG)
    p = app._active
    for _ in range(3):
        capture(p)
        wait_until(lambda: p.output.size == FRAMES)
        playout(p)
    wait_until(lambda: app.status()["provider"] == CPU)
    assert "속도를 따라가지" in app.status()["notice"]
    assert calls == [("gpu", True), ("cpu", False)]


def test_startup_timeout_does_not_spawn_another_directml_job(monkeypatch, live):
    app, calls, streams = live
    entered = threading.Event()
    release = threading.Event()

    def hang(x):
        entered.set()
        release.wait(5)
        return x * .1

    monkeypatch.setattr(app, "DIRECTML_START_TIMEOUT", .1)
    monkeypatch.setattr(engine, "create_model", model_factory(calls, probe=hang))
    try:
        app.start(1, 2, [], CONFIG)
        assert entered.is_set()
        assert app.status()["provider"] == CPU
        assert "제한 시간" in app.status()["notice"]
        app.start(1, 2, [], CONFIG)
        assert "아직 끝나지" in app.status()["notice"]
        assert calls == [("gpu", True), ("cpu", False), ("cpu", False)]
        assert len(streams) == 4  # Two CPU starts only.
    finally:
        release.set()
        app._gpu_preparation.join(2)


@pytest.fixture(scope="module", params=PRECISIONS)
def cpu_model(request):
    models = os.environ.get("VOXDESK_TEST_MODELS")
    if not models:
        pytest.skip("set VOXDESK_TEST_MODELS")
    precision = request.param
    root = Path(models)
    if precision != "int8" and not all((root / f"{name}.onnx").is_file() for name in PRECISIONS[precision]):
        pytest.skip(f"optional {precision} model unavailable")
    return root, precision, VoxLock(root, precision, 2)


@pytest.mark.parametrize("frames", range(1, 7))
def test_fixed_model_matches_dynamic_samples_and_recurrent_state(cpu_model, frames):
    root, precision, dynamic = cpu_model
    fixed = VoxLock(root, precision, 2, fixed_frames=frames)
    batch = frames * HOP
    waveform_size = NFFT + (frames - 1) * HOP
    assert fixed.chunk.get_inputs()[0].shape == [1, waveform_size]
    ref = voice()
    rng = np.random.default_rng(34)
    x = (.8 * ref[:9077] + rng.normal(0, .03, 9077)).astype(np.float32)
    cuts = (73, 255, 405, 971, 986, 2009, 2773, 5003, 6949)
    stream = fixed.stream(ref)
    original = dynamic.stream(ref)
    actual, expected = [], []
    for piece in np.split(x, cuts):
        actual.append(stream.push(piece))
        expected.append(original.push(piece))
    y, baseline = np.concatenate(actual), np.concatenate(expected)
    first = waveform_size - PAD
    runs = 1 + (len(x) - first) // batch
    end = first + (runs - 1) * batch
    assert len(y) == runs * batch - PAD
    assert 0 <= len(baseline) - len(y) < batch
    baseline = baseline[:len(y)]
    limit = .04 if precision.startswith("int8") else 1e-5
    assert np.linalg.norm(y - baseline) / np.linalg.norm(baseline) < limit

    # Give the dynamic session exactly the same frames at each ONNX call.
    # Comparing h/c at the same sample offset distinguishes state errors from
    # the numerical differences caused by changing batch boundaries in INT8.
    same_batches = dynamic.stream(ref)
    aligned = [same_batches.push(x[:first], frames_per_run=frames)]
    for start in range(first, end, batch):
        aligned.append(same_batches.push(x[start:start+batch], frames_per_run=frames))
    np.testing.assert_allclose(y, np.concatenate(aligned), rtol=1e-4, atol=2e-6)
    np.testing.assert_allclose(stream.h, same_batches.h, rtol=1e-4, atol=2e-6)
    np.testing.assert_allclose(stream.c, same_batches.c, rtol=1e-4, atol=2e-6)


@pytest.mark.parametrize("frames", [4, 6])
def test_fixed_preroll_alignment_and_recovery_reset(cpu_model, frames):
    root, precision, _ = cpu_model
    fixed = VoxLock(root, precision, 2, fixed_frames=frames)
    ref = voice()
    live = np.roll(ref, 931)[:3071]
    lead = np.concatenate((ref[-16000:], np.zeros(2000, np.float32)))
    strong = engine.FixedVoice(fixed, ref, True)
    batch = frames * HOP
    chunks = [live[start:start+batch] for start in range(0, len(live), batch)]
    direct = fixed.stream(ref)
    expected = np.concatenate([direct.push(lead), *(direct.push(x) for x in chunks)])[len(lead):]
    actual = np.concatenate([strong.push(x) for x in chunks])
    assert len(actual) > 0
    np.testing.assert_array_equal(actual, expected)
    strong.reset()
    fresh = fixed.stream(ref)
    for x in chunks:
        np.testing.assert_array_equal(strong.push(x), fresh.push(x))
