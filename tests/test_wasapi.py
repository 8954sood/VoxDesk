"""Low-period selection and failure paths must never change inference engines."""

from dataclasses import replace
from types import SimpleNamespace
import pytest
from voxdesk import engine, wasapi
from test_engine import FakeModel


@pytest.mark.parametrize(
    "args,expected",
    [
        ((128, 1, 480, 0), 128),
        ((128, 8, 480, 130), 136),
        ((480, 480, 480, 0), 480),
    ],
)
def test_period_respects_driver_minimum_and_fundamental(args, expected):
    assert wasapi.choose_period(*args) == expected


@pytest.mark.parametrize("args", [(0, 1, 480), (128, 0, 480), (480, 1, 128), (128, 8, 480, 481)])
def test_unsupported_period_is_rejected(args):
    with pytest.raises(ValueError):
        wasapi.choose_period(*args)


@pytest.fixture
def streams(monkeypatch):
    opened = []

    class Audio:
        def __init__(self, kind, **kwargs):
            self.kind, self.kwargs, self.closed, self.started = kind, kwargs, False, False
            self.info = {"backend": "IAudioClient3", "period_frames": 128} if kind == "native" else {}
            opened.append(self)

        def start(self):
            self.started = True

        def abort(self, **kwargs):
            pass

        def close(self, **kwargs):
            self.closed = True

    monkeypatch.setattr(engine, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(
        engine,
        "_sd",
        lambda: SimpleNamespace(
            OutputStream=lambda **kw: Audio("portaudio", **kw),
            InputStream=lambda **kw: Audio("capture", **kw),
            WasapiSettings=lambda **kw: None,
        ),
    )
    monkeypatch.setattr(wasapi, "SharedOutput", lambda **kw: Audio("native", **kw))
    return opened, Audio


OUT = engine.Device(2, "CABLE Input(VB-Audio Virtual Cable)", 0, 2, "Windows WASAPI", 48000)
MIC = engine.Device(1, "microphone", 1, 0, "Windows WASAPI", 48000)
CFG = engine.EngineConfig(device="cpu", chunk_ms=8, buffer_ms=0, short_output_period=True)


@pytest.mark.parametrize("name,period", [(OUT.name, 0), ("Line 1(Virtual Audio Cable)", 240)])
def test_selects_shared_period_for_the_cable_driver(streams, name, period):
    p = engine._Pipeline(FakeModel(), None, CFG)
    stream = p.open_output(replace(OUT, name=name))
    assert stream.kwargs["period_frames"] == period
    assert stream.kwargs["target_periods"] == (1 if period else 2)


@pytest.mark.parametrize(
    "cfg,kind",
    [
        (CFG, "native"),
        (replace(CFG, short_output_period=False), "portaudio"),
        (replace(CFG, device="gpu"), "portaudio"),
        (replace(CFG, device="gpu", denoise=True), "native"),
        (replace(CFG, chunk_ms=16, denoise=True), "native"),
        (replace(CFG, chunk_ms=16), "portaudio"),
        (replace(CFG, device="gpu", chunk_ms=16, denoise=True), "portaudio"),
        (replace(CFG, precision="fp16", denoise=True), "portaudio"),
        (replace(CFG, chunk_ms=32), "portaudio"),
        (replace(CFG, buffer_ms=12), "portaudio"),
    ],
)
def test_auto_selects_a_supported_low_latency_configuration(streams, cfg, kind):
    p = engine._Pipeline(FakeModel(), None, cfg)
    out = p.open_output(OUT)
    assert out.kind == kind
    assert out.kwargs["channels"] == 2 and out.kwargs["samplerate"] == 48000
    assert p.model_name == "fake"
    out.close()


def test_unsupported_mix_format_falls_back_visibly_without_changing_model(monkeypatch, streams):
    def unavailable(**kw):
        raise OSError("unsupported mix format")

    monkeypatch.setattr(wasapi, "SharedOutput", unavailable)
    p = engine._Pipeline(FakeModel(), None, CFG)
    out = p.open_output(OUT)
    assert out.kind == "portaudio" and p.model_name == "fake"
    assert "unsupported mix format" in p.notice
    assert p.output_backend["fallback_reason"] == "unsupported mix format"
    with pytest.raises(OSError, match="unsupported mix format"):
        p.open_output(OUT, backend="wasapi")


def test_explicit_legacy_backend_can_be_used_for_matched_baseline(monkeypatch, streams):
    monkeypatch.setattr(wasapi, "SharedOutput", lambda **kw: pytest.fail("native opened"))
    p = engine._Pipeline(FakeModel(), None, CFG)
    assert p.open_output(OUT, backend="portaudio").kind == "portaudio"


def test_start_failure_closes_native_and_starts_legacy_output(monkeypatch, streams):
    opened, Audio = streams

    def native(**kw):
        out = Audio("native", **kw)

        def start():
            raise OSError("device period locked")

        out.start = start
        return out

    monkeypatch.setattr(wasapi, "SharedOutput", native)
    p = engine._Pipeline(FakeModel(), None, CFG)
    try:
        p.open(MIC, OUT)
        assert opened[0].closed
        assert p.audio_out.kind == "portaudio" and p.audio_out.started
        assert p.audio_in.started and not p.fault.is_set()
        assert "device period locked" in p.notice
    finally:
        p.close()
    assert all(out.closed for out in opened)


def test_runtime_native_failure_mutes_and_reports_device_fault(streams):
    p = engine._Pipeline(FakeModel(), None, CFG)
    p.armed = True
    out = p.open_output(OUT)
    out.kwargs["on_error"]("device disconnected")
    assert p.fault.is_set() and not p.armed
    assert p.stalled() == "device disconnected"


def test_audio_threads_restore_switch_interval_after_last_close(monkeypatch):
    interval = [0.005]
    monkeypatch.setattr(
        wasapi,
        "sys",
        SimpleNamespace(
            getswitchinterval=lambda: interval[0], setswitchinterval=lambda v: interval.__setitem__(0, v)
        ),
    )
    wasapi._audio_gil(True)
    wasapi._audio_gil(True)
    assert interval == [0.001]
    wasapi._audio_gil(False)
    assert interval == [0.001]
    wasapi._audio_gil(False)
    assert interval == [0.005]


@pytest.mark.parametrize("name,period", [("Output (VB-Audio Point)", 96), ("Line Out (Virtual Cable 1)", 240)])
def test_wdmks_pin_uses_its_selected_index_and_estimates_dac_time(monkeypatch, name, period):
    received = []
    def output(**kwargs):
        assert kwargs["device"] == 71 and kwargs["latency"] == period / engine.RATE
        assert "extra_settings" not in kwargs
        received.append(kwargs["callback"])
        return SimpleNamespace(latency=.003)
    monkeypatch.setattr(engine, "_sd", lambda: SimpleNamespace(OutputStream=output))
    p = engine._Pipeline(FakeModel(), None, CFG)
    pin = engine.Device(71, name, 0, 2, "Windows WDM-KS", 48000)
    observed = []
    p.open_output(pin, callback=lambda data, n, t, status: observed.append(t.outputBufferDacTime - t.currentTime))
    received[0](None, 96, SimpleNamespace(currentTime=0, outputBufferDacTime=-100), None)
    assert observed == pytest.approx([.003])
    assert p.output_backend["backend"] == "WDM-KS"


@pytest.mark.parametrize("reject_mono, expected", [(False, [1]), (True, [1, 2])])
def test_fast_fp32_monophonic_cable_keeps_the_same_pin_on_retry(monkeypatch, reject_mono, expected):
    from dataclasses import replace
    pin = engine.Device(71, "Output (VB-Audio Point)", 0, 2, "Windows WDM-KS", 48000)
    reader = engine.Device(27, "CABLE Output (VB-Audio Virtual Cable)", 1, 0, "Windows WASAPI", 48000)
    calls = []

    def output(**kwargs):
        assert kwargs["device"] == pin.index
        calls.append(kwargs["channels"])
        if reject_mono and kwargs["channels"] == 1:
            raise OSError("unsupported channel count")
        return SimpleNamespace(latency=.002)

    monkeypatch.setattr(engine, "devices", lambda: [pin, reader])
    monkeypatch.setattr(engine, "_sd", lambda: SimpleNamespace(OutputStream=output))
    cfg = replace(CFG, device="gpu", precision="fp32", chunk_ms=8, buffer_ms=0, denoise=True, low_latency_denoise=True)
    pipe = engine._Pipeline(FakeModel(), None, cfg)
    pipe.open_output(pin)
    assert calls == expected
    assert pipe.output_backend["channels"] == expected[-1]
    assert bool(pipe.output_backend.get("fallback_reason")) == reject_mono


def test_only_virtual_render_pin_is_added_to_wasapi_choices(monkeypatch):
    sd = SimpleNamespace(query_hostapis=lambda: [{"name": "Windows WDM-KS"}, {"name": "Windows WASAPI"}],
                         query_devices=lambda: [dict(hostapi=api, name=name, max_input_channels=ins,
                                                     max_output_channels=outs, default_samplerate=48000)
                                               for api, name, ins, outs in [
                                                   (0, "Headphones", 0, 2),
                                                   (0, "CABLE Output (VB-Audio Point)", 16, 0),
                                                   (0, "Output (VB-Audio Point)", 0, 16),
                                                   (1, "physical microphone", 1, 0)]])
    monkeypatch.setattr(engine, "sys", SimpleNamespace(platform="win32"))
    assert [d.index for d in engine._device_rows(sd)] == [2, 3]


def test_render_clock_keeps_valid_timestamps_and_recovers_from_virtual_clock_drift():
    # A VAC render stream's accumulated writer position advanced far beyond
    # its 528-frame buffer. It made fresh speech look hundreds of ms old.
    estimate = wasapi._render_timestamp
    now = 20.0
    assert estimate(now, now + .007, 240, 528, 48000, 0) == (now + .007, False)
    assert estimate(now, now + .100, 240, 528, 48000, .100) == (now + .100, False)
    for bad in (now + .250, now - 10, float("nan")):
        assert estimate(now, bad, 240, 528, 48000, 0) == (now + .005, True)
    assert estimate(now, now + 10, 0, 528, 48000, 0) == (now, True)
