import os
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from voxdesk import engine, native_vac


def test_finite_vac_probe_preserves_native_queue_error(tmp_path, monkeypatch):
    import subprocess
    import sys

    def failing_stream(directory, cfg, executable, **pipes):
        return subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.exit('post_df3 input queue full at sample 9600')"],
            text=True, **pipes,
        )

    monkeypatch.setattr(native_vac, "spawn", failing_stream)
    with pytest.raises(RuntimeError, match="post_df3 input queue full at sample 9600"):
        native_vac.run(tmp_path, {"live": {"samples": 480}})


def test_vac_alias_resolves_only_to_its_render_pin():
    mic = engine.Device(1, "USB Mic", 1, 0, "Windows WASAPI", 48000)
    line = engine.Device(2, "Line 1 (Virtual Audio Cable)", 0, 2, "Windows WASAPI", 48000)
    reader = replace(line, index=3, inputs=2, outputs=0)
    ks = engine.Device(4, "Line Out (Virtual Cable 1)", 0, 2, "Windows WDM-KS", 48000)
    rows = {d.index:d for d in (mic,line,reader,ks)}
    assert native_vac.live_settings(rows, mic, line, 240, 0)["output"] == ks.name
    with pytest.raises(ValueError):
        native_vac.live_settings(rows, mic, replace(line,name="Other Virtual Output"),240,0)
    with pytest.raises(ValueError):
        native_vac.live_settings(rows, reader, ks, 240,0)
    with pytest.raises(ValueError):
        native_vac.live_settings({**rows,5:replace(ks,index=5)},mic,line,240,0)


@pytest.mark.parametrize("variant,advance,df_advance", [("low_latency",312,264),("standard",288,0)])
def test_native_fast_config_retains_profile_choices(monkeypatch,tmp_path,variant,advance,df_advance):
    monkeypatch.setattr(native_vac.DeepFilterStore,"prepare",lambda *a,**k:True)
    config = engine.EngineConfig(precision="fp16",device="gpu",threads=1,chunk_ms=8,buffer_ms=0,
                                 noise_model=variant,denoise=True,low_latency_denoise=True,output_gain_db=-6)
    c = native_vac.model_config(tmp_path,tmp_path,np.zeros(48000,"f"),config)
    assert c["gpu"] and c["advance"] == advance and c["df_advance"] == df_advance
    assert c["chunk"].endswith("chunk_fp16.onnx")
    assert c["output_gain"] == pytest.approx(10**(-6/20))
    assert all(replace(config, buffer_ms=ms).synthesis_advance == advance for ms in (5, 8, 10))
    assert replace(config, denoise=False).synthesis_advance == 0


@pytest.mark.skipif(not os.environ.get("VOXDESK_TEST_MODELS"),reason="local models required")
@pytest.mark.parametrize("size,denoise,prewarm", [(1,False,False),(3907,True,False),(23217,False,True)])
def test_native_file_keeps_partial_frames_silence_and_tail(size,denoise,prewarm):
    models=Path(os.environ["VOXDESK_TEST_MODELS"])
    rng=np.random.default_rng(477)
    ref=rng.normal(0,.07,48000).astype("f")
    cfg=engine.EngineConfig(device="cpu",prewarm=prewarm,denoise=denoise)
    quiet=np.zeros(size,"f")
    _, silence=engine._separate_samples(quiet,ref,models,cfg,output_rate=48000)
    assert len(silence)==size and np.max(np.abs(silence)) < 1e-4
    if size > 1:
        raw=rng.normal(0,.09,size).astype("f")
        source,voice=engine._separate_samples(raw,ref,models,cfg,output_rate=48000)
        assert source is raw and voice.shape==raw.shape and np.isfinite(voice).all()
        assert np.any(voice) and not np.array_equal(voice,raw)


def test_native_driver_failure_retries_only_in_rust_and_closes_private_session(tmp_path, monkeypatch):
    import subprocess
    import sys
    calls = []
    folders = []
    mic = engine.Device(1, "USB Mic", 1, 0, "Windows WASAPI", 48000)
    out = engine.Device(2, "Line Out (Virtual Cable 1)", 0, 2, "Windows WDM-KS", 48000)
    reader = engine.Device(3, "Line 1 (Virtual Audio Cable)", 1, 0, "Windows WASAPI", 48000)
    monkeypatch.setattr(engine, "devices", lambda:[mic,out,reader])
    monkeypatch.setattr(engine, "prepare_reference", lambda paths: np.zeros(48000, "f"))

    def fake_spawn(directory, cfg, **pipes):
        calls.append(cfg["gpu"])
        folders.append(directory)
        if cfg["gpu"]:
            script = 'import sys; print("provider removed", file=sys.stderr); sys.exit(22)'
        else:
            script = """import sys;print('{"state":"running","provider":"CPUExecutionProvider"}');sys.stdin.read()"""
        return subprocess.Popen([sys.executable, "-u", "-c", script], text=True, **pipes)

    monkeypatch.setattr(native_vac, "spawn", fake_spawn)
    live = engine.LiveEngine(tmp_path)
    try:
        live.start(1, 2, [], engine.EngineConfig(device="gpu"))
        assert calls == [True, False]
        status = live.status()
        assert status["provider"] == "CPUExecutionProvider" and "provider removed" in status["notice"]
    finally:
        live.stop()
    assert live.status()["state"] == "stopped"
    assert not folders[-1].exists()


@pytest.mark.skipif(not os.environ.get("VOXDESK_TEST_MODELS"), reason="local models required")
def test_short_file_reflection_on_this_cpu():
    # This input fits in one centered analysis frame. Evaluate its reflected
    # samples and single-hop synthesis independently of the Rust bindings.
    import onnxruntime as ort
    from voxdesk.dsp import fir_coefficients

    models = Path(os.environ["VOXDESK_TEST_MODELS"])
    ref = (.12 * np.sin(np.arange(48000) * 2*np.pi*191/16000)).astype("f")
    t = np.arange(191) / 48000
    signal = (.13*np.sin(2*np.pi*191*t) + .02*np.sin(2*np.pi*621*t)).astype("f")
    config = engine.EngineConfig()
    fir = fir_coefficients(config.clarity)
    down = np.convolve(signal, fir)[::3]
    frame = np.pad(down, (256, 256), mode="reflect")[:512]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = config.threads
    opts.inter_op_num_threads = 1
    args = dict(sess_options=opts, providers=["CPUExecutionProvider"])
    enroll = ort.InferenceSession(str(models / "enroll.onnx"), **args)
    features = enroll.run(None, {"enroll": ref[None, :]})
    opts.add_free_dimension_override_by_name("S", 512)
    chunk = ort.InferenceSession(str(models / "chunk_int8.onnx"), **args)
    zeros = np.zeros((6, 32, 256), dtype="f")
    feed = dict(zip(("enroll_n", "k", "v"), features), wav=frame[None, :], h=zeros, c=zeros)
    result = chunk.run(["frames"], feed)[0].ravel()
    # The first 128 samples are withheld at startup. Flush the single-window
    # tail, normalize its envelope, then trim both resamplers' group delay.
    window = (.5 - .5*np.cos(2*np.pi*np.arange(128, 512)/512))**2
    up = np.zeros(3 * len(window), dtype="f")
    up[::3] = -1.5 * result[128:] / np.where(window > 1e-11, window, 1.)
    delay = len(fir) - 1
    expected = np.convolve(up, fir)[delay:delay + len(signal)]
    _, actual = engine._separate_samples(signal, ref, models, config, output_rate=48000)
    np.testing.assert_allclose(actual, expected, atol=.0005, rtol=0)


@pytest.mark.skipif(not os.environ.get("VOXDESK_TEST_MODELS"), reason="local models required")
def test_prewarmed_file_enrollment_alignment():
    # Sampled from the pre-migration engine on the pinned INT8 model.
    ref = (.12 * np.sin(np.arange(48000) * 2*np.pi*191/16000)).astype("f")
    t = np.arange(6981) / 48000
    signal = (.13*np.sin(2*np.pi*191*t) + .02*np.sin(2*np.pi*621*t)).astype("f")
    _, voice = engine._separate_samples(signal, ref, Path(os.environ["VOXDESK_TEST_MODELS"]),
                                        engine.PRESETS["strong"], output_rate=48000)
    expected = [.000088,.005991,.032863,-.036977,.026143,-.034232,
                .040332,-.031877,.028989,-.031666,.041854,-.049761]
    np.testing.assert_allclose(voice[np.linspace(0,len(signal)-1,12,dtype=int)], expected, atol=.004, rtol=0)


@pytest.mark.parametrize("stage,code", [("capture",20), ("denoise",23), ("model",22), ("output",21)])
def test_watchdog_identifies_one_stalled_stage(monkeypatch, stage, code):
    from types import SimpleNamespace
    from unittest.mock import Mock
    live = engine.LiveEngine(None)
    cancel = Mock()
    cancel.wait.side_effect = [False, True]
    process = Mock()
    process.poll.return_value = None
    session = SimpleNamespace(cancel=cancel, proc=process, deadline=110, running_since=80, initializing=None, last_progress=100,
                              progress={k:(480, 90 if k == stage else 100, 100)
                                        for k in ("capture","denoise","model","output")})
    monkeypatch.setattr(engine.time, "monotonic", lambda:100)
    live._watchdog(session, live.serial)
    process.kill.assert_called_once()
    assert session.fault == code and stage in session.failure


def test_cancelled_recording_cannot_finish_next_recording():
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock
    live = engine.LiveEngine(None)
    session = SimpleNamespace(test_event=threading.Event(), send=Mock())
    live.session = session
    live.state = {"state":"running"}
    first = live.begin_test(1)
    live.cancel_test(first)
    second = live.begin_test(1)
    with pytest.raises(RuntimeError):
        live.end_test(first)
    assert first != second
    assert session.send.call_args.args == (f"record {second} 1",)


def run_model_regression(tmp_path, cfg, test, config_variable, *, live=None):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    reference = (.12 * np.sin(np.arange(48000)*.075)).astype("f")
    config = native_vac.model_config(tmp_path, Path(os.environ["VOXDESK_TEST_MODELS"]), reference, cfg)
    if live is not None:
        config["live"] = live
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    subprocess.run(["cargo", "test", "--locked", "--manifest-path", str(root/"native/stream/Cargo.toml"),
                    "--bin", "voxdesk-stream", "model::tests::" + test, "--", "--ignored", "--exact"],
                   check=True, env={**os.environ, config_variable: str(path),
                                    "PATH": os.pathsep.join((str(native_vac.runtime_dir()),
                                                            str(Path(sys.executable).parent), os.environ["PATH"]))})


@pytest.mark.skipif(not os.environ.get("VOXDESK_TEST_MODELS"), reason="local native models required")
def test_real_df3_and_voxlock_reset_after_gap(tmp_path):
    cfg = engine.EngineConfig(device="cpu", precision="int8", denoise=True,
                              chunk_ms=8, low_latency_denoise=True)
    run_model_regression(tmp_path, cfg, "reset_matches_a_fresh_model", "VOXDESK_RESET_CONFIG")


@pytest.mark.skipif(not os.environ.get("VOXDESK_TEST_MODELS") or os.environ.get("VOXDESK_TEST_DIRECTML") != "1",
                    reason="requires a DirectML device and local FP16/DF3 models")
@pytest.mark.parametrize("regression", [
    "directml_short_window_publishes_before_the_capture_boundary",
    "paired_hops_preserve_scalar_audio_across_queue_transitions",
])
def test_directml_zero_buffer_hop_boundary(tmp_path, regression):
    cfg = engine.EngineConfig(device="gpu", precision="fp16", threads=1, denoise=True, clarity=False,
                              chunk_ms=8, buffer_ms=0, low_latency_denoise=True, noise_model="low_latency")
    live = dict(microphone="", output="", portaudio="", period=240, chunk_ms=8,
                buffer_ms=0, samples=0, managed=True)
    run_model_regression(tmp_path, cfg, regression,
                         "VOXDESK_DIRECTML_TEST_CONFIG", live=live)


@pytest.mark.parametrize("config,live,selected", [
    ({}, {}, True),
    ({"threads": 2}, {}, False), ({}, {"buffer_ms": 0}, False),
    ({}, {"buffer_ms": 5}, False), ({}, {"fixed_buffer": True}, False),
    ({"gpu": True}, {}, False), ({"chunk": "chunk_fp16.onnx"}, {}, False),
    ({"denoise": False}, {}, False), ({"df_advance": 0}, {}, False),
    ({}, {"chunk_ms": 16}, False), ({}, {"period": 480}, False),
    ({}, None, False),
])
def test_fast_cpu_runtime_selection(config, live, selected, tmp_path, monkeypatch):
    import json
    cfg = dict(threads=3, gpu=False, chunk="chunk_int8.onnx", denoise=True,
               df_library="original.dll", df_delay=480, df_advance=264)
    cfg.update(config)
    if live is not None:
        cfg["live"] = dict(chunk_ms=8, buffer_ms=10, period=240)
        cfg["live"].update(live)

    monkeypatch.setattr(native_vac.subprocess, "Popen", lambda argv, **kwargs: argv)
    argv = native_vac.spawn(tmp_path, cfg)
    stored = json.loads((tmp_path / "stream.json").read_text(encoding="utf-8"))
    parent = Path(native_vac.__file__).parent
    bundle = parent / "fast-cpu"
    assert Path(argv[0]) == (bundle if selected else parent) / "voxdesk-stream.exe"
    assert cfg["df_library"] == "original.dll"
    if selected:
        assert Path(stored["df_library"]) == bundle / "vox_df3.dll"
        assert Path(stored["cpu_ort_library"]) == bundle / "onnxruntime-cpu/onnxruntime.dll"
    else:
        assert stored == cfg
