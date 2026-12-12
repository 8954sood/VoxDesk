"""Run the Rust engine against the local VAC Line 1 endpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import sys
import subprocess
import tempfile

from . import vac
from .dsp import fir_coefficients
from .model_store import DF_FILES, DeepFilterStore, ModelStore, PRECISIONS
from .profiles import ProfileStore
from .settings import Settings, data_dir
import numpy as np
import importlib.util


def runtime_dir():
    bundled = Path(__file__).resolve().parent / "onnxruntime"
    if bundled.is_dir():
        return bundled
    # Development installs use the native libraries from the DirectML wheel.
    spec = importlib.util.find_spec("onnxruntime")
    if spec and spec.origin:
        return Path(spec.origin).parent / "capi"
    return bundled


def model_config(directory, model_dir, reference, config):
    config.checked()
    path = directory / "enrollment.f32"
    np.asarray(reference, dtype="<f4").tofile(path)
    df = DeepFilterStore(data_dir())
    if config.denoise and not df.prepare(config.noise_model, online=False):
        raise ValueError("선택한 DeepFilterNet3 모델을 먼저 설치해 주세요.")
    enroll, chunk = PRECISIONS[config.precision]
    window = (0.5 - 0.5 * np.cos(2*np.pi*np.arange(512)/512)).astype(np.float32)**2
    result = dict(ort_library=str(runtime_dir() / "onnxruntime.dll"),
                df_library=str(Path(__file__).with_name("vox_df3.dll")),
                weights=str(df.root / DF_FILES[config.noise_model]),
                enroll=str(Path(model_dir) / (enroll+".onnx")), chunk=str(Path(model_dir) / (chunk+".onnx")),
                reference=str(path), gpu=config.device == "gpu", threads=config.threads,
                fir=fir_coefficients(config.clarity).tolist(), win=window.tolist(),
                input_gain=10**(config.input_gain_db/20), output_gain=10**(config.output_gain_db/20),
                denoise=config.denoise, advance=config.synthesis_advance, prewarm=config.prewarm,
                df_delay=480 if config.noise_model == "low_latency" else 1440,
                df_advance=264 if config.use_low_latency_denoise and config.noise_model=="low_latency" else 0,
                result=str(directory / "result.bin"))
    if config.native48:
        from .native48 import files
        if np.shape(reference) != (144000,) or not np.isfinite(reference).all():
            raise ValueError("48 kHz 등록 음성은 모노 3초여야 합니다.")
        enroll_path, chunk_path = files(Path(model_dir).parent.parent, config.precision)
        cpu = Path(__file__).with_name("fast-cpu") / "onnxruntime-cpu" / "onnxruntime.dll"
        if cpu.is_file():
            result["ort_library"] = str(cpu)
        result.update(native48=True, clarity=config.clarity, enroll=enroll_path, chunk=chunk_path)
    return result


def live_settings(rows, mic, out, period, samples):
    import sounddevice
    from .engine import VIRTUAL_DEVICE
    if not mic.inputs or "WASAPI" not in mic.api or VIRTUAL_DEVICE.search(mic.name):
        raise ValueError("물리 WASAPI 마이크를 선택해 주세요.")
    if not vac.is_render(out) or not vac.endpoints(rows)[1]:
        raise ValueError("VAC Line 1 출력과 녹음 장치를 확인해 주세요.")
    if not vac.is_ks_render(out):
        pins = [dev for dev in rows.values() if vac.is_ks_render(dev)]
        if len(pins) != 1:
            raise ValueError("VAC Line 1 WDM-KS 출력을 선택해 주세요.")
        out = pins[0]
    return dict(microphone=mic.name, microphone_id=mic.endpoint_id, output=out.name, portaudio=str(sounddevice._libname),
                period=period, samples=samples)


def configuration(directory, rows, microphone, output, reference, mode, clarity, period, seconds):
    from . import engine
    precision = "int8" if mode == "cpu" else "fp16"
    store = ModelStore(data_dir())
    if not store.prepare(precision, online=False):
        raise ValueError(f"Install VoxLock {precision} first.")
    if reference is None:
        profiles = ProfileStore(data_dir() / "profiles")
        key = Settings.load(data_dir() / "settings.json").profile
        reference = profiles.path(key, profiles.selected_take(key).key)
    settings = engine.EngineConfig(device=mode, precision=precision, threads=2 if mode=="cpu" else 1,
                                   chunk_ms=8, buffer_ms=0, clarity=clarity, denoise=True,
                                   low_latency_denoise=True, noise_model="low_latency")
    cfg = model_config(directory, store.root, engine.prepare_reference([reference]), settings)
    cfg["live"] = live_settings(rows, rows[microphone], rows[output], period, seconds * 48000)
    cfg["result"] = str(directory / "stats.json")
    return cfg


def _use_fast_cpu_runtime(cfg):
    live = cfg.get("live")
    return bool(not cfg.get("native48") and live and live.get("chunk_ms") == 8 and live.get("buffer_ms") == 10
                and live.get("period") == 240 and not live.get("fixed_buffer", False)
                and cfg["threads"] == 3 and not cfg["gpu"]
                and Path(cfg["chunk"]).name == "chunk_int8.onnx" and cfg["denoise"]
                and cfg["df_delay"] == 480 and cfg["df_advance"] == 264)


def spawn(directory, cfg, executable=None, arguments=(), **pipes):
    libraries = Path(cfg["ort_library"]).parent if cfg.get("native48") else runtime_dir()
    if executable is None and _use_fast_cpu_runtime(cfg):
        bundle = Path(__file__).with_name("fast-cpu")
        executable = bundle / "voxdesk-stream.exe"
        libraries = bundle / "onnxruntime-cpu"
        cfg = dict(cfg, df_library=str(bundle / "vox_df3.dll"),
                   cpu_ort_library=str(libraries / "onnxruntime.dll"))
    config_file = directory / "stream.json"
    config_file.write_text(json.dumps(cfg), encoding="utf-8")
    exe = executable or Path(__file__).with_name("voxdesk-stream.exe")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(libraries), str(Path(sys.executable).parent), env.get("PATH", "")))
    return subprocess.Popen([str(exe), str(config_file), *arguments], text=True, encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), env=env, **pipes)


def run(directory, cfg, executable=None):
    with spawn(directory, cfg, executable, stderr=subprocess.PIPE) as proc:
        try:
            _, error = proc.communicate(timeout=60 + cfg["live"]["samples"]/48000)
            if proc.returncode:
                raise RuntimeError(f"Rust VAC stream failed ({proc.returncode}): {error.strip()}")
            if error:
                print(error, file=sys.stderr, end="")
        finally:
            if proc.poll() is None:
                proc.kill()
    return json.loads(Path(cfg["result"]).read_text(encoding="utf-8"))


def main():
    from . import engine
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--microphone", type=int)
    parser.add_argument("--output", type=int)
    parser.add_argument("--reference", type=Path, help="Local registration WAV, defaults to the active profile.")
    parser.add_argument("--engine", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--clarity", action="store_true")
    parser.add_argument("--seconds", type=int, default=60)
    args = parser.parse_args()
    rows = {d.index: d for d in engine.devices()}
    if args.list:
        _, readers = vac.endpoints(rows)
        for d in rows.values():
            if vac.is_ks_render(d):
                role = "--output"
            elif d.index in readers:
                role = "--reader"
            elif d.inputs and "WASAPI" in d.api and not engine.VIRTUAL_DEVICE.search(d.name):
                role = "--microphone"
            else:
                continue
            print(role, d.index, d.api, d.name)
        return
    if args.microphone not in rows or args.output not in rows or not 1 <= args.seconds <= 3600:
        parser.error("Choose --microphone and --output from --list and a duration of 1–3600 seconds.")
    with tempfile.TemporaryDirectory(prefix="VoxDesk-VAC-") as tmp:
        directory = Path(tmp)
        cfg = configuration(directory, rows, args.microphone, args.output, args.reference,
                            args.engine, args.clarity, 240, args.seconds)
        print(json.dumps(run(directory, cfg), ensure_ascii=False))


if __name__ == "__main__":
    main()
