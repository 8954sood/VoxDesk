"""Run the experimental Rust Fast engine against the local VAC Line 1 endpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from . import engine, vac
from .dsp import Resample3
from .model_store import DF_FILES, DeepFilterStore, ModelStore, PRECISIONS
from .profiles import ProfileStore
from .settings import Settings, data_dir
from .voxlock_core import WIN2


def configuration(directory, rows, microphone, output, reference, mode, clarity, period, seconds):
    import onnxruntime
    import sounddevice

    mic, out = rows[microphone], rows[output]
    if not mic.inputs or "WASAPI" not in mic.api or engine.VIRTUAL_DEVICE.search(mic.name):
        raise ValueError("Select a physical WASAPI microphone.")
    if not vac.is_ks_render(out) or not vac.endpoints(rows)[1]:
        raise ValueError("Select VAC Line 1 WDM-KS with its WASAPI recording endpoint enabled.")
    store, noise = ModelStore(data_dir()), DeepFilterStore(data_dir())
    precision = "int8" if mode == "cpu" else "fp16"
    if not store.prepare(precision, online=False) or not noise.prepare("low_latency", online=False):
        raise ValueError(f"Install VoxLock {precision} and DeepFilterNet3 low latency in VoxDesk first.")
    if reference is None:
        profiles = ProfileStore(data_dir() / "profiles")
        key = Settings.load(data_dir() / "settings.json").profile
        reference = profiles.path(key, profiles.selected_take(key).key)
    reference_file = directory / "enrollment.f32"
    engine.prepare_reference([reference]).tofile(reference_file)
    enroll, chunk = PRECISIONS[precision]
    return dict(
        ort_library=str(Path(onnxruntime.__file__).parent / "capi" / "onnxruntime.dll"),
        df_library=str(Path(__file__).with_name("vox_df3.dll")), weights=str(noise.root / DF_FILES["low_latency"]),
        chunk=str(store.root / (chunk + ".onnx")), enroll=str(store.root / (enroll + ".onnx")),
        reference=str(reference_file), gpu=mode == "gpu", threads=2 if mode == "cpu" else 1,
        fir=Resample3(True, clarity=clarity).fir.tolist(), win=WIN2.tolist(), input_gain=1., output_gain=1.,
        live=dict(microphone=mic.name, output=out.name, portaudio=str(sounddevice._libname),
                  samples=seconds * 48000, period=period),
        result=str(directory / "stats.json"),
    )


def run(directory, cfg, executable=None):
    config_file = directory / "stream.json"
    config_file.write_text(json.dumps(cfg), encoding="utf-8")
    exe = executable or Path(__file__).with_name("voxdesk-stream.exe")
    subprocess.run([str(exe), str(config_file)], check=True, timeout=60 + cfg["live"]["samples"] / 48000)
    return json.loads(Path(cfg["result"]).read_text(encoding="utf-8"))


def main():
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
