"""Portable/standalone entry point."""
from __future__ import annotations
import json, os, sys, traceback
os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # before any ONNX Runtime import
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if (ROOT.parent / "voxdesk").is_dir():
    sys.path.insert(0,str(ROOT.parent))
from voxdesk.settings import data_dir

DATA = data_dir()
DATA.mkdir(parents=True, exist_ok=True)
MODELS = ROOT.parent / "models"


def self_test():
    import subprocess
    import tempfile
    from dataclasses import replace
    import numpy as np
    from voxdesk import native_vac
    from voxdesk.engine import EngineConfig, _separate_samples, devices
    from voxdesk.model_store import DF_FILES, DeepFilterStore, ModelStore
    store = ModelStore(DATA, MODELS)
    noise = DeepFilterStore(DATA)
    cfg = EngineConfig(device="cpu", chunk_ms=8, buffer_ms=0, low_latency_denoise=True)
    ref = (.06*np.sin(np.arange(48000)*2*np.pi*173/16000)).astype(np.float32)
    result = {"engine":"Rust", "providers":["CPUExecutionProvider"], "deepfilternet3_models":{}}
    with tempfile.TemporaryDirectory(prefix="VoxDesk-probe-") as tmp:
        for variant in (None, *DF_FILES):
            if variant and not noise.installed(variant):
                result["deepfilternet3_models"][variant] = "not installed"
                continue
            config = replace(cfg, denoise=bool(variant), noise_model=variant or "standard")
            args = native_vac.model_config(Path(tmp), store.root, ref, config)
            with native_vac.spawn(Path(tmp), args, arguments=["--probe"],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
                try:
                    output, error = proc.communicate(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    raise
                if proc.returncode:
                    raise RuntimeError(error)
            if not variant and json.loads(output)["directml"]:
                result["providers"].append("DmlExecutionProvider")
            if variant:
                result["deepfilternet3_models"][variant] = "ok"
    for key, precision, device in (("cpu_inference","int8","cpu"),("gpu_fp16_inference","fp16","gpu")):
        if not store.prepare(precision, online=False):
            result[key] = "not installed"
            continue
        config = replace(cfg, precision=precision, device=device)
        _, voice = _separate_samples(ref[:4097], ref, store.root, config, output_rate=48000)
        if not np.isfinite(voice).all() or not voice.any():
            raise RuntimeError("Rust VoxLock self-test failed")
        result[key] = "ok"
    try:
        result["devices"] = [vars(d) for d in devices()]
    except Exception as e:
        result["device_probe_error"]=str(e)
    (DATA/"diagnostics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")


def main():
    from PySide6.QtCore import QLockFile
    lock = QLockFile(str(DATA / 'app.lock'))
    if not lock.tryLock(0):
        if "--tray" not in sys.argv and sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, "VoxDesk가 이미 실행 중입니다. 시스템 트레이를 확인해 주세요.", "VoxDesk", 0x40)
        return 0
    try:
        from voxdesk.engine import clean_abandoned_sessions
        clean_abandoned_sessions(DATA / "live-sessions")
        if "--self-test" in sys.argv:
            self_test()
            return 0
        from voxdesk.ui import run
        return run(argv=sys.argv[1:],model_dir=MODELS)
    finally:
        lock.unlock()


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        (DATA / "startup-error.log").write_text(traceback.format_exc(),encoding="utf-8")
        if sys.platform == "win32" and "--self-test" not in sys.argv:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None,
                f"VoxDesk를 시작하지 못했습니다. 로그: {DATA / 'startup-error.log'}", "VoxDesk", 0x10)
        else:
            traceback.print_exc()
        code = 1
    raise SystemExit(code)
