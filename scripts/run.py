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
    import onnxruntime as ort
    import numpy as np
    from voxdesk.engine import EngineConfig, create_model, devices, gpu_available
    from voxdesk.model_store import ModelStore
    store = ModelStore(DATA, MODELS)
    result = {"python":sys.version,"ort":ort.__version__,"providers":ort.get_available_providers()}
    ref = (np.sin(np.arange(48000,dtype=np.float32)*2*np.pi*173/16000)*.06).astype(np.float32)
    from voxdesk.deepfilter import DeepFilterNet3, library
    from voxdesk.model_store import DF_FILES, DeepFilterStore
    library()  # validate the weight-free native runtime even on first install
    noise = DeepFilterStore(DATA)
    filters = {}
    for variant in DF_FILES:
        if not noise.installed(variant):
            filters[variant] = "not installed"
            continue
        with DeepFilterNet3(variant, fast_synthesis=True) as reducer:
            audio = np.concatenate((reducer.process(ref), reducer.flush()))
            if len(audio) != len(ref) or not np.isfinite(audio).all() or not audio.any():
                raise RuntimeError(f"DeepFilterNet3 streaming self-test failed ({variant})")
        filters[variant] = "ok"
    result["deepfilternet3_models"] = filters
    result["deepfilternet3_inference"] = "ok" if "ok" in filters.values() else "미실행: 선택 모델 미설치"
    # A model/ABI smoke test, not a separation-quality test.
    if store.prepare("int8"):
        vc = create_model(store.root, EngineConfig(device="cpu"))
        y = vc.isolate(np.r_[ref[:2048],ref[:2048]],sample=ref)
        assert len(y)==4096 and np.isfinite(y).all()
        result["cpu_inference"]="ok"
        fast = EngineConfig(device="cpu", precision="int8", chunk_ms=8, buffer_ms=0,
                            denoise=True, low_latency_denoise=True)
        voice = create_model(store.root, fast).stream(ref)
        fast_audio = np.concatenate((voice.push(ref[:4096]), voice.finish_file()))
        if len(fast_audio) != 4096 or not np.isfinite(fast_audio).all() or not fast_audio.any():
            raise RuntimeError("Low latency synthesis self-test failed")
        result["low_latency_synthesis"] = "ok"
    else:
        result["cpu_inference"]="미실행: VoxDesk에서 INT8 모델을 먼저 다운로드하세요."
    if gpu_available() and store.prepare("fp16"):
        try:
            vg=create_model(store.root, EngineConfig(device="gpu",precision="fp16"))
            gy=vg.isolate(ref[:4096],sample=ref)
            assert len(gy)==4096 and np.isfinite(gy).all()
            result["gpu_fp16_inference"]="ok; CPU fallback operators possible"
        except Exception as e:
            result["gpu_fp16_inference"]=str(e)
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
