"""Build the pinned DeepFilterNet3 streaming library for the current host."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REV = "978576aa8400552a4ce9730838c635aa30db5e61"
SHA = "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"


def main():
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        src = Path(tmp) / "DeepFilterNet"
        subprocess.run(["git", "clone", "--quiet", "--depth=1", "--branch", "v0.5.6",
                        "https://github.com/Rikorose/DeepFilterNet.git", str(src)], check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=src, text=True).strip()
        model = src / "models/DeepFilterNet3_onnx.tar.gz"
        if head != REV or hashlib.sha256(model.read_bytes()).hexdigest() != SHA:
            raise RuntimeError("Unexpected DeepFilterNet source or model")
        native = ROOT / "native/deepfilter"
        subprocess.run(["git", "apply", "--unidiff-zero", "--ignore-space-change", str(native / "time.patch")], cwd=src, check=True)
        subprocess.run(["git", "apply", "--ignore-space-change", str(native / "external-model.patch")], cwd=src, check=True)
        subprocess.run(["git", "apply", "--unidiff-zero", "--ignore-space-change", str(native / "short-synthesis.patch")], cwd=src, check=True)
        subprocess.run(["git", "apply", "--unidiff-zero", "--ignore-space-change", str(native / "stream-buffers.patch")], cwd=src, check=True)
        shutil.copyfile(native / "capi.rs", src / "libDF/src/capi.rs")
        target = build / "deepfilter-target"
        subprocess.run(["cargo", "rustc", "--locked", "--target-dir", str(target), "-p", "deep_filter",
                        "--release", "--no-default-features", "--features", "capi", "--lib",
                        "--crate-type", "cdylib"], cwd=src, check=True)
        filename = {"win32": "df.dll", "linux": "libdf.so", "darwin": "libdf.dylib"}[sys.platform]
        output = ROOT / "voxdesk" / ("vox_df3" + Path(filename).suffix)
        compiled = target / "release" / filename
        binary = compiled.read_bytes()
        if any(weights.read_bytes() in binary for weights in (src / "models").glob("DeepFilterNet3*onnx.tar.gz")):
            raise RuntimeError("DeepFilterNet weights embedded in the native runtime")
        shutil.copyfile(compiled, output)
        print(output)


if __name__ == "__main__":
    main()
