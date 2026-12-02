#!/usr/bin/env python3
"""Assemble a VoxLock-weight-free Windows x64 portable from pinned wheels."""
from __future__ import annotations
import argparse, hashlib, platform, shutil, subprocess, sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
CPYTHON="3.14.10"
WHEEL_PINS={
    "numpy":"2.3.5", "onnxruntime_directml":"1.24.4", "pyside6_essentials":"6.12.0",
    "shiboken6":"6.12.0", "sounddevice":"0.5.6", "soundfile":"0.14.0",
    "soxr":"1.1.0","cffi":"2.1.1","flatbuffers":"25.12.19","mpmath":"1.3.0",
    "packaging":"26.4","protobuf":"7.36.2","pycparser":"3.12","sympy":"1.14.0","typing_extensions":"4.16.0",
}
def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def explode(path,dest):
    with ZipFile(path) as z:
        for name in z.namelist():
            addr=Path(name)
            if addr.is_absolute() or ".." in addr.parts or "\\" in name:
                raise ValueError(f"Unsafe zip member {name}")
        z.extractall(dest)
def verify_pe(path, subsystem=2):
    with path.open("rb") as f:
        assert f.read(2)==b"MZ",path
        f.seek(0x3c)
        off=int.from_bytes(f.read(4),"little")
        f.seek(off)
        assert f.read(4)==b"PE\0\0",path
        assert int.from_bytes(f.read(2),"little")==0x8664,path
        if subsystem is not None:
            f.seek(off+24+68)
            assert int.from_bytes(f.read(2),"little")==subsystem,path
def finalize_portable(stage, dest):
    manifest=stage/"SHA256SUMS.txt"
    manifest.write_text("".join(f"{digest(f)}  {f.relative_to(stage).as_posix()}\n"
                                for f in sorted(stage.rglob("*")) if f.is_file() and f != manifest),
                        encoding="utf-8")
    with ZipFile(dest,"w",compression=ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file(): z.write(f,f.relative_to(stage.parent).as_posix())
    with ZipFile(dest) as z:
        assert not any(x.lower().endswith(".onnx") or x.startswith("VoxDesk/models/") for x in z.namelist())
        if any(Path(x).name.startswith("DeepFilterNet3") and x.endswith(".tar.gz") for x in z.namelist()):
            raise RuntimeError("Optional DeepFilterNet3 weights in portable archive")
        if "VoxDesk/VoxDesk-Uninstall.exe" not in z.namelist():
            raise RuntimeError("Missing portable uninstaller")
        if any("/site-packages/onnxruntime/" in name for name in z.namelist()):
            raise RuntimeError("Unexpected Python inference runtime in portable")
        err=z.testzip()
        if err:raise RuntimeError(f"Archive CRC failed for {err}")

def install_ort_dlls(site, app):
    ort = site / "onnxruntime"
    native_ort = app / "voxdesk" / "onnxruntime"
    native_ort.mkdir()
    for dll in (ort / "capi").glob("*.dll"):
        shutil.copy2(dll, native_ort)
    for notice in ("LICENSE", "ThirdPartyNotices.txt", "Privacy.md"):
        if (ort / notice).is_file():
            shutil.copy2(ort / notice, native_ort)
    shutil.rmtree(ort)


def add_native_stream(stage, build):
    native = build / "voxdesk-stream.exe"
    verify_pe(native, subsystem=3)
    shutil.copy2(native, stage / "app" / "voxdesk" / native.name)
    shutil.copy2(build / "native-stream-licenses.txt", stage / "licenses")
    fast = build / "fast-cpu"
    for component in ("voxdesk-stream.exe", "vox_df3.dll", "onnxruntime-cpu/onnxruntime.dll",
                      "onnxruntime-cpu/onnxruntime_providers_shared.dll"):
        verify_pe(fast / component, subsystem=3 if component.endswith(".exe") else None)
    shutil.copytree(fast, stage / "app" / "voxdesk" / "fast-cpu")
    shutil.copy2(ROOT / "scripts" / "measure_native_vac.py", stage / "app")


def add_uninstaller(stage, uninstaller):
    verify_pe(uninstaller)
    shutil.copy2(uninstaller, stage/"VoxDesk-Uninstall.exe")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path,default=ROOT/"build")
    p.add_argument("--output",type=Path,default=ROOT/"dist")
    p.add_argument("--launcher",type=Path)
    p.add_argument("--uninstaller",type=Path)
    args=p.parse_args()
    build=args.inputs.resolve()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    stage=out/"VoxDesk"
    if stage.exists():
        shutil.rmtree(stage)  # exactly the program-owned staging folder
    stage.mkdir()
    runtime=stage/"runtime"; site=runtime/"Lib"/"site-packages"
    site.mkdir(parents=True)
    embed=build/f"python-{CPYTHON}-embed-amd64.zip"
    explode(embed,runtime)
    (runtime/"python314._pth").write_text("python314.zip\n.\nLib/site-packages\n..\\app\n",encoding="ascii")
    wh={path.name.lower().split("-")[0]:path for path in sorted((build/"wheels").glob("*.whl"))}
    for name, ver in WHEEL_PINS.items():
        w=wh.get(name)
        if w is None or w.name.split("-")[1]!=ver or not w.name.endswith(("win_amd64.whl","-any.whl")):
            raise RuntimeError(f"Expected Windows wheel {name}=={ver}, found {w}")
        explode(w,site)
    # Skip ORT demonstration graphs; no ONNX file ships in the app archive.
    examples = site / "onnxruntime" / "datasets"
    if examples.is_dir():
        shutil.rmtree(examples)
    # A reliable search location for ORT's dependent Microsoft C++ runtime.
    for dll in (site/"PySide6").glob("msvcp140*.dll"):
        shutil.copy2(dll,runtime/dll.name)
    shutil.copy2(site/"PySide6"/"concrt140.dll",runtime)
    required=[
      "PySide6/plugins/platforms/qwindows.dll","PySide6/QtWidgets.pyd","shiboken6/__init__.py",
      "onnxruntime/capi/DirectML.dll","onnxruntime/capi/onnxruntime.dll",
      "_sounddevice_data/portaudio-binaries/libportaudio64bit.dll",
    ]
    for f in required:
        if not (site/f).is_file():raise RuntimeError(f"Missing bundled component: {f}")
    app=stage/"app"; app.mkdir()
    shutil.copytree(ROOT/"voxdesk",app/"voxdesk",ignore=shutil.ignore_patterns("__pycache__","*.pyc","*.so","*.dylib","*.dll","*.exe","fast-cpu"))
    shutil.copy2(ROOT/"scripts"/"run.py",app/"run.py")
    install_ort_dlls(site, app)
    shutil.copy2(build/"vox_df3.dll",app/"voxdesk"/"vox_df3.dll")
    shutil.copytree(ROOT/"licenses",stage/"licenses",ignore=shutil.ignore_patterns("models.lock.zip"))
    add_native_stream(stage, build)
    shutil.copy2(ROOT/"README.ko.md",stage/"README.ko.md")
    (stage/"Diagnostics.cmd").write_bytes(b'@echo off\r\nstart "" /wait "%~dp0VoxDesk.exe" --self-test\r\nif errorlevel 1 ( type "%LOCALAPPDATA%\\VoxDesk\\startup-error.log" ) else ( type "%LOCALAPPDATA%\\VoxDesk\\diagnostics.json" )\r\npause\r\n')
    launcher=args.launcher or build/"VoxDesk.exe"
    verify_pe(launcher)
    shutil.copy2(launcher,stage/"VoxDesk.exe")
    helper = build / "VoxDesk-VAC-Setup.exe"
    verify_pe(helper)
    shutil.copy2(helper, stage / helper.name)
    add_uninstaller(stage,args.uninstaller or build/"VoxDesk-Uninstall.exe")
    packages=["CPython "+CPYTHON+" "+digest(embed)]
    packages += [wh[k].name+" "+digest(wh[k]) for k in WHEEL_PINS]
    (stage/"licenses"/"dependencies.txt").write_text("\n".join(packages)+"\n",encoding="utf-8")
    version=next(line.split('"')[1] for line in (ROOT/"voxdesk"/"__init__.py").read_text().splitlines()
                 if line.startswith("__version__ = "))
    dest=out/f"VoxDesk-{version}-Windows-x64-Portable.zip"
    finalize_portable(stage,dest)
    print(f"{dest.name} {dest.stat().st_size} bytes sha256={digest(dest)}")
if __name__=="__main__":main()
