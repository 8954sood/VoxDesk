"""Build the production VAC native engine plus the notices for its pinned Rust dependencies."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

if __package__:
    from . import cpu_runtime
else:
    import cpu_runtime

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "native" / "stream" / "Cargo.toml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build")
    parser.add_argument("--target-dir", type=Path, default=ROOT / "build" / "stream-target")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base = ["--manifest-path", str(MANIFEST), "--locked"]
    subprocess.run(["cargo", "build", "--release", "--target-dir", str(args.target_dir), *base], check=True)
    metadata = json.loads(subprocess.check_output(["cargo", "metadata", "--format-version", "1",
                                                   "--filter-platform", "x86_64-pc-windows-msvc", *base]))
    active = {node["id"] for node in metadata["resolve"]["nodes"]}
    with (args.out / "native-stream-licenses.txt").open("w", encoding="utf-8") as out:
        for pkg in sorted(metadata["packages"], key=lambda p: (p["name"], p["version"])):
            if pkg["id"] not in active or pkg["source"] is None:
                continue
            out.write(f"\n{pkg['name']} {pkg['version']} — {pkg['license']}\n")
            directory = Path(pkg["manifest_path"]).parent
            notices = sorted(p for p in directory.iterdir() if p.is_file() and
                             p.name.lower().startswith(("license", "licence", "copying", "copyright", "notice")))
            if not notices:
                raise ValueError(f"Missing license text for {pkg['name']}")
            for file in notices:
                out.write(file.read_text(encoding="utf-8") + "\n")
    cpu_runtime.install(args.out / "onnxruntime-cpu", ROOT / "build" / "wheels")
    shutil.copy2(args.target_dir / "release" / "voxdesk-stream.exe", args.out / "voxdesk-stream.exe")


if __name__ == "__main__":
    main()
