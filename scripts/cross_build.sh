#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/wheels
curl -fL https://www.python.org/ftp/python/3.14.10/python-3.14.10-embed-amd64.zip -o build/python-3.14.10-embed-amd64.zip
python -m pip download --only-binary=:all: --platform win_amd64 --python-version 3.14 --implementation cp -d build/wheels -r requirements-windows.txt
zig cc -target x86_64-windows-gnu -Os -municode -Wl,--subsystem,windows scripts/launcher.c -luser32 -lshell32 -o build/VoxDesk.exe
ZIG="${ZIG:-zig}" bash scripts/build_rnnoise.sh
python scripts/build_portable.py
