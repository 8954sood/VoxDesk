#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
zig_bin="${ZIG:-zig}"
"$zig_bin" rc /I . /FO build/VoxDesk.res scripts/launcher.rc
"$zig_bin" cc -target x86_64-windows-gnu -Os -municode -Wl,--subsystem,windows \
    scripts/launcher.c build/VoxDesk.res -luser32 -lshell32 -o build/VoxDesk.exe
"$zig_bin" cc -target x86_64-windows-gnu -Os -municode -Wl,--subsystem,windows \
    scripts/uninstall.c build/VoxDesk.res -luser32 -lshell32 -ladvapi32 -o build/VoxDesk-Uninstall.exe
"$zig_bin" cc -target x86_64-windows-gnu -Os -municode -Wl,--subsystem,windows \
    scripts/vac_driver.c build/VoxDesk.res -lsetupapi -lnewdev -lshell32 -lole32 -lcrypt32 -ladvapi32 -o build/VoxDesk-VAC-Setup.exe
