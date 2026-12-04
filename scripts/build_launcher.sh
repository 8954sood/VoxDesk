#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
zig_bin="${ZIG:-zig}"
version="$(python -c 'from voxdesk import __version__; print(__version__)')"
core="${version%%-*}"
printf '#define VOXDESK_VERSION "%s"\n#define VOXDESK_FILE_VERSION %s,0\n' \
    "$version" "${core//./,}" > build/voxdesk-version.h
"$zig_bin" rc /I . /I build /FO build/VoxDeskGui.res scripts/voxdesk.rc
"$zig_bin" rc /I . /FO build/VoxDesk.res scripts/launcher.rc
"$zig_bin" cc -target x86_64-windows-gnu -Os -municode -Wl,--subsystem,windows \
    scripts/launcher.c build/VoxDeskGui.res -luser32 -lshell32 -o build/VoxDesk.exe
"$zig_bin" cc -target x86_64-windows-gnu -Os -municode -Wl,--subsystem,windows \
    scripts/uninstall.c build/VoxDesk.res -luser32 -lshell32 -ladvapi32 -o build/VoxDesk-Uninstall.exe
"$zig_bin" cc -target x86_64-windows-gnu -Os -municode -Wl,--subsystem,windows \
    scripts/vac_driver.c build/VoxDesk.res -lsetupapi -lnewdev -lshell32 -lole32 -lcrypt32 -ladvapi32 -o build/VoxDesk-VAC-Setup.exe
