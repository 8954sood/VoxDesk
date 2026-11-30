#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
src=build/rnnoise-v01
pin=cdf196b1e9de2f8ff1003328ebf9a4316477429d
if [[ ! -e "$src" ]]; then
    git clone --depth 1 --branch v0.1 https://github.com/xiph/rnnoise.git "$src"
fi
[[ "$(git -C "$src" rev-parse HEAD)" = "$pin" ]]
git -C "$src" diff --exit-code "$pin" -- src include COPYING
files=("$src"/src/{denoise,rnn,rnn_data,pitch,kiss_fft,celt_lpc}.c)
cc -O3 -fPIC -shared -fvisibility=hidden -DRNNOISE_BUILD -I"$src/include" "${files[@]}" -lm -o build/librnnoise_voxdesk.so
"${ZIG:-build/toolchain/ziglang/zig}" cc -target x86_64-windows-gnu -O3 -shared -DWIN32 -DRNNOISE_BUILD -DDLL_EXPORT -I"$src/include" "${files[@]}" -o build/rnnoise_voxdesk.dll
cp "$src/COPYING" licenses/RNNoise-LICENSE.txt
printf 'RNNoise v0.1 (Xiph.Org Foundation): %s\nhttps://github.com/xiph/rnnoise/tree/%s\n' "$pin" "$pin" >licenses/RNNoise-SOURCE.txt
