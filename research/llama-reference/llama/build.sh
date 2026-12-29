#!/bin/bash
# Reproducible build of the CrocMonster inference library (TC-006). Base: the patched llama.cpp tree
# /root/q4/ext/bitnet-croc (build-croc = VDOT + CROC_FA_TILE_MIN patches, /root/q4/patches/croc_vdot_hook.patch,
# croc_fa_tile_min_v2.patch) and the run-time hook library /root/q4/crocpf/libcrocpf-vdot.so (expert prefetch + VDOT).
set -euo pipefail
L=${LLAMA_TREE:-/root/q4/ext/bitnet-croc}; B=$L/build-croc/bin; OUT=${OUT:-$(dirname "$0")/../../target/llama}
mkdir -p "$OUT"
g++ -O3 -march=native -std=c++17 -shared -fPIC -I"$L/3rdparty/llama.cpp/include" -I"$L/3rdparty/llama.cpp/ggml/include" \
  "$(dirname "$0")/croc_llama.cpp" -L"$B" -lllama -Wl,-rpath,"$B" -o "$OUT/libcroc_llama.so"
sha256sum "$OUT/libcroc_llama.so" "$B/libllama.so" "$B/libggml-cpu.so" /root/q4/crocpf/libcrocpf-vdot.so > "$OUT/BUILD-SHA256SUMS"
echo "built $OUT/libcroc_llama.so"
