#!/bin/sh
# CrocMonster: reproducible build and install (Rust toolchain + git access to RustedDuck required; no Python, no C compiler,
# no external services). Usage: ./install.sh [PREFIX]   (default ~/.local) — installs PREFIX/bin/crocmonster.
# Weights are optional and separate: without a .gguf every non-neural route (exact math, learned programs, dictionary,
# knowledge) works; put a .gguf into the data dir's models/ or pass --model for the neural routes (loaded on first use).
# Optional lexicon: CROC_LEXICON=openthesaurus.txt ./install.sh imports a synonym-set file (OpenThesaurus text format,
# LGPL, not shipped) into the data dir.
set -eu
PREFIX="${1:-$HOME/.local}"
cd "$(dirname "$0")"
cargo build --release --locked --bin crocmonster
install -D -m 755 target/release/crocmonster "$PREFIX/bin/crocmonster"
DATA="${CROC_DATA:-${XDG_DATA_HOME:-$HOME/.local/share}/crocmonster}"
mkdir -p "$DATA/models" "$DATA/cap" "$DATA/mem" "$DATA/state"
if [ -n "${CROC_LEXICON:-}" ]; then "$PREFIX/bin/crocmonster" import-lexicon "$CROC_LEXICON" --data "$DATA" --source openthesaurus; fi
echo "installed $PREFIX/bin/crocmonster; data dir $DATA"
echo "start: crocmonster serve [--model <file.gguf>]  (web app on http://127.0.0.1:8098/)"
