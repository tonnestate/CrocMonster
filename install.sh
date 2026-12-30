#!/bin/sh
# CrocMonster: build, install and provision one self-contained CPU product (no separate inference service, no database server:
# the E1 engine and the RustedDuck database are compiled into the one executable). Requires a Rust toolchain and git access
# to RustedDuck for the build; no Python, no C compiler, no external services at run time.
#
#   ./install.sh [PREFIX]                      installs PREFIX/bin/crocmonster (default ~/.local) and initializes the data dir
#   CROC_WEIGHTS=FILE.gguf ./install.sh        also provisions the supported weights into DATA/models (checksum verified)
#   CROC_LID=lid.176.bin ./install.sh          also provisions the language identification model (checksum verified)
#   CROC_LEXICON=openthesaurus.txt ./install.sh  imports a synonym-set file (OpenThesaurus text format, LGPL, not shipped)
#
# Without weights every non-neural route works (exact mathematics, verified capabilities, intents, dictionary, knowledge,
# extractive retrieval); with weights the neural routes are added (loaded on first use).
set -eu
PREFIX="${1:-$HOME/.local}"
cd "$(dirname "$0")"
cargo build --release --locked --bin crocmonster
install -D -m 755 target/release/crocmonster "$PREFIX/bin/crocmonster"
DATA="${CROC_DATA:-${XDG_DATA_HOME:-$HOME/.local/share}/crocmonster}"
mkdir -p "$DATA/models" "$DATA/cap" "$DATA/mem" "$DATA/state" "$DATA/knowledge"

# supported weights: the CrocMonster quantization of Qwen3.6-35B-A3B (upstream licence of the Qwen model card applies, see THIRD-PARTY.md)
SUPPORTED="cd1998121a451eda8a994e7c46677228c465c5015f35205274bdeb6b998eaa18  Qwen3.6-35B-A3B-GQ3T.gguf"
if [ -n "${CROC_WEIGHTS:-}" ]; then
  name=$(basename "$CROC_WEIGHTS")
  want=$(echo "$SUPPORTED" | awk -v n="$name" '$2 == n { print $1 }')
  [ -n "$want" ] || { echo "unsupported weights file: $name (supported: $(echo "$SUPPORTED" | awk '{print $2}'))"; exit 2; }
  if [ "${CROC_SKIP_CHECKSUM:-0}" != 1 ]; then
    got=$(sha256sum "$CROC_WEIGHTS" | awk '{print $1}')
    [ "$got" = "$want" ] || { echo "checksum mismatch for $name"; exit 2; }
  fi
  ln -f "$CROC_WEIGHTS" "$DATA/models/$name" 2>/dev/null || cp "$CROC_WEIGHTS" "$DATA/models/$name"
  echo "weights: $DATA/models/$name"
fi

# optional language identification model (fastText lid.176, CC BY-SA 3.0; https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin)
if [ -n "${CROC_LID:-}" ]; then
  got=$(sha256sum "$CROC_LID" | awk '{print $1}')
  [ "$got" = "7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e" ] || { echo "checksum mismatch for $CROC_LID"; exit 2; }
  cp "$CROC_LID" "$DATA/models/lid.176.bin"; echo "language model: $DATA/models/lid.176.bin"
fi

# configuration template (the process environment keeps priority); written once, never overwritten
if [ ! -f "$DATA/config.env" ]; then
  cat > "$DATA/config.env" <<'EOF'
# CrocMonster configuration (KEY=VALUE). Defaults shown; uncomment to change.
# CROC_PORT=8098
# CROC_BIND=127.0.0.1
# CROC_MAX_CALLS=5          # model calls per request (longest legitimate path: 3 formalizations + probe + bounded reasoning)
# CROC_DEADLINE_S=300       # wall-time budget per request
# CROC_ROUTER=1             # 0 = baseline: every request answered directly by the model with reasoning
EOF
fi

# the complete file is imported (every synonym set, no seed subset); the file stays the user's copy under its own licence
# (OpenThesaurus: LGPL), and its SHA-256 is recorded next to the data so the provisioned version is identifiable offline
if [ -n "${CROC_LEXICON:-}" ]; then
  "$PREFIX/bin/crocmonster" import-lexicon "$CROC_LEXICON" --data "$DATA" --source openthesaurus
  sha256sum "$CROC_LEXICON" > "$DATA/lexicon.sha256"
fi
# database initialization and schema migration (idempotent): opens every store once and prints the knowledge levels
"$PREFIX/bin/crocmonster" levels --data "$DATA"
echo "installed $PREFIX/bin/crocmonster; data dir $DATA"
echo "start: crocmonster serve  (web app and OpenAI-compatible API on http://127.0.0.1:8098/)"
