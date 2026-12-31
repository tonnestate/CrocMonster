#!/bin/sh
# CrocMonster: build, install and provision one self-contained CPU product (no separate inference service, no database server:
# the E1 engine and the RustedDuck database are compiled into the one executable). Requires a Rust toolchain and git access
# to RustedDuck for the build; no Python, no C compiler, no external services at run time.
#
#   ./install.sh [PREFIX]                      installs PREFIX/bin/crocmonster (default ~/.local) and initializes the data dir
#   CROC_WEIGHTS=FILE.gguf ./install.sh        also provisions the supported weights into DATA/models (checksum verified)
#   CROC_LEXICON=openthesaurus.txt ./install.sh  imports a synonym-set file (OpenThesaurus text format, LGPL, not shipped)
#   CROC_MT=DIR ./install.sh                   provisions the de→zh translation model (OPUS-MT de-ZH, checksums verified);
#                                              then `crocmonster translate-facts` translates stored German facts once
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

# optional translation model for stored facts (Helsinki-NLP/opus-mt-de-ZH, Apache-2.0; safetensors from the model's
# refs/pr/3): config.json vocab.json source.spm model.safetensors
if [ -n "${CROC_MT:-}" ]; then
  mkdir -p "$DATA/models/opus-mt-de-zh"
  for fs in model.safetensors:84d2f7d3a34292ae2f0c6cce93f4dea7a0faf35caf62c96747269508a683823c config.json:d07d7fd92079888c5c7aa26df38f284b9e6a7b22f14c7c38ea1f08d59ac60cc1 \
            vocab.json:2d2023bdd779d09e6fa962586e18a4e42ad2757c38c158be5e3facbcb9c459a5 source.spm:b4133b71df5764b5567a9c0df8a17931bbe0299d2c77a7420f0c6c8efa630778; do
    f=${fs%%:*}; want=${fs#*:}
    [ "$(sha256sum "$CROC_MT/$f" | awk '{print $1}')" = "$want" ] || { echo "checksum mismatch for $CROC_MT/$f"; exit 2; }
    cp "$CROC_MT/$f" "$DATA/models/opus-mt-de-zh/$f"
  done
  echo "translation model: $DATA/models/opus-mt-de-zh"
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
