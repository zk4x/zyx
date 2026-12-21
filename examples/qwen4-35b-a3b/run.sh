#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MODEL_DIR="$(pwd)/../models/qwen4-35b-a3b"
GGUF="$MODEL_DIR/trunk40-UD-IQ4_XS.gguf"
ENGRAM="$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
TOKENIZER="$MODEL_DIR/tokenizer.json"

if [ ! -f "$GGUF" ]; then
    echo "Missing model file: $GGUF" >&2
    exit 1
fi

if [ ! -f "$ENGRAM" ]; then
    echo "Missing engram shard: $ENGRAM" >&2
    exit 1
fi

if [ ! -f "$TOKENIZER" ]; then
    echo "Missing tokenizer file: $TOKENIZER" >&2
    exit 1
fi

if [ $# -eq 0 ]; then
    exec cargo run --release -- \
      "$GGUF" \
      --engram-file "$ENGRAM" \
      --tokenizer-file "$TOKENIZER" \
      --prompt "Hello"
else
    exec cargo run --release -- \
      "$GGUF" \
      --engram-file "$ENGRAM" \
      --tokenizer-file "$TOKENIZER" \
      "$@"
fi
