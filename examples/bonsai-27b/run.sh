#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MODELS_DIR="$(pwd)/../models"
mkdir -p "$MODELS_DIR"

MODEL_DIR="$MODELS_DIR/bonsai-27b"
GGUF="$MODEL_DIR/Ternary-Bonsai-2-27B-PQ2_0.gguf"
TOKENIZER="$MODEL_DIR/tokenizer.json"

if [ ! -f "$GGUF" ]; then
    GGUF=$(python3 -c "
from huggingface_hub import hf_hub_download
p = hf_hub_download('prism-ml/Ternary-Bonsai-2-27B-gguf', 'Ternary-Bonsai-2-27B-PQ2_0.gguf', local_dir='$MODEL_DIR', local_dir_use_symlinks=False)
print(p)
")
fi

if [ ! -f "$TOKENIZER" ]; then
    TOKENIZER=$(python3 -c "
from huggingface_hub import hf_hub_download
import os
p = hf_hub_download('Qwen/Qwen3.8-27B', 'tokenizer.json', local_dir='$MODEL_DIR', local_dir_use_symlinks=False)
print(os.path.realpath(p))
")
fi

if [ $# -eq 0 ]; then
    exec cargo run --release -- \
      "$GGUF" \
      --tokenizer-file "$TOKENIZER" \
      --prompt "Hello"
else
    exec cargo run --release -- \
      "$GGUF" \
      --tokenizer-file "$TOKENIZER" \
      "$@"
fi
