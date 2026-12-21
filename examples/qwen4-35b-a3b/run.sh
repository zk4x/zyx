#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MODELS_DIR="$(pwd)/../models/qwen4-35b-a3b"
mkdir -p "$MODELS_DIR"

GGUF=$(python3 -c "
from huggingface_hub import hf_hub_download
files = [
    'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf',
    'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf',
]
first = None
for file in files:
    p = hf_hub_download('unsloth/Qwen4-35B-A3B-GGUF', file, local_dir='$MODELS_DIR', local_dir_use_symlinks=False)
    if first is None:
        first = p
print(first)
")

TOKENIZER=$(python3 -c "
from huggingface_hub import hf_hub_download
import os
p = hf_hub_download('unsloth/Qwen4-35B-A3B', 'tokenizer-compat/tokenizer.json', local_dir='$MODELS_DIR', local_dir_use_symlinks=False)
print(os.path.realpath(p))
")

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
