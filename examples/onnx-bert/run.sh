#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Downloads the model and tokenizer into examples/models, tokenises ten
# sentences and writes the zyx input tensors, the ONNX Runtime reference
# embeddings and the ORT timings into examples/data. ORT_PYTHON selects the
# interpreter for that step, e.g. a CUDA-enabled onnxruntime-gpu venv.
ORT_PYTHON=${ORT_PYTHON:-python3.12}
"$ORT_PYTHON" prepare.py

# ZYX_DEV selects the device for the timed zyx inference (e.g. ZYX_DEV=cuda:0).
exec cargo run --release
