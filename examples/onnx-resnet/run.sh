#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Downloads the model and ten images into examples/models and examples/data,
# then writes the zyx input tensors, the ONNX Runtime reference logits and the
# ORT timings. ORT_PYTHON selects the interpreter used for that step, e.g.
# ORT_PYTHON=/path/to/onnxruntime-gpu/venv/bin/python for a CUDA baseline.
ORT_PYTHON=${ORT_PYTHON:-python3.12}
"$ORT_PYTHON" prepare.py

# ZYX_DEV selects the device for the timed zyx inference (e.g. ZYX_DEV=cuda:0).
exec cargo run --release
