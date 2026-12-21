# Copyright (C) 2025 zk4x
# SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

"""Download all-MiniLM-L6-v2 and its tokenizer, tokenise ten real sentences,
then write the zyx input tensors and the ONNX Runtime `last_hidden_state` for
each sentence to examples/data/.

ONNX Runtime is also timed here (one inference step, batch 1); CUDA is timed
when the installed onnxruntime build exposes CUDAExecutionProvider.
"""

import hashlib
import os
import statistics
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "models")
DATA = os.path.join(HERE, "..", "data")

MODEL_NAME = "all-MiniLM-L6-v2.onnx"
MODEL_URL = (
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/"
    "resolve/main/onnx/model.onnx"
)
MODEL_SHA256 = "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"
TOKENIZER_URL = (
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/"
    "resolve/main/tokenizer.json"
)
TOKENIZER_SHA256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"

SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "A journey of a thousand miles begins with a single step.",
    "The library closes at six on weekdays and at noon on Saturdays.",
    "He poured a cup of coffee and watched the rain against the window.",
    "Neural networks learn representations from data rather than from hand-written rules.",
    "The committee will publish its findings in the spring.",
    "She played the violin so softly that the audience leaned forward.",
    "The mountain trail was steep, rocky, and covered with pine needles.",
    "Prices rose sharply after the harvest failed for the third year.",
    "The spacecraft entered orbit after a seven-month voyage.",
]

WARMUP = 5
ITERS = 50


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, path, expected):
    if os.path.exists(path) and sha256(path) == expected:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, path)
    got = sha256(path)
    if got != expected:
        raise SystemExit(f"sha256 mismatch for {path}: expected {expected}, got {got}")


def time_session(session, feeds):
    for _ in range(WARMUP):
        session.run(None, feeds)
    samples = []
    for _ in range(ITERS):
        start = time.perf_counter()
        session.run(None, feeds)
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples), min(samples)


def main():
    model_path = os.path.join(MODELS, MODEL_NAME)
    download(MODEL_URL, model_path, MODEL_SHA256)
    tokenizer_path = os.path.join(MODELS, "all-MiniLM-L6-v2-tokenizer.json")
    download(TOKENIZER_URL, tokenizer_path, TOKENIZER_SHA256)

    import onnxruntime as ort
    from tokenizers import Tokenizer
    from safetensors.numpy import load_file, save_file

    data_path = os.path.join(DATA, "onnx-bert.safetensors")
    timings_path = os.path.join(DATA, "onnx-bert-ort.txt")

    if not os.path.exists(data_path):
        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokenizer.no_padding()
        tokenizer.no_truncation()

        cpu = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        input_names = [i.name for i in cpu.get_inputs()]

        arrays = {}
        for i, sentence in enumerate(SENTENCES):
            enc = tokenizer.encode(sentence)
            ids = np.array([enc.ids], dtype=np.int64)
            mask = np.array([enc.attention_mask], dtype=np.int64)
            types = np.array([enc.type_ids], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
            arrays[f"input_{i}_input_ids"] = ids
            arrays[f"input_{i}_attention_mask"] = mask
            arrays[f"input_{i}_token_type_ids"] = types
            arrays[f"ref_{i}"] = cpu.run(None, feeds)[0]
        save_file(arrays, data_path)
        print(f"wrote {data_path} ({len(SENTENCES)} sentences + references, inputs {input_names})")
    else:
        loaded = load_file(data_path)
        ids = [loaded[f"input_{i}_input_ids"] for i in range(len(SENTENCES))]

    loaded = load_file(data_path)
    feeds = {
        "input_ids": loaded["input_0_input_ids"],
        "attention_mask": loaded["input_0_attention_mask"],
        "token_type_ids": loaded["input_0_token_type_ids"],
    }

    providers = ort.get_available_providers()
    sessions = [("cpu", ["CPUExecutionProvider"])]
    if "CUDAExecutionProvider" in providers:
        sessions.append(("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"]))
    else:
        print(
            "onnxruntime-gpu not installed; CUDA ORT timing skipped "
            "(set ORT_PYTHON to a GPU-enabled interpreter)"
        )

    lines = []
    for label, eps in sessions:
        try:
            sess = ort.InferenceSession(model_path, providers=eps)
        except Exception as e:  # noqa: BLE001
            print(f"ORT {label} session failed: {e}")
            continue
        active = sess.get_providers()
        if eps[0] not in active:
            print(f"ORT {label} fell back to {active}; timing skipped")
            continue
        median_ms, min_ms = time_session(sess, feeds)
        print(f"ORT {label} step: median {median_ms:.3f} ms, min {min_ms:.3f} ms")
        lines.append(f"ort {label} median_ms {median_ms:.6f}\n")

    with open(timings_path, "w") as f:
        f.writelines(lines)
    print(f"wrote {timings_path}")


if __name__ == "__main__":
    sys.exit(main())
