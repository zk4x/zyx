# Copyright (C) 2025 zk4x
# SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

"""Download ResNet-50 and ten real ImageNet images, then write the zyx input
tensors and the ONNX Runtime reference logits to examples/data/.

The ten images are resized (shorter side 256, bilinear), centre-cropped to
224x224 and normalised with the ImageNet mean/std, i.e. the torchvision recipe
the model was evaluated with. Both engines consume the exact same float32
tensors, so the top-1 comparison isolates the graph execution.

ONNX Runtime is also timed here (one inference step, batch 1). A CPU session
is always timed; a CUDA session is timed when the installed onnxruntime build
exposes CUDAExecutionProvider (e.g. onnxruntime-gpu, point ORT via
`ORT_PYTHON`).
"""

import hashlib
import json
import os
import statistics
import sys
import time
import urllib.request

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "models")
DATA = os.path.join(HERE, "..", "data")

MODEL_NAME = "resnet50-v2-7.onnx"
MODEL_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/"
    "classification/resnet/model/resnet50-v2-7.onnx"
)
MODEL_SHA256 = "79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31"

IMAGES = [
    ("n01440764_tench.JPEG", "98f7e89b26142f7bdb61f3a627dee89729b0bb07a29e9e7f3be9d394c00c6f01"),
    ("n01443537_goldfish.JPEG", "61ff9f1e0c4ed5906efed08c19d0c501b5ba75e45df77818d533a28e825341aa"),
    ("n01484850_great_white_shark.JPEG", "2154d212dbb63a67f1436967223d846f687121cdd9ed1a37d6ca8f0821d385bc"),
    ("n01514668_cock.JPEG", "405706f248eb3781de40cbec5e9d06d91def51b73d91293f84cf270f0bd2d52c"),
    ("n01518878_ostrich.JPEG", "0592f75d50591658aca0d09060d20303336b7b6e7ef4d47ac137fea6d42d9cb2"),
    ("n02129165_lion.JPEG", "a0ab7c96e8a3259821aef72eb55ae3fda28e774e5ed9f21bd70228d23be49fa5"),
    ("n02391049_zebra.JPEG", "ca35cfbead9763232ee94ccb8a9d3a2e2e0bff576a1e22221b210589f6c7bd42"),
    ("n02980441_castle.JPEG", "d5e7d5381b58cd3244d23cee97a37cd5184cdc4c4b43ec5148977c0df078a3e6"),
    ("n04285008_sports_car.JPEG", "e3416e6c8adb7ecf295a22a2637183ea01e00cd1ce888ecd3cc8c12d77d65caa"),
    ("n07873807_pizza.JPEG", "3f667bcfdf56391d68f658a5e5d0f4b5156c1a5d728487fa187c246e8d2c189e"),
]
IMAGE_URL = "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/"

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


def preprocess(path):
    """torchvision Resize(256) + CenterCrop(224) + ToTensor + Normalize."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    short = min(w, h)
    new_w = round(w * 256 / short)
    new_h = round(h * 256 / short)
    img = img.resize((new_w, new_h), Image.BILINEAR)
    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    x = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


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

    import onnxruntime as ort
    from safetensors.numpy import save_file

    data_path = os.path.join(DATA, "onnx-resnet.safetensors")
    timings_path = os.path.join(DATA, "onnx-resnet-ort.txt")

    if not os.path.exists(data_path):
        inputs = []
        for name, digest in IMAGES:
            image_path = os.path.join(DATA, "images", name)
            download(IMAGE_URL + name, image_path, digest)
            inputs.append(preprocess(image_path))

        options = ort.SessionOptions()
        cpu = ort.InferenceSession(
            model_path, options, providers=["CPUExecutionProvider"]
        )
        input_name = cpu.get_inputs()[0].name
        refs = [cpu.run(None, {input_name: x})[0] for x in inputs]

        arrays = {}
        for i, (x, ref) in enumerate(zip(inputs, refs)):
            arrays[f"input_{i}"] = x
            arrays[f"ref_{i}"] = ref
        save_file(arrays, data_path)
        print(f"wrote {data_path} ({len(inputs)} inputs + references)")
    else:
        from safetensors.numpy import load_file

        loaded = load_file(data_path)
        inputs = [loaded[f"input_{i}"] for i in range(len(IMAGES))]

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
        except Exception as e:  # noqa: BLE001 - report, do not abort the CPU run
            print(f"ORT {label} session failed: {e}")
            continue
        active = sess.get_providers()
        if eps[0] not in active:
            print(f"ORT {label} fell back to {active}; timing skipped")
            continue
        feeds = {sess.get_inputs()[0].name: inputs[0]}
        median_ms, min_ms = time_session(sess, feeds)
        print(f"ORT {label} step: median {median_ms:.3f} ms, min {min_ms:.3f} ms")
        lines.append(f"ort {label} median_ms {median_ms:.6f}\n")

    with open(timings_path, "w") as f:
        f.writelines(lines)
    print(f"wrote {timings_path}")


if __name__ == "__main__":
    sys.exit(main())
