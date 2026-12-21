# Copyright (C) 2025 zk4x
# SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

"""Download YOLO11n and ten real COCO validation images, then write the zyx
input tensors and the ONNX Runtime raw detection heads to examples/data/.

Images are letterboxed to 640x640 (aspect ratio kept, grey padding 114), the
same preprocessing Ultralytics uses. Both engines consume the identical float32
tensor, so the head comparison isolates graph execution.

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
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "models")
DATA = os.path.join(HERE, "..", "data")

MODEL_NAME = "yolo11n.onnx"
STATIC_NAME = "yolo11n-640.onnx"
MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx"
MODEL_SHA256 = "634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b"

IMAGES = [
    ("000000039769.jpg", "dea9e7ef97386345f7cff32f9055da4982da5471c48d575146c796ab4563b04e"),
    ("000000000139.jpg", "ffe0f0cec3b2e27aab1967229cdf0a0d7751dcdd5800322f0b8ac0dffb3b8a8d"),
    ("000000000285.jpg", "f3a2974ce3686332609124c70e3e6a2e3aca43fccf1cd1bd7c5c03820977f57d"),
    ("000000000632.jpg", "a4cd7f45ac1ce27eaafb254b23af7c0b18a064be08870ceaaf03b2147f2ce550"),
    ("000000000776.jpg", "1dd31e9059c491992be2f562624eb4093e17aee08b4f7baf5ff9ea24543b0a33"),
    ("000000000785.jpg", "83981537a7baeafbeb9c8cb67b3484dc26433f574b3685d021fa537e277e4726"),
    ("000000000802.jpg", "d5b79e7fa716f85ca86f46e5f518da9b6c5e26414925624d76e6476861aec495"),
    ("000000000872.jpg", "c2aa138ee3a59b057a7ba6fc5a6a18e62af531aa7dab78a7bfd33c1cd7e55eb6"),
    ("000000001000.jpg", "24bb77a31928404e45a0454b06f6a0bd54a8db103590c9d7917288a1e0269f05"),
    ("000000001268.jpg", "8e85a2e71ee512fe748a3a3be9bb40b8591e8c501c0f3896efcb5be5999ec236"),
]
IMAGE_URL = "http://images.cocodataset.org/val2017/"

WARMUP = 5
ITERS = 20
SIZE = 640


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


def letterbox(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    gain = min(SIZE / w, SIZE / h)
    new_w, new_h = round(w * gain), round(h * gain)
    img = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    left = (SIZE - new_w) // 2
    top = (SIZE - new_h) // 2
    canvas[top : top + new_h, left : left + new_w] = np.asarray(img)
    x = canvas.astype(np.float32) / 255.0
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


def make_static():
    """Pin the spatial input dims to 640.

    The anchor grid is built with an ONNX `Range` whose length is the feature
    map size. zyx traces symbolic dims with placeholder values and has no
    symbolic-length range, so a dynamic-height export would bake the grid at
    the placeholder size. The example feeds 640x640 images anyway; the model
    weights are untouched, only the declared input size is fixed.
    """
    import onnx

    src = os.path.join(MODELS, MODEL_NAME)
    dst = os.path.join(MODELS, STATIC_NAME)
    if os.path.exists(dst):
        return dst
    model = onnx.load(src)
    for value in model.graph.input:
        shape = value.type.tensor_type.shape
        for dim in shape.dim:
            if dim.dim_param in ("height", "width", "h", "w"):
                dim.dim_value = SIZE
                dim.ClearField("dim_param")
    onnx.save(model, dst)
    print(f"wrote {dst} (spatial input fixed to {SIZE}x{SIZE})")
    return dst


def main():
    model_path = os.path.join(MODELS, MODEL_NAME)
    download(MODEL_URL, model_path, MODEL_SHA256)
    model_path = make_static()

    import onnxruntime as ort
    from safetensors.numpy import load_file, save_file

    data_path = os.path.join(DATA, "onnx-yolo.safetensors")
    timings_path = os.path.join(DATA, "onnx-yolo-ort.txt")

    if not os.path.exists(data_path):
        inputs = []
        for name, digest in IMAGES:
            image_path = os.path.join(DATA, "images-yolo", name)
            download(IMAGE_URL + name, image_path, digest)
            inputs.append(letterbox(image_path))

        cpu = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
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
        except Exception as e:  # noqa: BLE001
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
