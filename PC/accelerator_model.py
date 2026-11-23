"""Pinned native CPU inference and the integer reference for the board ROM."""
import hashlib
import json
import time

import cv2
import numpy as np

from pretrained_eye import DIRECTORY, ROOT, SHAPES, canonical_logits, fixed_layers, network, read_model

GENERATED = DIRECTORY/'generated' if (DIRECTORY/'personal_training.json').is_file() else ROOT / "FPGA/generated"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_assets():
    model_hash = hashlib.sha256(read_model()).hexdigest()
    deployment = json.loads((DIRECTORY / "deployment.json").read_text())
    packed = json.loads((GENERATED / "stream_assets.json").read_text())
    if model_hash != deployment["sha256"]:
        raise ValueError("ONNX deployment SHA256 mismatch")
    for name, expected in {**deployment["rtl_files_sha256"], **packed}.items():
        if digest(GENERATED / name) != expected:
            raise ValueError(f"Model asset SHA256 mismatch: {name}")
    return model_hash


def _signed_words(name, bits):
    raw = [int(word, 16) for word in (GENERATED / name).read_text().split()]
    return np.array([value - (1 << bits) if value >= (1 << (bits-1)) else value for value in raw], np.int64)


class FixedReference:
    def __init__(self):
        deployment = json.loads((DIRECTORY / "deployment.json").read_text())
        self.shifts = deployment["shifts"]
        self.scale = 2 ** deployment["activation_fractions"][-1]
        weights = _signed_words("omz_weights.hex", 16)
        biases = _signed_words("omz_biases.hex", 48)
        self.params = {}
        w_offset = b_offset = 0
        for i, shape in enumerate(SHAPES):
            count = int(np.prod(shape))
            self.params[f"w{i}"] = weights[w_offset:w_offset+count].reshape(shape)
            self.params[f"b{i}"] = biases[b_offset:b_offset+shape[0]]
            w_offset += count
            b_offset += shape[0]

    def layers(self, pixels):
        return fixed_layers(pixels, self.params, self.shifts)

    def logits(self, pixels):
        return canonical_logits(self.layers(pixels)[-1])


class NativeCPU:
    def __init__(self, threads=None):
        if threads is not None:
            if threads < 1:
                raise ValueError("CPU threads must be positive")
            cv2.setNumThreads(threads)
        self.threads = cv2.getNumThreads()
        self.net = network(read_model())

    def infer(self, pixels):
        # Collected from: OpenCV DNN Net class reference — https://docs.opencv.org/4.12.0/db/d30/classcv_1_1dnn_1_1Net.html
        t0 = time.perf_counter_ns()
        blob = (pixels.astype(np.float32) - np.float32(127)) / np.float32(255)
        t1 = time.perf_counter_ns()
        self.net.setInput(blob)
        result = self.net.forward("onnx_node_output_0!16")
        t2 = time.perf_counter_ns()
        logits = canonical_logits(result.reshape(len(pixels), 2))
        if not np.isfinite(logits).all():
            raise ValueError("Native CPU produced nonfinite scores")
        return logits, (t1-t0)/1e6, (t2-t1)/1e6


def state(logits, unknown_margin=0.0):
    if logits is None:
        return "UNAVAILABLE"
    opened, closed = map(float, logits)
    margin = closed - opened
    if not np.isfinite(margin) or (unknown_margin > 0 and abs(margin) < unknown_margin):
        return "UNAVAILABLE"
    return "CLOSED" if margin > 0 else "OPEN"
