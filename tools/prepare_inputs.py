"""Materialize local model inputs and the deterministic synthetic replay fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PC"))
from pretrained_eye import CHECKSUM, URL
import make_fixtures


def publish(path, data):
    if path.is_file() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        staged.write_bytes(data)
        staged.replace(path)


def prepare(offline=False, cache=None):
    directory = ROOT / "RESULTS/models/open-closed-eye-0001"
    model = directory / "model.onnx"
    if not model.is_file() or hashlib.sha384(model.read_bytes()).hexdigest() != CHECKSUM:
        if cache:
            raw = cache.read_bytes()
        elif offline:
            raise FileNotFoundError(f"Verified model unavailable at {model}. Supply --model-cache for offline setup.")
        else:
            with urlopen(URL, timeout=60) as response:
                raw = response.read()
        if hashlib.sha384(raw).hexdigest() != CHECKSUM:
            raise ValueError("Pretrained model checksum mismatch")
        publish(model, raw)
    publish(directory / "deployment.json", (ROOT / "assets/open-closed-eye-0001/deployment.json").read_bytes())
    publish(directory / "LICENSE", (ROOT / "licenses/Apache-2.0-OpenVINO.txt").read_bytes())

    fixture = ROOT / "tests/fixtures"
    replay = ROOT / "RESULTS/fixtures/replay.npz"
    expected = json.loads((fixture / "hashes.json").read_text())[replay.name]
    if not replay.is_file() or hashlib.sha256(replay.read_bytes()).hexdigest() != expected:
        pixels = bytes.fromhex((fixture / "inputs.hex").read_text())
        raw = make_fixtures.replay_bytes(np.frombuffer(pixels, dtype=np.uint8).reshape(4, 3, 32, 32))
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Synthetic replay checksum mismatch")
        publish(replay, raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--model-cache", type=Path)
    args = parser.parse_args()
    prepare(args.offline, args.model_cache)
