"""Materialize local model inputs and the deterministic synthetic replay fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PC"))
from pretrained_eye import CHECKSUM, URL
import make_fixtures


def prepare(offline=False, cache=None):
    assets = ROOT / "assets"
    models = ROOT / "RESULTS/models"
    for source in assets.rglob("*.json"):
        target = models / source.relative_to(assets)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
    directory = models / "open-closed-eye-0001"
    shutil.copyfile(ROOT / "licenses/Apache-2.0-OpenVINO.txt", directory / "LICENSE")
    model = directory / "model.onnx"
    if model.exists():
        raw = model.read_bytes()
    elif cache:
        raw = cache.read_bytes()
    elif offline:
        raise FileNotFoundError(f"Missing pinned model at {model}")
    else:
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
    if hashlib.sha384(raw).hexdigest() != CHECKSUM:
        raise ValueError("Pretrained model checksum mismatch")
    if not model.exists():
        temporary = model.with_suffix(".tmp")
        temporary.write_bytes(raw)
        temporary.replace(model)
    fixture = ROOT / "RESEARCH/fixtures"
    target = fixture / "replay.npz"
    if not target.exists():
        with TemporaryDirectory() as temp:
            make_fixtures.prepare(Path(temp))
            generated = Path(temp) / target.name
            expected = json.loads((fixture / "hashes.json").read_text())[target.name]
            if hashlib.sha256(generated.read_bytes()).hexdigest() != expected:
                raise ValueError("Synthetic replay checksum mismatch")
            shutil.copyfile(generated, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--model-cache", type=Path)
    args = parser.parse_args()
    prepare(args.offline, args.model_cache)
