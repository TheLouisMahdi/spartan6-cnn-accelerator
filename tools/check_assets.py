"""Validate pinned model and golden asset bytes without opening any device."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"PC"))
from accelerator_model import verify_assets


def main():
    model = verify_assets()
    fixture = ROOT/"RESEARCH/fixtures"
    for name, expected in json.loads((fixture/"hashes.json").read_text()).items():
        if hashlib.sha256((fixture/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Golden asset hash mismatch: {name}")
    print(f"Verified packaged model and fixture SHA256. OMZ {model}")


if __name__=="__main__":
    main()
