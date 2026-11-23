"""Replay four reviewed crops through an ISE build's exact CNN RTL and ROMs, offline."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from make_fixtures import reference, words
from simulate_stream import execute, write_hex
from simulator_tools import simulator_paths
from accelerator_model import GENERATED, verify_assets


def check(build, replay, output, compiler):
    manifest = json.loads((build / "build.json").read_text())
    if manifest["status"] != "PASS" or manifest["model_sha256"] != verify_assets():
        raise ValueError("Select a completed build of the active model")
    lanes = manifest["lanes"]
    if lanes not in (4, 8):
        raise ValueError("Expected a stream CNN build")
    with np.load(replay, allow_pickle=False) as data:
        images = data["pixels"][data["valid"]]
        labels = data["labels"][data["valid"]]
    if min(np.count_nonzero(labels == label) for label in (0, 1)) < 2:
        raise ValueError("Provide at least two reviewed crops from each class")
    cases = [images[labels == label][index] for label in (0, 1) for index in (0, -1)]
    cc, vvp, env = simulator_paths(compiler)
    output.mkdir(parents=True, exist_ok=False)
    for name, expected in manifest["sha256"].items():
        if name == "rtl/stream_cnn.v" or name.startswith("generated/"):
            source = build / name
            if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Build file changed: {name}")
            target = output / name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, target)
    bench = Path(__file__).resolve().parents[1] / "RESEARCH/tb_stream_cnn.v"
    shutil.copyfile(bench, output / bench.name)
    weights = words(GENERATED / "omz_weights.hex", 16)
    biases = words(GENERATED / "omz_biases.hex", 48)
    write_hex(output / "inputs.hex", np.asarray(cases).ravel(), 2)
    expected = (v & 0xffffffff for eye in cases for layer in reference(eye.ravel(), weights, biases) for v in layer)
    write_hex(output / "expected.hex", expected, 8)
    rounded = int(manifest.get("bias_includes_rounding", False))
    widths = [f"-Ptb_stream_cnn.{key}={bits}" for key,bits in manifest.get("widths", {}).items()]
    execute([str(cc), "-g2001", "-s", "tb_stream_cnn", f"-Ptb_stream_cnn.LANES={lanes}",
             f"-Ptb_stream_cnn.BIAS_INCLUDES_ROUNDING={rounded}", *widths,
             "-o", "cnn.vvp", "rtl/stream_cnn.v", bench.name], output, "compile.log", 120, env)
    execute([str(vvp), "cnn.vvp"], output, "result.log", 240, env)
    log = (output / "result.log").read_text()
    if f"STREAM_CNN_PASS P{lanes}" not in log or "FAIL" in log:
        raise RuntimeError(f"Arithmetic check failed. See {output / 'result.log'}")
    print(f"PASS: P{lanes}, four reviewed eyes, all layer values and cycle counters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "replay", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--iverilog")
    args = parser.parse_args()
    check(args.build, args.replay, args.output.resolve(), args.iverilog)
