"""Run the current P8 RTL on every right-eye crop and retain its scores and cycles."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PC"))
from accelerator_demo import read_rois
from accelerator_model import FixedReference, verify_assets
from simulator_tools import simulator_paths


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(build, replay, output, workers):
    config = json.loads((build / "build.json").read_text())
    if config["status"] != "PASS" or not config["timing_met"] or config["lanes"] != 8 or config["model_sha256"] != verify_assets():
        raise ValueError("Expected a routed P8 build of the selected model")
    eyes = [(f.id, f.eyes[1]) for f in read_rois(replay) if f.eyes[1] is not None]
    if not eyes:
        raise ValueError("No valid right eyes")
    workers = min(workers, len(eyes))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    generated = output / "generated"
    generated.mkdir()
    for name, expected in config["sha256"].items():
        if name.startswith("generated/"):
            if digest(build / name) != expected:
                raise ValueError(f"Changed build ROM {name}")
            shutil.copyfile(build / name, output / name)
    cc, runner, env = simulator_paths()
    parameters = {**config["widths"], "LANES": config["lanes"],
                  "BIAS_INCLUDES_ROUNDING": int(config["bias_includes_rounding"])}
    core = ROOT / "FPGA/rtl/stream_cnn.v"
    bench = ROOT / "RESEARCH/tb_eye_replay.v"
    executable = output / "kernel.vvp"
    subprocess.run([cc, "-g2001", "-s", "tb_eye_replay",
                    *(f"-Ptb_eye_replay.{name}={value}" for name,value in parameters.items()),
                    "-o", str(executable), str(core), str(bench)], cwd=output, env=env, check=True)

    def simulate(worker):
        group = eyes[worker::workers]
        directory = output / f"worker-{worker}"
        directory.mkdir()
        shutil.copytree(generated, directory / "generated")
        (directory / "eyes.bin").write_bytes(b"".join(eye.tobytes() for _,eye in group))
        response = subprocess.check_output([runner, str(executable), f"+eyes={len(group)}"],
                                          cwd=directory, env=env, text=True, timeout=60*len(group)+60)
        (directory / "rtl.log").write_text(response)
        rows = [line.split()[1:] for line in response.splitlines() if line.startswith("EYE ")]
        if "REPLAY_PASS" not in response or len(rows) != len(group):
            raise RuntimeError(f"Incomplete RTL replay in {directory}")
        records = {}
        for index, ((frame_id, eye), fields) in enumerate(zip(group, rows)):
            sequence, opened, closed, cycles = map(int, fields)
            if sequence != index or cycles <= 0:
                raise ValueError("Invalid RTL result")
            records[frame_id] = dict(scores=[opened,closed], cycles=cycles,
                                     eye_sha256=hashlib.sha256(eye.tobytes()).hexdigest())
        return records

    records = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group in pool.map(simulate, range(workers)):
            records.update(group)
    fixed = FixedReference().logits(np.stack([eye for _, eye in eyes]))
    np.testing.assert_array_equal([records[identity]["scores"] for identity,_ in eyes], fixed)
    report = dict(model_sha256=config["model_sha256"], replay_sha256=digest(replay),
                  rtl_sha256=digest(core), build_sha256=digest(build / "build.json"),
                  clock_hz=config["clock_hz"], records=records)
    (output / "trace.json").write_text(json.dumps(report,indent=2))
    print(f"Verified both RTL scores on {len(eyes)} right eyes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("build", "replay", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--workers",type=int,choices=range(1,9),default=4)
    args = parser.parse_args()
    generate(args.build, args.replay, args.output, args.workers)
