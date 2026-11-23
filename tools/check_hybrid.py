"""Compare the split-eye schedule with the single-core baseline using saved crops."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PC"))
from accelerator_demo import infer_split_frame, read_rois
from accelerator_link import EYE_RX_BYTES, EYE_TX_BYTES
from accelerator_model import verify_assets
from cortex_a9 import CortexA9


class RecordedRTL:
    def __init__(self, trace):
        self.records = trace["records"]

    def infer(self, eyes):
        eye, = eyes
        record = self.records[str(eye.frame_id)]
        if eye.side != 1 or record["eye_sha256"] != hashlib.sha256(eye.raw()).hexdigest():
            raise ValueError("The simulated response does not match this right eye")
        return [SimpleNamespace(logits=record["scores"], compute_cycles=record["cycles"])]


def check(arm_directory, replay, trace_path, output):
    trace = json.loads(trace_path.read_text())
    if trace["model_sha256"] != verify_assets() or trace["replay_sha256"] != hashlib.sha256(replay.read_bytes()).hexdigest():
        raise ValueError("Model or replay does not match the selected RTL simulation")
    frames = read_rois(replay)
    arm = CortexA9(arm_directory)
    link = RecordedRTL(trace)
    baseline, hybrid = [], []
    agreements = correct = labeled = 0
    try:
        for frame in frames:
            if any(eye is None for eye in frame.eyes):
                continue
            expected, _, cpu_pair_ms = arm.infer(np.stack(frame.eyes))
            result = infer_split_frame(frame, arm, link)
            cycles = result.hardware[(frame.id, 1)].compute_cycles
            fpga_ms = cycles * 1000 / trace["clock_hz"]
            baseline.append(cpu_pair_ms)
            hybrid.append(max(result.cpu_model_ms, fpga_ms))
            for side in (0, 1):
                prediction = int(np.argmax(result.scores[(frame.id, side)]))
                agreements += int(prediction == np.argmax(expected[side]))
                if frame.labels[side] >= 0:
                    labeled += 1
                    correct += int(prediction == frame.labels[side])
    finally:
        arm.close()
    if not hybrid or agreements != 2 * len(hybrid):
        raise ValueError(f"Split-eye equivalence failed: {agreements} / {2*len(hybrid)}")
    cpu, split = median(baseline), median(hybrid)
    wire_bytes = EYE_RX_BYTES + EYE_TX_BYTES
    wire_ms = wire_bytes * 8 / 30_000
    report = dict(paired_frames=len(hybrid), class_agreements=agreements, labeled_eyes=labeled, correct=correct,
                  model_sha256=trace["model_sha256"], rtl_sha256=trace["rtl_sha256"],
                  clock_hz=trace["clock_hz"], cpu_only_estimated_ms=cpu, hybrid_ideal_overlap_estimated_ms=split,
                  compute_speedup_estimate=cpu/split, uart_wire_ms=wire_bytes*10/1000,
                  spi_30mhz_wire_ms=wire_ms, total_overhead_break_even_ms=cpu-split,
                  additional_budget_after_spi_wire_ms=cpu-split-wire_ms,
                  scope="Kernel only, one A9 core at 800 MHz, estimated by instruction issue work. P8 cycles from RTL. No physical timing of the hybrid system.")
    with output.open("x",encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("arm-directory","replay","trace","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    check(args.arm_directory,args.replay,args.trace,args.output)
