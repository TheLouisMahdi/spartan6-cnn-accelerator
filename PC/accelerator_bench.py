"""Matching-input native CPU, exact fixed reference and AX309 comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import platform
import statistics
import time

import cv2
import numpy as np

from accelerator_demo import FIXTURE, eye_decision, infer_frames, infer_split_frame, read_rois
from accelerator_link import BAUD, CLOCK_HZ, EYE_RX_BYTES, EYE_TX_BYTES, Eye, LinkError, StreamLink
from accelerator_model import FixedReference, NativeCPU, verify_assets, GENERATED
from ocular_metrics import percentile
from pretrained_eye import ROOT


# (compute, active) cycles per eye. Physical boards can still run the previous bitstream.
CURRENT_COUNTERS = {4: (195397, 175940), 8: (122368, 108440)}
PREVIOUS_COUNTERS = {4: (199041, 175940), 8: (124728, 108440)}


def check_stream_counters(reply, lanes):
    if (reply.compute_cycles, reply.active_cycles) not in (CURRENT_COUNTERS[lanes], PREVIOUS_COUNTERS[lanes]):
        raise LinkError("Stream cycle counters disagree with the negotiated lane count")


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def describe(data):
    if not data:
        return None
    return dict(n=len(data), mean=statistics.mean(data), median=statistics.median(data),
                p95=percentile(data,.95))


def scores_labeled(labels, predicted):
    matrix = [[0, 0], [0, 0]]
    for label, guess in zip(labels, predicted):
        if label >= 0:
            matrix[label][guess] += 1
    n = sum(map(sum, matrix))
    if not n:
        return None
    classes = {}
    for i, name in enumerate(("OPEN","CLOSED")):
        tp = matrix[i][i]
        support = sum(matrix[i])
        called = matrix[0][i]+matrix[1][i]
        p, r = tp/called if called else 0, tp/support if support else 0
        classes[name] = dict(precision=p, recall=r, support=support, f1=2*p*r/(p+r) if p+r else 0)
    return dict(n=n, accuracy=sum(matrix[i][i] for i in range(2))/n,
                macro_f1=statistics.mean(c["f1"] for c in classes.values()), classes=classes,
                confusion_matrix_true_rows_predicted_columns=matrix)


def class_id(logits):
    return int(logits[1]>logits[0])


class FixtureRTL:
    """Replay scores emitted by Icarus only for the exact simulated crop bytes."""
    def __init__(self, path, lanes, model_hash):
        report = json.loads(path.read_text())
        fixture = ROOT / "tests/fixtures"
        artifacts = {"rtl_sha256": ROOT/"FPGA/rtl/stream_cnn.v", "inputs_sha256": fixture/"inputs.hex",
                     "expected_sha256": fixture/"expected.hex"}
        if (report.get("source") != "rtl_simulation" or report.get("model_sha256") != model_hash
                or report.get("clock_hz") != CLOCK_HZ
                or any(report.get(key) != hashlib.sha256(file.read_bytes()).hexdigest() for key, file in artifacts.items())):
            raise ValueError("RTL replay model, source, clock or fixture hash mismatch")
        lane = report.get("lanes", {}).get(str(lanes), {})
        pixels = np.loadtxt(artifacts["inputs_sha256"], dtype=np.uint8, converters=lambda x: int(x, 16)).reshape(4, -1)
        golden = np.loadtxt(artifacts["expected_sha256"], dtype=np.uint32, converters=lambda x: int(x, 16))
        golden = golden.view(np.int32).reshape(4, -1)[:, -2:][:, ::-1]
        counters = (lane.get("cycles_per_eye"), lane.get("active_cycles"))
        if lane.get("scores") != golden.tolist() or counters != CURRENT_COUNTERS[lanes]:
            raise ValueError(f"P{lanes} simulated logits or cycle count failed verification")
        self.results = {image.tobytes(): SimpleNamespace(logits=tuple(scores), compute_cycles=lane["cycles_per_eye"])
                        for image, scores in zip(pixels, lane["scores"])}

    def infer(self, eyes):
        eye, = eyes
        pixels = eye.raw()
        if eye.side != 1 or pixels not in self.results:
            raise ValueError("No simulated right-eye reply for these pixels. Use the matching fixture.")
        return [self.results[pixels]]


def compare_pairs(args, frames, cpu, fixed, link, rows):
    """Time from prepared crops to two decisions and their sum on the host."""
    pairs = [f for f in frames if all(eye is not None for eye in f.eyes)]
    if not pairs:
        raise ValueError("Split benchmark needs at least one complete pair of eyes")
    references = {f.id: tuple(fixed.logits(f.eyes[1][None])[0]) for f in pairs} if link else {}
    score_errors = decision_errors = 0
    simulated = isinstance(link, FixtureRTL)
    split_backend = "cpu_rtl_replay" if simulated else "hybrid"
    backends = ("cpu", split_backend) if link else ("cpu",)
    with ThreadPoolExecutor(max_workers=1) as worker:
        for iteration in range(-args.warmup, args.iterations):
            for index, frame in enumerate(pairs):
                order = backends if (index + iteration) % 2 == 0 else reversed(backends)
                decisions = {}
                for backend in order:
                    start = time.perf_counter_ns()
                    if backend == "cpu":
                        result = infer_frames([frame], cpu, None)
                    else:
                        result = infer_split_frame(frame, cpu, link, worker)
                    states, closed_count = eye_decision(frame, result)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    decisions[backend] = states
                    row = dict(frame_id=frame.id, iteration=iteration, backend=backend,
                               left=states[0], right=states[1], closed_eyes=closed_count)
                    if backend != "cpu_rtl_replay":
                        row["elapsed_ms"] = elapsed
                    if backend != "cpu":
                        reply = result.hardware[(frame.id, 1)]
                        if isinstance(link, StreamLink):
                            check_stream_counters(reply, link.lanes)
                        exact = tuple(reply.logits) == references[frame.id]
                        score_errors += int(not exact)
                        row.update(right_fpga_exact=exact, right_kernel_cycles=reply.compute_cycles)
                        if not simulated:
                            row.update(right_kernel_ms=reply.compute_cycles * 1000 / CLOCK_HZ,
                                       right_uart_request_ms=result.fpga_request_ms)
                    if iteration >= 0:
                        rows.append(row)
                if link:
                    decision_errors += int(decisions["cpu"] != decisions[split_backend])
    cpu_time = describe([r["elapsed_ms"] for r in rows if r["backend"] == "cpu"])
    hybrid_time = describe([r["elapsed_ms"] for r in rows if r["backend"] == "hybrid"])
    valid = score_errors == decision_errors == 0
    right_backend = "cpu" if not link else "rtl_simulation" if simulated else "physical_fpga"
    timing_scope = "Prepared left/right crops through joined decisions and closed-eye count."
    if simulated:
        timing_scope += " CPU wall time and functional RTL replay."
    elif link:
        timing_scope += " Physical hybrid wall time includes host dispatch, UART, inference and synchronization."
    return dict(paired_frames=len(pairs), incomplete_frames_skipped=len(frames)-len(pairs),
                right_backend=right_backend,
                status="PASS" if valid else "FAIL_PAIR_VERIFICATION",
                timing_scope=timing_scope,
                cpu_pair_ms=cpu_time, physical_hybrid_pair_ms=hybrid_time,
                right_fpga_logit_mismatches=score_errors if link else None,
                paired_state_mismatches=decision_errors if link else None,
                measured_speedup=cpu_time["median"]/hybrid_time["median"] if hybrid_time and valid else None)


def groups(frames, batch, eye_unit):
    if eye_unit:
        incoming = [Eye(f.id, f.capture_ns, side, image) for f in frames
                    for side,image in enumerate(f.eyes) if image is not None]
        for start in range(0,len(incoming),batch):
            yield incoming[start:start+batch], None
    else:
        for start in range(0,len(frames),batch):
            chunk = frames[start:start+batch]
            eyes = [Eye(f.id,f.capture_ns,side,image) for f in chunk
                    for side,image in enumerate(f.eyes) if image is not None]
            if eyes:
                yield eyes, sum(all(image is not None for image in f.eyes) for f in chunk)


def compare(args, frames, cpu, fixed, link, rows, records, verdict):
    labels = {(f.id, side): label for f in frames for side,label in enumerate(f.labels)}
    bits = {(f.id,i): image for f in frames for i,image in enumerate(f.eyes) if image is not None}
    expected = {}
    reference_ms = []
    keys = list(bits)
    for offset in range(0,len(keys),8):
        subset = keys[offset:offset+8]
        now = time.perf_counter_ns()
        exact = fixed.logits(np.stack([bits[key] for key in subset]))
        reference_ms.append((time.perf_counter_ns()-now)/1e6)
        expected.update(zip(subset,exact))
    verdict["fixed_reference_batch_ms"] = describe(reference_ms)
    initial_cpu, initial_board, unique_float = {}, {}, {}
    verdict["exact_hardware_mismatches"] = 0
    configurations = [("eyes",1)] + [("frames", n) for n in args.batch_frames]
    for unit, batch in configurations:
        # Prepare all eye batches before timing. The input file holds already
        # extracted ROIs. No camera, queue or artificial delay in this harness.
        workload = [(eyes, frames, np.stack([e.pixels for e in eyes]))
                    for eyes,frames in groups(frames,batch,unit=="eyes")]
        windows = args.windows if isinstance(link, StreamLink) else [None]
        for window in windows:
            if window is not None:
                link.window = window
            for iteration in range(-args.warmup, args.iterations):
                for batch_id,(eyes, frame_count, pixels) in enumerate(workload):
                    now = time.perf_counter_ns()
                    fp32, norm, model = cpu.infer(pixels)
                    cpu_ms = (time.perf_counter_ns()-now)/1e6
                    key = dict(unit=unit,batch=batch,iteration=iteration,batch_id=batch_id,credit=window,
                               requested_eyes=len(eyes),complete_frames=frame_count)
                    if iteration >= 0:
                        rows.append(dict(**key,backend="cpu",elapsed_ms=cpu_ms,cpu_normalize_ms=norm,cpu_model_ms=model,
                                         eyes=len(eyes),errors=0))
                    board = []
                    if link:
                        now = time.perf_counter_ns()
                        try:
                            board = link.infer(eyes)
                        except (OSError, RuntimeError, TimeoutError) as err:
                            rows.append(dict(**key,backend="fpga",elapsed_ms=(time.perf_counter_ns()-now)/1e6,
                                             eyes=0,errors=len(eyes),error=str(err)))
                            raise
                        fpga_ms = (time.perf_counter_ns()-now)/1e6
                        compute = sum(x.compute_cycles for x in board) / (CLOCK_HZ/1000)
                        if iteration >= 0:
                            rows.append(dict(**key,backend="fpga",elapsed_ms=fpga_ms,eyes=len(board),errors=0,
                                             compute_ms=compute,
                                             service_ms=sum(x.service_cycles for x in board)/(CLOCK_HZ/1000) if window else None,
                                             tx_wire_min_ms=EYE_TX_BYTES*len(board)*10000/BAUD,
                                             rx_wire_min_ms=EYE_RX_BYTES*len(board)*10000/BAUD,
                                             tx_write_call_ms=sum(x.write_ms for x in board) if window is not None else None,
                                             rx_read_call_ms=sum(x.read_wait_ms for x in board) if window is not None else None))
                    for i,eye in enumerate(eyes):
                        eye_key = (eye.frame_id,eye.side)
                        target = expected[eye_key]
                        exact = target / fixed.scale
                        error = np.abs(fp32[i]-exact)
                        within = bool(np.all(error <= args.atol + args.rtol*np.abs(exact)))
                        fclass, qclass = class_id(fp32[i]), class_id(target)
                        initial_cpu.setdefault(eye_key,fclass)
                        was_within, was_same_class, old_max = unique_float.get(eye_key, (True, True, 0.0))
                        unique_float[eye_key] = (was_within and within, was_same_class and fclass == qclass,
                                                 max(old_max, float(error.max())))
                        record = dict(**key,frame_id=eye.frame_id,side=eye.side,capture_ns=eye.capture_ns,
                                      label=labels[eye_key] if args.labeled else None,
                                      cpu_open=float(fp32[i,0]),cpu_closed=float(fp32[i,1]),
                                      fixed_open=int(target[0]),fixed_closed=int(target[1]),
                                      cpu_fixed_max_abs=float(error.max()),float_within_tolerance=within,
                                      float_class_matches=fclass==qclass)
                        matching = True
                        if board:
                            item = board[i]
                            matching = tuple(target)==item.logits
                            if isinstance(link,StreamLink):
                                # Existing boards may still run the firmware with a separate bias cycle.
                                check_stream_counters(item, link.lanes)
                            initial_board.setdefault(eye_key,class_id(item.logits))
                            verdict["exact_hardware_mismatches"] += not matching
                            record.update(hw_open=item.logits[0],hw_closed=item.logits[1],sample_id=item.sequence,
                                          hw_exact=matching,compute_cycles=item.compute_cycles,active_cycles=item.active_cycles,
                                          service_cycles=item.service_cycles,stall_cycles=item.stall_cycles,
                                          request_ms=item.request_ms,write_call_ms=item.write_ms,read_call_ms=item.read_wait_ms)
                        if iteration >= 0 or not matching:
                            records.append(record)
    verdict["eye_request_ms"] = describe([r["request_ms"] for r in records if "request_ms" in r and r["iteration"]>=0])
    verdict["unique_eye_count"] = len(unique_float)
    verdict["float_vs_fixed_outside_tolerance"] = sum(not v[0] for v in unique_float.values())
    verdict["float_vs_fixed_class_disagreements"] = sum(not v[1] for v in unique_float.values())
    verdict["float_vs_fixed_max_abs"] = max(v[2] for v in unique_float.values())
    if args.labeled:
        verdict["quality"] = {name:scores_labeled([labels[k] for k in keys],[prediction(k) for k in keys])
                              for name,prediction in (("cpu_fp32",initial_cpu.__getitem__),
                                                      ("fixed_reference",lambda k: class_id(expected[k])),
                                                      *([("fpga",initial_board.__getitem__)] if link else []))}


def summarize_batches(rows):
    groups = {}
    for row in rows:
        if row["errors"] or row["iteration"] < 0:
            continue
        key = (row["unit"],row["batch"],row["credit"],row["backend"])
        groups.setdefault(key,[]).append(row)
    summaries = []
    for (unit,batch,window,backend), chunk in groups.items():
        result = dict(unit=unit,batch=batch,credit=window,backend=backend,
                      eyes=sum(r["eyes"] for r in chunk),complete_frames=sum(r["complete_frames"] or 0 for r in chunk))
        for field in ("elapsed_ms","cpu_normalize_ms","cpu_model_ms","compute_ms","service_ms",
                      "tx_wire_min_ms","rx_wire_min_ms","tx_write_call_ms","rx_read_call_ms"):
            report = describe([r[field] for r in chunk if r.get(field) is not None])
            if report:
                result.update({f"{field}_{k}":v for k,v in report.items()})
        elapsed_s = sum(r["elapsed_ms"] for r in chunk)/1000
        result["eyes_per_s"] = result["eyes"]/elapsed_s
        result["complete_frames_per_s"] = result["complete_frames"]/elapsed_s if unit=="frames" else None
        compute_field = "cpu_model_ms" if backend=="cpu" else "compute_ms"
        compute_ms = sum(r[compute_field] for r in chunk)
        result["kernel_eyes_per_s"] = result["eyes"]*1000/compute_ms if compute_ms else None
        summaries.append(result)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rois", type=Path, default=FIXTURE)
    parser.add_argument("--port")
    parser.add_argument("--split-eyes", action="store_true",
                        help="Time two eyes on the host CPU, and if --port is set, CPU-left plus FPGA-right.")
    parser.add_argument("--rtl-kernel", type=Path, help="Join native left-eye output to verified right-eye scores from kernel.json")
    parser.add_argument("--board", choices=("stream",), default="stream")
    parser.add_argument("--expect-lanes", choices=(4,8), type=int)
    parser.add_argument("--batch-frames", type=int, nargs="+", choices=(1,2,3,4), default=[1,2,4])
    parser.add_argument("--windows", type=int, nargs="+", choices=(1,2), default=[1,2])
    parser.add_argument("--threads", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--atol", type=float, default=.02)
    parser.add_argument("--rtol", type=float, default=.002)
    parser.add_argument("--labeled", action="store_true", help="Use caller-supplied held-out labels. Never labels the fixture.")
    parser.add_argument("--acceptance", action="store_true", help="Requires real hardware and exact fixed logits")
    args = parser.parse_args()
    if args.iterations<1 or args.warmup<0 or not 0<=args.atol<float("inf") or not 0<=args.rtol<float("inf"):
        parser.error("Iterations must be positive. Warmup and tolerances must be finite and nonnegative.")
    if (args.acceptance or (args.expect_lanes and not args.rtl_kernel)) and not args.port:
        parser.error("Select a physical board with --port")
    if args.rtl_kernel and (not args.split_eyes or args.port):
        parser.error("--rtl-kernel requires --split-eyes without a physical --port")
    if args.split_eyes and args.labeled:
        parser.error("Use the full benchmark without --split-eyes to evaluate labeled accuracy")
    if args.split_eyes and args.threads is None:
        args.threads = 1
    args.output.mkdir(parents=True,exist_ok=False)
    batches, eyes, pairs, verdict = [], [], [], {}
    from datetime import datetime, timezone
    from source_provenance import git_provenance
    source_git = git_provenance(ROOT)
    meta = dict(status="FAIL", model_sha256=None, hardware=None, cpu=os.getenv("PROCESSOR_IDENTIFIER") or platform.processor(),
                measured_start_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(), numpy=np.__version__,
                source_revision=source_git['revision'], source_dirty=source_git['dirty'],
                source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted((ROOT/'PC').rglob('*.py'))},
                platform=platform.platform(), opencv=cv2.__version__, cpu_threads_requested=args.threads,
                precision=dict(cpu="FP32 OpenCV DNN",board="INT16/INT32/INT48" if args.port else None,reference="exact INT64 NumPy"),
                clock_hz=CLOCK_HZ if args.port else None, baud=BAUD if args.port else None,
                iterations=args.iterations,warmup=args.warmup,atol=args.atol,rtol=args.rtol,
                dataset=str(args.rois), requested_batches=args.batch_frames, requested_windows=args.windows,
                roi_acquisition="already prepared tensors; capture/ROI/batch wait are measured by accelerator_demo live CSV")
    try:
        frames = read_rois(args.rois)
        if not any(any(image is not None for image in f.eyes) for f in frames):
            raise ValueError("ROI file contains no valid eyes")
        if args.labeled and not any(any(label>=0 for label in f.labels) for f in frames):
            raise ValueError("--labeled requires independently labeled inputs")
        meta["input_sha256"] = hashlib.sha256(args.rois.read_bytes()).hexdigest()
        meta["model_sha256"] = verify_assets()
        generated = GENERATED
        meta["weights_sha256"] = json.loads((generated/"stream_assets.json").read_text())
        meta["weights_sha256"].update({name:hashlib.sha256((generated/name).read_bytes()).hexdigest()
                                      for name in ("omz_weights.hex","omz_biases.hex","omz_config.vh")})
        meta["source_frames"] = len(frames)
        meta["missing_or_invalid_input_eyes"] = sum(image is None for f in frames for image in f.eyes)
        meta["invalid_input_frames"] = sum(any(image is None for image in f.eyes) for f in frames)
        meta["input_ids_skipped"] = sum(b.id-a.id-1 for a,b in zip(frames,frames[1:]))
        cpu, fixed = NativeCPU(args.threads), FixedReference()
        meta["opencv_threads"] = cpu.threads
        with ExitStack() as stack:
            link = None
            if args.port:
                link = StreamLink(args.port)
                stack.callback(link.close)
                if args.expect_lanes is not None and link.lanes!=args.expect_lanes:
                    raise LinkError(f"Expected P{args.expect_lanes}, got P{link.lanes}")
                meta["hardware"] = dict(board="ALINX AX309 XC6SLX9-2FTG256",firmware=args.board,lanes=link.lanes,port=args.port)
            if args.rtl_kernel:
                lanes = args.expect_lanes or 8
                link = FixtureRTL(args.rtl_kernel, lanes, meta["model_sha256"])
                meta["simulation"] = dict(lanes=lanes, kernel=str(args.rtl_kernel),
                                          kernel_sha256=hashlib.sha256(args.rtl_kernel.read_bytes()).hexdigest())
            if args.split_eyes:
                verdict = compare_pairs(args, frames, cpu, fixed, link, pairs)
                meta["status"] = verdict["status"]
                print(json.dumps(verdict, indent=2))
            else:
                compare(args,frames,cpu,fixed,link,batches,eyes,verdict)
                meta["status"] = "PASS" if not verdict["exact_hardware_mismatches"] else "FAIL_EXACT_LOGITS"
    except (OSError, RuntimeError, ValueError, cv2.error, TimeoutError) as exc:
        meta["error"] = str(exc)
    finally:
        meta['measured_finish_utc'] = datetime.now(timezone.utc).isoformat()
        write_csv(args.output/"batches.csv",batches)
        write_csv(args.output/"eyes.csv",eyes)
        write_csv(args.output/"pairs.csv", pairs)
        summary = summarize_batches(batches)
        write_csv(args.output/"summary.csv",summary)
        (args.output/"report.json").write_text(json.dumps(dict(**meta,checks=verdict,summary=summary),indent=2,allow_nan=False)+"\n",
                                              encoding="utf-8")
    print(f"{meta['status']}: {args.output}" + (f" ({meta['error']})" if "error" in meta else ""))
    return 0 if meta["status"]=="PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
