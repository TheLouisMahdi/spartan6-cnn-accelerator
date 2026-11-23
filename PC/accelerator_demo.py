"""Shared CPU/FPGA ocular demonstration, with camera and deterministic offline replay."""
import argparse
from collections import deque
import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
import time

import cv2
import numpy as np

from accelerator_link import Eye, LinkError, StreamLink
from accelerator_model import FixedReference, NativeCPU, state, verify_assets
from ocular_metrics import indicator_policy, ocular_indicator, summarize, temporal_report
from pretrained_eye import ROOT, DIRECTORY, input_pixels
from blink_timing import BinocularTimer

SIDES = ("left", "right")
FIXTURE = ROOT / "RESEARCH/fixtures/replay.npz"
UNKNOWN = "UNAVAILABLE"
MAX_BATCH = 4


class ObservedBlinkTracker:
    """Completed sampled CNN state cycles; missing eyes and long gaps cancel partial cycles."""
    def __init__(self):
        self.timer=BinocularTimer()
        self.previous_ms=None
        self.result=None

    def update(self,capture_ns,states):
        stamp=(capture_ns//1_000_000)&0xffffffff
        if stamp!=self.previous_ms:
            scores=[0. if s=='OPEN' else 1. if s=='CLOSED' else None for s in states]
            self.result=self.timer.update(*scores,stamp)
            self.previous_ms=stamp
        return self.result


@dataclass(frozen=True)
class Frame:
    id: int
    capture_ns: int
    eyes: tuple
    ready_ns: int = 0
    preprocessing_ms: float = 0.0
    labels: tuple = (-1, -1)
    preview: object = None
    boxes: object = None
    adjustment: object = None


def read_rois(path):
    with np.load(path, allow_pickle=False) as data:
        ids, stamps, pixels, valid = (data[k] for k in ("frame_id", "capture_ns", "pixels", "valid"))
        labels = data["labels"] if "labels" in data else np.full((len(ids), 2), -1, np.int8)
    n = len(ids)
    if (not n or ids.shape != (n,) or stamps.shape != (n,) or ids.dtype.kind not in "ui"
            or stamps.dtype.kind not in "ui" or np.any(ids < 0) or np.any(ids > 0xFFFFFFFF)
            or np.any(stamps < 0) or np.any(ids[1:] <= ids[:-1]) or np.any(stamps[1:] <= stamps[:-1])
            or pixels.shape != (n, 2, 3, 32, 32) or pixels.dtype != np.uint8
            or valid.shape != (n, 2) or valid.dtype != np.bool_
            or labels.shape != (n, 2) or labels.dtype.kind not in "iu"
            or not np.isin(labels, [-1, 0, 1]).all() or np.any((labels >= 0) & ~valid)):
        raise ValueError("Invalid ROI file: expected strictly increasing frame IDs and timestamps, two 3x32x32 uint8 crops per frame, a validity mask and optional binary labels.")
    return [Frame(int(ids[i]), int(stamps[i]), tuple(pixels[i,s] if valid[i,s] else None for s in (0,1)),
                  labels=tuple(map(int, labels[i]))) for i in range(n)]


def replay_batches(frames, limit):
    batch = []
    for frame in frames:
        batch.append(replace(frame, ready_ns=time.perf_counter_ns()))
        if len(batch) == limit:
            yield batch
            batch = []
    if batch:
        yield batch


def collect_batch(first, get, limit, wait_s, clock=time.perf_counter):
    """Return a partial batch on the deadline measured from the first ready ROI."""
    batch = [first]
    deadline = first.ready_ns / 1e9 + wait_s
    while len(batch) < limit:
        left = deadline-clock()
        if left <= 0:
            break
        try:
            following = get(left)
        except Empty:
            break
        batch.append(following)
        if clock() >= deadline:
            break
    return batch


class ImageSource:
    """One reusable landmarker/capture owner for webcam and encoded video."""
    def __init__(self, camera=None, video=None, preview=False, supervisor=None,square_roi=False,adjustment=None):
        self.camera, self.video, self.preview = camera, video, preview
        self.supervisor=supervisor
        self.square_roi=square_roi
        self.adjustment=adjustment

    def frames(self, stop=None):
        from capture import MODEL_PATH, color_eye_rois, mp, vision
        if not MODEL_PATH.is_file():
            raise FileNotFoundError("Missing Face Landmarker asset. Run Setup-Windows.ps1 -CameraAssets.")
        # Collected from: Google AI Edge Face Landmarker for Python — https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_facial_transformation_matrixes=self.adjustment is not None)
        if self.video is None:
            import sys
            cap = cv2.VideoCapture(self.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        else:
            cap = cv2.VideoCapture(str(self.video))
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video source {self.video if self.video else self.camera}")
            previous, mp_ms, first_ns, index = -1, -1, None, 0
            with vision.FaceLandmarker.create_from_options(options) as landmarker:
                while stop is None or not stop.is_set():
                    ok, bgr = cap.read()
                    now = time.perf_counter_ns()
                    if not ok:
                        if self.video is None:
                            raise RuntimeError("Camera read failed")
                        if not index:
                            raise RuntimeError("Video has no decodable frames")
                        break
                    if self.video is None:
                        stamp = now
                    else:
                        stamp = round(cap.get(cv2.CAP_PROP_POS_MSEC)*1e6)
                        if stamp <= previous:
                            raise ValueError("Nonmonotonic video timestamps. Use an ROI NPZ with original timestamps.")
                    previous = stamp
                    first_ns = stamp if first_ns is None else first_ns
                    mp_ms = max(mp_ms+1, (stamp-first_ns)//1_000_000)
                    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), mp_ms)
                    adjustment=None
                    if self.adjustment:
                        rois,boxes,adjustment=self.adjustment.extract(bgr,result)
                    else:
                        rois, boxes = color_eye_rois(bgr, result.face_landmarks[0], return_boxes=True,square=self.square_roi) if result.face_landmarks else ({}, {})
                    pixels = tuple(input_pixels(rois[side]) if side in rois else None for side in SIDES)
                    ready = time.perf_counter_ns()
                    frame=Frame(index, stamp, pixels, ready, (ready-now)/1e6,
                                preview=bgr if self.preview else None, boxes=boxes,adjustment=adjustment)
                    if self.supervisor:
                        self.supervisor.observe(frame,bgr)
                    yield frame
                    index += 1
        finally:
            cap.release()


class LiveSource:
    """Bounded latest-frame queue; skipped frame IDs carry drop evidence."""
    def __init__(self, source):
        self.source = source
        self.pending = Queue(maxsize=1)
        self.stop = Event()
        self.error = None
        self.dropped = 0
        self.thread = Thread(target=self.produce, daemon=True, name="camera-roi")

    def produce(self):
        try:
            for frame in self.source.frames(self.stop):
                try:
                    self.pending.put_nowait(frame)
                except Full:
                    try:
                        self.pending.get_nowait()
                        self.dropped += 1
                    except Empty:
                        pass
                    self.pending.put_nowait(frame)
        except Exception as exc:
            self.error = exc
            self.stop.set()

    def get(self, seconds):
        return self.pending.get(timeout=seconds)

    def batches(self, limit, wait_s):
        self.thread.start()
        try:
            while not self.stop.is_set():
                try:
                    first = self.get(0.04)
                except Empty:
                    # Keep the GUI responsive during camera startup.
                    if self.source.preview and cv2.waitKey(1) & 255 in (27, ord("q")):
                        break
                    continue
                yield collect_batch(first, self.get, limit, wait_s)
            if self.error:
                raise self.error
        finally:
            self.stop.set()
            self.thread.join(timeout=2)


@dataclass
class Inference:
    scores: dict
    cpu_normalize_ms: float | None = None
    cpu_model_ms: float | None = None
    hardware: dict | None = None
    cpu_scores: dict | None = None
    cpu_request_ms: float | None = None
    fpga_request_ms: float | None = None


def infer_split_frame(frame, cpu, link):
    """Dispatch one eye per device and merge scores using frame and side identity."""
    left, right = frame.eyes
    result = Inference({}, hardware={}, cpu_scores={})
    worker = cpu.executor.submit(cpu.infer, left[None]) if left is not None else None
    try:
        if right is not None:
            eye = Eye(frame.id, frame.capture_ns, 1, right)
            started = time.perf_counter_ns()
            reply, = link.infer([eye])
            result.fpga_request_ms = (time.perf_counter_ns() - started) / 1e6
            key = (frame.id, 1)
            result.hardware[key] = reply
            result.scores[key] = np.asarray(reply.logits) / (1 << 14)
    finally:
        if worker is not None:
            logits, result.cpu_normalize_ms, result.cpu_model_ms = worker.result()
            result.cpu_request_ms = result.cpu_normalize_ms + result.cpu_model_ms
            key = (frame.id, 0)
            result.cpu_scores[key] = result.scores[key] = logits[0]
    return result


def infer_frames(frames, cpu, link, fixed=None):
    eyes = [Eye(f.id, f.capture_ns, i, pixels) for f in frames
            for i, pixels in enumerate(f.eyes) if pixels is not None]
    if not eyes:
        return Inference({})
    if link is not None:
        cpu_scores = normalize = model_ms = cpu_request = None
        future=None
        if cpu is not None:
            started = time.perf_counter_ns()
            pixels = np.stack([eye.pixels for eye in eyes])
            if getattr(cpu,'backend',None)=='cortex-a9-neon':
                future=cpu.executor.submit(cpu.infer,pixels)
            else:
                native, normalize, model_ms = cpu.infer(pixels)
                cpu_request = (time.perf_counter_ns()-started)/1e6
                cpu_scores = dict(zip(((eye.frame_id, eye.side) for eye in eyes), native))
        started = time.perf_counter_ns()
        hardware = {(result.eye.frame_id, result.eye.side): result for result in link.infer(eyes)}
        fpga_request = (time.perf_counter_ns()-started)/1e6
        if future is not None:
            native,normalize,model_ms=future.result()
            cpu_request=normalize+model_ms
            cpu_scores=dict(zip(((eye.frame_id,eye.side) for eye in eyes),native))
        scale = float(1 << 14)
        return Inference({key: np.asarray(value.logits) / scale for key, value in hardware.items()},
                         cpu_normalize_ms=normalize, cpu_model_ms=model_ms, hardware=hardware,
                         cpu_scores=cpu_scores, cpu_request_ms=cpu_request, fpga_request_ms=fpga_request)
    started = time.perf_counter_ns()
    pixels = np.stack([eye.pixels for eye in eyes])
    if fixed is None:
        scores, normalize, model_ms = cpu.infer(pixels)
    else:
        t0 = time.perf_counter_ns()
        scores = fixed.logits(pixels).astype(np.float64)/fixed.scale
        model_ms = (time.perf_counter_ns()-t0)/1e6
        normalize = None
    mapped=dict(zip(((eye.frame_id, eye.side) for eye in eyes), scores))
    return Inference(mapped, normalize, model_ms, cpu_scores=mapped,
                     cpu_request_ms=(time.perf_counter_ns()-started)/1e6)


class RollingOcular:
    def __init__(self, policy=None):
        self.policy = policy or indicator_policy()
        self.rows = deque()
        self.joint = deque()
        self.first_ms = None
        self.last_id = None

    def _append(self, timestamp, left, right):
        self.rows.append({"t_ms": timestamp, "left_state": left, "right_state": right})
        joint = UNKNOWN if UNKNOWN in (left, right) else "CLOSED" if left == right == "CLOSED" else "OPEN"
        self.joint.append({"t_ms": timestamp, "left_state": joint, "right_state": joint})

    def update(self, frame, states):
        stamp = frame.capture_ns/1e6
        if self.last_id is not None and frame.id != self.last_id+1:
            self._append((self.rows[-1]["t_ms"]+stamp)/2, UNKNOWN, UNKNOWN)
        self._append(stamp, *states)
        self.last_id = frame.id
        self.first_ms = stamp if self.first_ms is None else self.first_ms
        begin = max(self.first_ms, stamp-self.policy["window_ms"])
        while len(self.rows)>1 and self.rows[1]["t_ms"]<=begin:
            self.rows.popleft()
            self.joint.popleft()
        summary = summarize(list(self.joint), start_ms=begin, end_ms=stamp)["eyes"]["left"]
        latest_closure = next((run["duration_ms"] for run in reversed(summary["observed_closures"])
                               if run["end_ms"] == stamp), 0)
        if states != ("CLOSED", "CLOSED"):
            latest_closure = 0
        indicator = ocular_indicator(summary["coverage_fraction"], summary["observed_ms"], summary["closed_fraction"],
            summary["longest_observed_closure_ms"], full_window=stamp-self.first_ms>=self.policy["window_ms"], policy=self.policy)
        return dict(coverage=summary["coverage_fraction"], closed_fraction=summary["closed_fraction"],
                    closure_ms=latest_closure, window_blinks=summary["blink_count"],
                    alert=indicator if UNKNOWN not in states else "UNKNOWN")


def show(frame, row, mode, presentation):
    if not presentation.window_initialized:
        cv2.namedWindow('AX309 ocular monitor',cv2.WINDOW_NORMAL)
        cv2.resizeWindow('AX309 ocular monitor',1200,690)
        presentation.window_initialized=True
    cv2.imshow("AX309 ocular monitor", presentation.render(frame, row, mode))
    key=cv2.waitKey(1)&255
    if key==ord('d') and presentation.supervisor:
        presentation.supervisor.start()
    return key in (27,ord('q'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "fpga"))
    parser.add_argument("--port")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int)
    source.add_argument("--video", type=Path)
    source.add_argument("--rois", type=Path)
    parser.add_argument("--batch", type=int, choices=range(1, MAX_BATCH+1), default=2)
    parser.add_argument("--wait-ms", type=float, default=35)
    parser.add_argument("--max-age-ms", type=float, default=250)
    parser.add_argument("--unknown-margin", type=float, default=0)
    parser.add_argument("--policy", type=Path, help="Experimental ocular thresholds JSON")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--compare-cpu", action="store_true", help="Run native CPU and FPGA on the same frame; requires --batch 1.")
    parser.add_argument('--cpu-target',choices=('native','cortex-a9'),default='native')
    parser.add_argument('--split-eyes', action='store_true', help='Run the left eye on A9 and the right eye on P8 concurrently.')
    parser.add_argument('--arm-directory',type=Path)
    parser.add_argument('--adjustment-profile',type=Path)
    parser.add_argument('--camera-key',default='camera-index-0')
    parser.add_argument('--collect-face',type=Path,help='Guided local eye-state collection; D starts the timed protocol.')
    parser.add_argument('--square-roi',action='store_true',help='Square eye crop without aspect-ratio distortion.')
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.backend == "fpga" and (not args.port or args.fixed)) or (args.backend == "cpu" and args.port):
        parser.error("FPGA mode needs --port. --fixed is the CPU reference mode.")
    if args.compare_cpu and (args.backend != 'fpga' or args.batch != 1):
        parser.error('--compare-cpu requires FPGA mode and --batch 1 for paired-frame timing.')
    if args.cpu_target=='cortex-a9' and (not args.arm_directory or args.fixed or not args.compare_cpu):
        parser.error('Cortex-A9 comparison requires --compare-cpu and --arm-directory, without --fixed.')
    if args.split_eyes and args.cpu_target != 'cortex-a9':
        parser.error('--split-eyes requires --cpu-target cortex-a9')
    if not 0 <= args.wait_ms <= 250 or not 0 < args.max_age_ms <= 2000 or not 0 <= args.unknown_margin < float("inf"):
        parser.error("Invalid wait, freshness or confidence threshold")
    live = args.camera is not None
    if live and args.output is None:
        args.output = ROOT/"RESULTS/runs"/f"live-{args.backend}-{time.time_ns()}.csv"
    camera = None
    stream = None
    link = None
    batches = None
    cpu = None
    rolling = RollingOcular(json.loads(args.policy.read_text()) if args.policy else None)
    totals = {"frames": 0, "invalid_frames": 0, "stale_frames": 0, "dropped_before_inference": 0, "failures": 0}
    writer = None
    mode = "CPU fixed reference" if args.fixed else "CPU FP32"
    observations = []
    blink_trackers={name:ObservedBlinkTracker() for name in ('cpu','fpga','hybrid')}
    from live_view import LivePresentation
    supervisor=None
    if args.collect_face:
        if not live:
            parser.error('--collect-face requires a live camera')
        from face_supervision import FaceSupervision
        supervisor=FaceSupervision(args.collect_face)
    presentation = LivePresentation(supervisor)
    try:
        model_id = verify_assets()
        adjustment=None
        if args.adjustment_profile:
            from adjustment import Adjustment
            adjustment=Adjustment(args.adjustment_profile,args.camera_key)
        if live:
            camera = LiveSource(ImageSource(camera=args.camera, preview=not args.headless,supervisor=supervisor,square_roi=args.square_roi,adjustment=adjustment))
            batches = camera.batches(args.batch, args.wait_ms/1000)
        elif args.video:
            batches = replay_batches(ImageSource(video=args.video,square_roi=args.square_roi).frames(), args.batch)
        else:
            batches = replay_batches(read_rois(args.rois or FIXTURE), args.batch)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            stream = args.output.open("x", encoding="utf-8", newline="", buffering=1)
        fixed = FixedReference() if args.fixed else None
        if args.cpu_target=='cortex-a9':
            from cortex_a9 import CortexA9
            cpu=CortexA9(args.arm_directory)
        else:
            cpu = NativeCPU(args.threads) if (args.backend == "cpu" and fixed is None) or args.compare_cpu else None
        if args.backend == "fpga":
            link = StreamLink(args.port)
            if args.split_eyes and link.lanes != 8:
                raise ValueError('Split-eye mode requires the P8 bitstream')
            mode = f"FPGA P{link.lanes} fixed"
            if (DIRECTORY/'personal_training.json').is_file():
                mode=f'FPGA P{link.lanes} / {model_id[:8]}'
        print(f"{mode} | model {model_id[:8]} | batch {args.batch}", flush=True)
        last_id = -1
        quit_requested = False
        for number, batch in enumerate(batches):
            t0 = time.perf_counter_ns()
            eligible = [f for f in batch if not live or (t0-f.capture_ns)/1e6 <= args.max_age_ms]
            error = None
            try:
                if args.split_eyes:
                    result = infer_split_frame(eligible[0], cpu, link) if eligible else Inference({})
                else:
                    result = infer_frames(eligible, cpu, link, fixed)
            except (LinkError, OSError, ValueError, cv2.error) as exc:
                error = str(exc)
                result = Inference({})
                totals["failures"] += 1
            done = time.perf_counter_ns()
            for f in batch:
                gap = f.id-last_id-1
                last_id = f.id
                previous_age = (done-f.capture_ns)/1e6 if live else None
                stale = live and previous_age > args.max_age_ms
                scores = [result.scores.get((f.id, i)) for i in range(2)]
                states = tuple(UNKNOWN if stale else state(logit, args.unknown_margin) for logit in scores)
                summary = rolling.update(f, states)
                totals["frames"] += 1
                totals["stale_frames"] += bool(stale)
                totals["invalid_frames"] += UNKNOWN in states
                frame_record = dict(t_ms=f.capture_ns/1e6, left_state=states[0], right_state=states[1])
                if not live:
                    observations.append(frame_record)
                row = dict(batch=number, frame_id=f.id, capture_ns=f.capture_ns,
                           left_state=states[0], right_state=states[1], frame_age_ms=previous_age,
                           frame_gap=gap, stale=bool(stale), error=error, backend=mode,
                           preprocessing_ms=f.preprocessing_ms, queue_ms=(t0-f.ready_ns)/1e6,
                           inference_envelope_ms=(done-t0)/1e6, cpu_normalize_batch_ms=result.cpu_normalize_ms,
                           cpu_model_batch_ms=result.cpu_model_ms, **summary)
                row.update(cpu_request_batch_ms=result.cpu_request_ms, fpga_request_batch_ms=result.fpga_request_ms,
                           compared_eyes=sum(image is not None for image in f.eyes),
                           cpu_threads=cpu.threads if cpu else None,
                           cpu_target=args.cpu_target,
                           cpu_timing_kind=getattr(cpu,'timing_kind','MEASURED_HOST'),
                           cpu_emulator_host_ms=getattr(cpu,'last_host_ms',None) if result.cpu_scores else None,
                           cpu_frequency_hz=800000000 if args.cpu_target=='cortex-a9' else None)
                row['adjustment']=json.dumps(f.adjustment,allow_nan=False) if f.adjustment else None
                frame_hardware=[(result.hardware or {}).get((f.id,i)) for i in range(2)]
                row['fpga_kernel_batch_ms']=sum(eye.compute_cycles for eye in frame_hardware if eye)/50000 if any(frame_hardware) else None
                row['split_eyes'] = args.split_eyes
                if args.split_eyes:
                    paired = all(eye is not None for eye in f.eyes) and not stale and not error
                    row['cpu_only_pair_estimate_ms'] = result.cpu_model_ms * 2 if paired else None
                    row['hybrid_pair_estimate_ms'] = max(result.cpu_model_ms, row['fpga_kernel_batch_ms']) if paired else None
                for i, side in enumerate(SIDES):
                    eye = (result.hardware or {}).get((f.id, i))
                    row[side+"_compute_cycles"] = eye.compute_cycles if eye else None
                    row[side+"_service_cycles"] = eye.service_cycles if eye else None
                    row[side+"_sample_id"] = eye.sequence if eye else None
                    row[side+"_logits"] = scores[i].tolist() if scores[i] is not None else None
                    native = (result.cpu_scores or {}).get((f.id,i))
                    row['cpu_'+side+'_state']=state(native,args.unknown_margin) if not stale else UNKNOWN
                    row['cpu_'+side+'_logits']=native.tolist() if native is not None else None
                sources = [('hybrid',states)] if args.split_eyes else [('fpga',states),('cpu',tuple(row['cpu_'+side+'_state'] for side in SIDES))]
                for backend,values in sources:
                    timing=blink_trackers[backend].update(f.capture_ns,values)
                    row[backend+'_observed_blinks']=timing.count-timing.long_count
                    row[backend+'_long_closures']=timing.long_count
                    row[backend+'_last_closure_ms']=timing.last_duration_ms
                    row[backend+'_blink_event']=timing.event and timing.last_duration_ms<600
                if stream:
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                elif not live:
                    print(json.dumps(row, allow_nan=False))
            if error:
                raise LinkError(f"{mode} unavailable: {error}")
            if live and batch[-1].preview is not None:
                quit_requested = show(batch[-1], row, mode, presentation)
            if quit_requested:
                break
        if args.output and not live:
            with args.output.with_suffix(".ocular.json").open("x", encoding="utf-8") as report:
                json.dump(temporal_report(observations, rolling.policy), report, indent=2, allow_nan=False)
        return 0
    except (OSError, LinkError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"UNAVAILABLE: {exc}", flush=True)
        return 1
    finally:
        if batches is not None:
            batches.close()
        if camera:
            totals["dropped_before_inference"] = camera.dropped
        if link:
            link.close()
        if cpu is not None and getattr(cpu,'backend',None)=='cortex-a9-neon':
            cpu.close()
        if stream:
            stream.close()
        if live and not args.headless:
            cv2.destroyAllWindows()
        print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
