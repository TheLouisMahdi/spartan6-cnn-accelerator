"""Shared CPU/FPGA ocular demonstration, with camera and deterministic offline replay."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path
from queue import Empty, Full, Queue
import sys
from threading import Event, Thread
import time
from urllib.parse import urlsplit

import cv2
import numpy as np

from accelerator_link import Eye, LinkError, StreamLink
from accelerator_model import FixedReference, NativeCPU, state, verify_assets
from ocular_metrics import indicator_policy, ocular_indicator, summarize, temporal_report
from pretrained_eye import ROOT, DIRECTORY, input_pixels
from blink_timing import BinocularTimer

SIDES = ("left", "right")
FIXTURE = ROOT / "RESULTS/fixtures/replay.npz"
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
    supported_closures: tuple = (False, False)
    eye_readings: tuple = (None, None)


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
    def __init__(self, camera=None, video=None, preview=False, supervisor=None,square_roi=None,adjustment=None,
                 camera_url=None):
        self.camera, self.video, self.preview = camera, video, preview
        self.camera_url = camera_url
        self.supervisor=supervisor
        # Live crops preserve eyelid geometry when resized to the square CNN input.
        # Video replay retains its selected preprocessing for reproducibility.
        self.square_roi = video is None if square_roi is None else square_roi
        self.adjustment=adjustment

    def open_capture(self):
        if self.camera_url is not None:
            cap = cv2.VideoCapture(self.camera_url, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
        elif self.video is None:
            cap = cv2.VideoCapture(self.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        else:
            cap = cv2.VideoCapture(str(self.video))
        if not cap.isOpened():
            cap.release()
            source = "IP camera stream" if self.camera_url is not None else self.video or self.camera
            raise RuntimeError(f"Could not open video source {source}")
        return cap

    def frames(self, stop=None):
        from capture import MODEL_PATH, color_eye_rois, eye_readings, supported_closures
        if not MODEL_PATH.is_file():
            raise FileNotFoundError("Missing Face Landmarker asset. Run Setup-Windows.ps1 -CameraAssets.")
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        # Collected from: Google AI Edge Face Landmarker for Python — https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_face_blendshapes=self.video is None,
            output_facial_transformation_matrixes=self.adjustment is not None)
        cap = self.open_capture()
        try:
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
                    readings = (None, None)
                    if self.video is None and rois and result.face_blendshapes:
                        measured = eye_readings(bgr, result.face_landmarks[0], result.face_blendshapes[0])
                        readings = tuple(reading if side in rois else None for side, reading in zip(SIDES, measured))
                    ready = time.perf_counter_ns()
                    frame=Frame(index, stamp, pixels, ready, (ready-now)/1e6,
                                preview=bgr if self.preview else None, boxes=boxes, adjustment=adjustment,
                                supported_closures=supported_closures(readings), eye_readings=readings)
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
    cpu_start_ns: int | None = None
    cpu_end_ns: int | None = None


def timed_cpu(cpu, pixels):
    started = time.perf_counter_ns()
    values = cpu.infer(pixels)
    return values, started, time.perf_counter_ns()


def infer_split_frame(frame, cpu, link, executor=None):
    """Dispatch one eye per device and merge scores using frame and side identity."""
    left, right = frame.eyes
    result = Inference({}, hardware={}, cpu_scores={})
    worker = (executor or cpu.executor).submit(timed_cpu, cpu, left[None]) if left is not None else None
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
            timings, result.cpu_start_ns, result.cpu_end_ns = worker.result()
            logits, result.cpu_normalize_ms, result.cpu_model_ms = timings
            result.cpu_request_ms = result.cpu_normalize_ms + result.cpu_model_ms
            key = (frame.id, 0)
            result.cpu_scores[key] = result.scores[key] = logits[0]
    return result


def eye_decision(frame, result, unknown_margin=0, stale=False):
    cnn_states = tuple(UNKNOWN if stale else state(result.scores.get((frame.id, side)), unknown_margin)
                       for side in (0, 1))
    states = tuple("CLOSED" if cnn == "OPEN" and supported else cnn
                   for cnn, supported in zip(cnn_states, frame.supported_closures))
    return states, None if UNKNOWN in states else states.count("CLOSED")


def infer_frames(frames, cpu, link, fixed=None, *, concurrent_cpu=None):
    eyes = [Eye(f.id, f.capture_ns, i, pixels) for f in frames
            for i, pixels in enumerate(f.eyes) if pixels is not None]
    if not eyes:
        return Inference({})
    if link is not None:
        cpu_scores = normalize = model_ms = cpu_request = None
        future = cpu_start = cpu_end = None
        cortex = getattr(cpu, 'backend', None) == 'cortex-a9-neon'
        if cpu is not None:
            pixels = np.stack([eye.pixels for eye in eyes])
            executor = concurrent_cpu or (cpu.executor if cortex else None)
            if executor is not None:
                future = executor.submit(timed_cpu, cpu, pixels)
            else:
                (native, normalize, model_ms), cpu_start, cpu_end = timed_cpu(cpu, pixels)
                cpu_request = (cpu_end-cpu_start)/1e6
                cpu_scores = dict(zip(((eye.frame_id, eye.side) for eye in eyes), native))
        started = time.perf_counter_ns()
        hardware = {(result.eye.frame_id, result.eye.side): result for result in link.infer(eyes)}
        fpga_request = (time.perf_counter_ns()-started)/1e6
        if future is not None:
            (native, normalize, model_ms), cpu_start, cpu_end = future.result()
            cpu_request = normalize + model_ms if cortex else (cpu_end-cpu_start)/1e6
            cpu_scores=dict(zip(((eye.frame_id,eye.side) for eye in eyes),native))
        scale = float(1 << 14)
        return Inference({key: np.asarray(value.logits) / scale for key, value in hardware.items()},
                         cpu_normalize_ms=normalize, cpu_model_ms=model_ms, hardware=hardware,
                         cpu_scores=cpu_scores, cpu_request_ms=cpu_request, fpga_request_ms=fpga_request,
                         cpu_start_ns=cpu_start, cpu_end_ns=cpu_end)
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
    def __init__(self, policy=None, *, sampled_live=False, exhibit=False):
        self.policy = policy or indicator_policy()
        self.sampled_live = sampled_live
        self.exhibition = json.loads((ROOT / "config/fatigue.json").read_text()) if exhibit else None
        if exhibit:
            from live_ocular import ExhibitionFatigue, FatigueTrend, LiveAperture
            self.aperture = LiveAperture()
            self.trend = FatigueTrend(self.exhibition)
            self.fatigue = ExhibitionFatigue(self.exhibition)
        self.window_ms = (self.exhibition or self.policy)["window_ms"]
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
        visible = UNKNOWN not in states
        if self.exhibition is not None and visible and self.fatigue.starts_new_session(stamp):
            self.rows.clear()
            self.joint.clear()
            self.first_ms = None
        # Live capture intentionally keeps the newest frame. The metric already
        # excludes intervals longer than 250 ms and unavailable endpoints.
        if not self.sampled_live and self.last_id is not None and frame.id != self.last_id+1:
            self._append((self.rows[-1]["t_ms"]+stamp)/2, UNKNOWN, UNKNOWN)
        self._append(stamp, *states)
        self.last_id = frame.id
        self.first_ms = stamp if self.first_ms is None else self.first_ms
        begin = max(self.first_ms, stamp-self.window_ms)
        while len(self.rows)>1 and self.rows[1]["t_ms"]<=begin:
            self.rows.popleft()
            self.joint.popleft()
        summary = summarize(list(self.joint), start_ms=begin, end_ms=stamp)["eyes"]["left"]
        latest_closure = next((run["duration_ms"] for run in reversed(summary["observed_closures"])
                               if run["end_ms"] == stamp), 0)
        if states != ("CLOSED", "CLOSED"):
            latest_closure = 0
        result = dict(coverage=summary["coverage_fraction"], closed_fraction=summary["closed_fraction"],
                      closure_ms=latest_closure, window_blinks=summary["blink_count"])
        if self.exhibition is not None:
            previous_session = self.aperture.first
            metrics = self.aperture.update(stamp, frame.eye_readings, states)
            if self.aperture.first != previous_session:
                self.trend.reset()
            trend = self.trend.update(stamp, metrics["fatigue_index"])
            verdict = self.fatigue.update(stamp, visible, summary, latest_closure)
            return dict(result, fatigue=verdict, fatigue_trend=trend, **metrics)
        remaining = max(0, self.policy["window_ms"] - (stamp - self.first_ms))
        indicator = ocular_indicator(summary["coverage_fraction"], summary["observed_ms"], summary["closed_fraction"],
            summary["longest_observed_closure_ms"], full_window=remaining == 0, policy=self.policy)
        return dict(result, warmup_ms=remaining,
                    alert=indicator if UNKNOWN not in states else "UNKNOWN")


def show(frame, row, mode, presentation):
    window = "AX309 fatigue monitor"
    if not presentation.window_initialized:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window, 1150, 670)
        presentation.window_initialized=True
    cv2.imshow(window, presentation.render(frame, row, mode))
    presentation.developer.show(row)
    key=cv2.waitKey(1)&255
    if key==ord('d') and presentation.supervisor:
        presentation.supervisor.start()
    if key == ord('f'):
        presentation.fullscreen = not presentation.fullscreen
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if presentation.fullscreen else cv2.WINDOW_NORMAL)
    if key == ord('t'):
        presentation.developer.toggle()
    if row.get("run_mode") is not None and ord('1') <= key <= ord('4'):
        presentation.requested_mode = key - ord('0')
    return key in (27,ord('q')) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "fpga"))
    parser.add_argument("--port")
    parser.add_argument("--transport", choices=("uart", "jtag"), default="uart")
    parser.add_argument("--jtag-frequency", type=int, default=12_000_000)
    parser.add_argument("--mode", type=int, choices=(1, 2, 3, 4), default=4)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int)
    source.add_argument("--camera-url", help="Direct HTTP, HTTPS or RTSP camera stream URL")
    source.add_argument("--video", type=Path)
    source.add_argument("--rois", type=Path)
    parser.add_argument("--batch", type=int, choices=range(1, MAX_BATCH+1))
    parser.add_argument("--wait-ms", type=float, default=35)
    parser.add_argument("--max-age-ms", type=float, default=250)
    parser.add_argument("--unknown-margin", type=float, default=0)
    parser.add_argument("--policy", type=Path, help="Experimental ocular thresholds JSON")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--compare-cpu", action="store_true", help="Run native CPU and FPGA on the same frame; requires --batch 1.")
    parser.add_argument('--cpu-target',choices=('native','cortex-a9'),default='native')
    parser.add_argument('--split-eyes', action='store_true', help='Run the left eye on the CPU and the right eye on the FPGA concurrently.')
    parser.add_argument('--arm-directory',type=Path)
    parser.add_argument('--adjustment-profile',type=Path)
    parser.add_argument('--camera-key',default='camera-index-0')
    parser.add_argument('--collect-face',type=Path,help='Guided local eye-state collection; D starts the timed protocol.')
    parser.add_argument('--square-roi',action='store_true',help='Use the live square-crop geometry for video replay.')
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--dev-tools", action="store_true", help="Open the live timing and chart window")
    parser.add_argument("--standby", action="store_true", help="Keep the camera and optional FPGA connected without inference")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output", type=Path)
    output.add_argument("--no-log", action="store_true", help="Disable the automatic live CSV")
    args = parser.parse_args()
    if args.camera_url is not None:
        try:
            url = urlsplit(args.camera_url)
            if url.scheme not in ("http", "https", "rtsp") or not url.hostname or url.port == 0:
                raise ValueError
        except ValueError:
            parser.error("--camera-url must be a direct HTTP, HTTPS or RTSP video stream")
    live = args.camera is not None or args.camera_url is not None
    if args.backend == "fpga" and ((args.transport == "uart") != bool(args.port) or args.fixed):
        parser.error("UART requires --port. JTAG uses the Xilinx programmer.")
    if args.backend == "cpu" and (args.port or args.transport != "uart"):
        parser.error("Transport options require the FPGA backend.")

    def board_link():
        if args.transport == "jtag":
            from jtag_link import JtagLink
            return JtagLink(args.jtag_frequency)
        return StreamLink(args.port)

    if args.dev_tools and (not live or args.headless or args.standby):
        parser.error("--dev-tools needs a visible live camera session")
    if args.standby:
        if not live or args.output or args.compare_cpu or args.split_eyes or args.collect_face:
            parser.error("--standby needs a camera source and runs without recording or inference")
        board = None
        try:
            if args.backend == "fpga":
                board = board_link()
                print(f"Board connected | P{board.lanes} | {args.port or 'JTAG'} | standby", flush=True)
            cap = ImageSource(camera=args.camera, camera_url=args.camera_url).open_capture()
            try:
                ok, _ = cap.read()
                if not ok:
                    raise RuntimeError("Camera returned no frames")
                print("Camera connected | standby", flush=True)
                while cap.grab():
                    pass
                raise RuntimeError("Camera stream disconnected")
            finally:
                cap.release()
        except KeyboardInterrupt:
            return 0
        except (OSError, RuntimeError, cv2.error) as exc:
            print(f"UNAVAILABLE: {exc}", flush=True)
            return 1
        finally:
            if board is not None:
                board.close()
    controlled = live and args.backend == "fpga" and args.transport == "jtag"
    if args.batch is None:
        args.batch = 1 if args.split_eyes or controlled else 2
    if controlled and (args.batch != 1 or args.compare_cpu or args.split_eyes or args.cpu_target != "native"):
        parser.error("The four JTAG modes select inference automatically and use one frame per request.")
    if args.compare_cpu and (args.backend != 'fpga' or args.batch != 1):
        parser.error('--compare-cpu requires FPGA mode and --batch 1 for paired-frame timing.')
    if args.cpu_target=='cortex-a9' and (not args.arm_directory or args.fixed or not (args.compare_cpu or args.split_eyes)):
        parser.error('Cortex-A9 requires --arm-directory with --compare-cpu or --split-eyes, without --fixed.')
    if args.split_eyes and (args.backend != 'fpga' or args.batch != 1):
        parser.error('--split-eyes requires FPGA mode and one frame per request (--batch 1).')
    if not 0 <= args.wait_ms <= 250 or not 0 < args.max_age_ms <= 2000 or not 0 <= args.unknown_margin < float("inf"):
        parser.error("Invalid wait, freshness or confidence threshold")
    if live and args.output is None and not args.no_log:
        args.output = ROOT/"RESULTS/runs"/f"live-{args.backend}-{time.time_ns()}.csv"
    camera = None
    stream = None
    link = None
    batches = None
    cpu = None
    split_worker = None
    exhibit = live and args.backend == "fpga" and (args.split_eyes or not args.compare_cpu)
    rolling = RollingOcular(json.loads(args.policy.read_text()) if args.policy else None,
                            sampled_live=live, exhibit=exhibit)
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
    presentation = LivePresentation(supervisor, dev_tools=args.dev_tools)
    active_mode = None
    next_panel_scan = 0
    last_pipeline_ms = None
    last_keys = 0
    try:
        model_id = verify_assets()
        adjustment=None
        if args.adjustment_profile:
            from adjustment import Adjustment
            adjustment=Adjustment(args.adjustment_profile,args.camera_key)
        if live:
            camera = LiveSource(ImageSource(camera=args.camera, camera_url=args.camera_url,
                                            preview=not args.headless, supervisor=supervisor,
                                            adjustment=adjustment))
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
            cpu = NativeCPU(args.threads) if (args.backend == "cpu" and fixed is None) or args.compare_cpu or args.split_eyes else None
            if args.split_eyes:
                split_worker = ThreadPoolExecutor(max_workers=1)
        if args.backend == "fpga":
            link = board_link()
            if controlled:
                active_mode = args.mode
            mode = f"FPGA P{link.lanes} {args.transport.upper()}"
            if (DIRECTORY/'personal_training.json').is_file():
                mode=f'FPGA P{link.lanes} / {model_id[:8]}'
            if args.split_eyes:
                mode = f"CPU + {mode}"
        print(f"{mode} | model {model_id[:8]} | batch {args.batch}", flush=True)
        last_id = None
        quit_requested = False
        for number, batch in enumerate(batches):
            if live and number == 0:
                print("Camera connected | received first frame", flush=True)
            if controlled:
                requested = presentation.requested_mode
                presentation.requested_mode = None
                now = time.perf_counter_ns()
                if now >= next_panel_scan:
                    keys = link.keys()
                    pressed = keys & ~last_keys
                    last_keys = keys
                    if pressed:
                        requested = (pressed & -pressed).bit_length()
                    next_panel_scan = now + 45_000_000
                if requested is not None and requested != active_mode:
                    previous_mode, active_mode = active_mode, requested
                    last_pipeline_ms = None
                    print(f"Live mode: {active_mode}", flush=True)
                    if 1 in (active_mode, previous_mode):
                        rolling = RollingOcular(sampled_live=True, exhibit=True)
                if active_mode in (1, 2) and cpu is None:
                    cpu = NativeCPU(args.threads)
                    split_worker = ThreadPoolExecutor(max_workers=1)
                elif active_mode in (3, 4) and cpu is not None:
                    split_worker.shutdown()
                    cpu = split_worker = None
            t0 = time.perf_counter_ns()
            eligible = [f for f in batch if not live or (t0-f.capture_ns)/1e6 <= args.max_age_ms]
            error = None
            split = active_mode == 1 if controlled else args.split_eyes
            try:
                if split:
                    result = infer_split_frame(eligible[0], cpu, link, split_worker) if eligible else Inference({})
                else:
                    result = infer_frames(eligible, cpu, link, fixed,
                                          concurrent_cpu=split_worker if active_mode == 2 else None)
            except (LinkError, OSError, ValueError, cv2.error) as exc:
                error = str(exc)
                result = Inference({})
                totals["failures"] += 1
            done = time.perf_counter_ns()
            for f in batch:
                gap = 0 if last_id is None else f.id-last_id-1
                last_id = f.id
                previous_age = (done-f.capture_ns)/1e6 if live else None
                stale = live and previous_age > args.max_age_ms
                scores = [result.scores.get((f.id, i)) for i in range(2)]
                states, closed_count = eye_decision(f, result, args.unknown_margin, stale)
                summary = rolling.update(f, states)
                decision_ns = time.perf_counter_ns()
                if active_mode == 3:
                    last_pipeline_ms = (decision_ns-f.capture_ns)/1e6 if closed_count is not None else None
                totals["frames"] += 1
                totals["stale_frames"] += bool(stale)
                totals["invalid_frames"] += UNKNOWN in states
                frame_record = dict(t_ms=f.capture_ns/1e6, left_state=states[0], right_state=states[1])
                if not live:
                    observations.append(frame_record)
                row = dict(batch=number, frame_id=f.id, capture_ns=f.capture_ns,
                           left_state=states[0], right_state=states[1], closed_eyes=closed_count, frame_age_ms=previous_age,
                           frame_gap=gap, stale=bool(stale), error=error, backend=mode,
                           preprocessing_ms=f.preprocessing_ms, queue_ms=(t0-f.ready_ns)/1e6,
                           inference_envelope_ms=(done-t0)/1e6, cpu_normalize_batch_ms=result.cpu_normalize_ms,
                           cpu_model_batch_ms=result.cpu_model_ms, **summary)
                row.update(cpu_request_batch_ms=result.cpu_request_ms, fpga_request_batch_ms=result.fpga_request_ms,
                           compared_eyes=sum(image is not None for image in f.eyes),
                           cpu_threads=cpu.threads if cpu else None,
                           cpu_target=args.cpu_target, fpga_lanes=link.lanes if link else None,
                           cpu_timing_kind=getattr(cpu, 'timing_kind', 'MEASURED_HOST') if cpu is not None else None,
                           cpu_emulator_host_ms=getattr(cpu,'last_host_ms',None) if result.cpu_scores else None,
                           cpu_frequency_hz=800000000 if args.cpu_target=='cortex-a9' else None)
                row['adjustment']=json.dumps(f.adjustment,allow_nan=False) if f.adjustment else None
                frame_hardware=[(result.hardware or {}).get((f.id,i)) for i in range(2)]
                row['fpga_kernel_batch_ms']=sum(eye.compute_cycles for eye in frame_hardware if eye)/50000 if any(frame_hardware) else None
                row['split_eyes'] = split
                if live:
                    row['exhibition'] = exhibit
                    row.update(run_mode=active_mode, pipeline_ms=last_pipeline_ms, decision_ns=decision_ns,
                               roi_ready_ns=f.ready_ns, dispatch_ns=t0, join_ns=done, uart_port=args.port,
                               cpu_start_ns=result.cpu_start_ns, cpu_end_ns=result.cpu_end_ns,
                               transport=args.transport, jtag_clock_hz=getattr(link, "frequency", None))
                if split and args.cpu_target == 'cortex-a9':
                    paired = all(eye is not None for eye in f.eyes) and not stale and not error
                    row['cpu_only_pair_estimate_ms'] = result.cpu_model_ms * 2 if paired else None
                    row['hybrid_pair_estimate_ms'] = max(result.cpu_model_ms, row['fpga_kernel_batch_ms']) if paired else None
                for i, side in enumerate(SIDES):
                    eye = (result.hardware or {}).get((f.id, i))
                    row[side+"_compute_cycles"] = eye.compute_cycles if eye else None
                    row[side+"_service_cycles"] = eye.service_cycles if eye else None
                    row[side+"_sample_id"] = eye.sequence if eye else None
                    if live:
                        row[side+"_uart_start_ns"] = eye.started_ns if eye else None
                        row[side+"_uart_reply_ns"] = eye.received_ns if eye else None
                        row[side+"_uart_write_ms"] = eye.write_ms if eye else None
                        row[side+"_uart_read_wait_ms"] = eye.read_wait_ms if eye else None
                        row[side+"_uart_request_ms"] = eye.request_ms if eye else None
                    row[side+"_logits"] = scores[i].tolist() if scores[i] is not None else None
                    row[side+"_landmark_correction"] = (
                        f.supported_closures[i] and states[i] == "CLOSED"
                        and state(scores[i], args.unknown_margin) == "OPEN"
                    )
                    native = (result.cpu_scores or {}).get((f.id,i))
                    row['cpu_'+side+'_state']=state(native,args.unknown_margin) if not stale else UNKNOWN
                    row['cpu_'+side+'_logits']=native.tolist() if native is not None else None
                if controlled:
                    unavailable = (UNKNOWN, UNKNOWN)
                    sources = [('hybrid', states if split else unavailable),
                               ('fpga', states if not split else (UNKNOWN, states[1])),
                               ('cpu', tuple(row['cpu_'+side+'_state'] for side in SIDES))]
                elif split:
                    sources = [('hybrid', states)]
                elif link:
                    sources = [('fpga', states), ('cpu', tuple(row['cpu_'+side+'_state'] for side in SIDES))]
                else:
                    sources = [('cpu', states)]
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
        if split_worker is not None:
            split_worker.shutdown()
        if cpu is not None and getattr(cpu,'backend',None)=='cortex-a9-neon':
            cpu.close()
        if stream:
            stream.close()
        if live and not args.headless:
            cv2.destroyAllWindows()
        print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
