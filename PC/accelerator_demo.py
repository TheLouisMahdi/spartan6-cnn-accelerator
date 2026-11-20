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
from pretrained_eye import ROOT, input_pixels

SIDES = ("left", "right")
FIXTURE = ROOT / "RESEARCH/fixtures/replay.npz"
UNKNOWN = "UNAVAILABLE"
MAX_BATCH = 4


@dataclass(frozen=True)
class Frame:
    id: int
    capture_ns: int
    eyes: tuple
    ready_ns: int = 0
    preprocessing_ms: float = 0.0
    labels: tuple = (-1, -1)
    preview: object = None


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
        raise ValueError("Invalid ROI file. See the NPZ schema in START_HERE_WINDOWS.md.")
    return [Frame(int(ids[i]), int(stamps[i]), tuple(pixels[i,s] if valid[i,s] else None for s in (0,1)),
                  labels=tuple(map(int, labels[i]))) for i in range(n)]


def replay_batches(frames, limit):
    batch = []
    for frame in frames:
        batch.append(replace(frame, ready_ns=time.monotonic_ns()))
        if len(batch) == limit:
            yield batch
            batch = []
    if batch:
        yield batch


def collect_batch(first, get, limit, wait_s, clock=time.monotonic):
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
    def __init__(self, camera=None, video=None, preview=False):
        self.camera, self.video, self.preview = camera, video, preview

    def frames(self, stop=None):
        from capture import MODEL_PATH, color_eye_rois, mp, vision
        if not MODEL_PATH.is_file():
            raise FileNotFoundError("Missing Face Landmarker asset. Run Setup-Windows.ps1 -CameraAssets.")
        # Collected from: Google AI Edge Face Landmarker for Python — https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1)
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
                    now = time.monotonic_ns()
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
                    rois = color_eye_rois(bgr, result.face_landmarks[0]) if result.face_landmarks else {}
                    pixels = tuple(input_pixels(rois[side]) if side in rois else None for side in SIDES)
                    ready = time.monotonic_ns()
                    yield Frame(index, stamp, pixels, ready, (ready-now)/1e6,
                                preview=bgr if self.preview else None)
                    index += 1
        finally:
            cap.release()


class LiveSource:
    """Bounded latest-frame queue; skipped frame IDs carry drop evidence."""
    def __init__(self, source):
        self.source = source
        self.pending = Queue(maxsize=4)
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


def infer_frames(frames, cpu, link, fixed=None):
    eyes = [Eye(f.id, f.capture_ns, i, pixels) for f in frames
            for i, pixels in enumerate(f.eyes) if pixels is not None]
    if not eyes:
        return Inference({})
    if link is not None:
        hardware = {(result.eye.frame_id, result.eye.side): result for result in link.infer(eyes)}
        scale = float(1 << 14)
        return Inference({key: np.asarray(value.logits) / scale for key, value in hardware.items()}, hardware=hardware)
    pixels = np.stack([eye.pixels for eye in eyes])
    if fixed is None:
        scores, normalize, model_ms = cpu.infer(pixels)
    else:
        t0 = time.perf_counter_ns()
        scores = fixed.logits(pixels).astype(np.float64)/fixed.scale
        model_ms = (time.perf_counter_ns()-t0)/1e6
        normalize = None
    return Inference(dict(zip(((eye.frame_id, eye.side) for eye in eyes), scores)), normalize, model_ms)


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


def show(frame, row, mode):
    image = frame.preview.copy()
    closed = row["closed_fraction"]
    coverage = row["coverage"]
    detail = f"Closed-eye fraction {closed:.0%}" if closed is not None else "Closed-eye fraction --"
    quality = f"coverage {coverage:.0%}" if coverage is not None else "coverage --"
    lines = [
        f"{mode} | L {row['left_state']}  R {row['right_state']} | age {row['frame_age_ms']:.0f} ms",
        f"{detail} | {quality} | blinks {row['window_blinks']}",
        f"Closure {row['closure_ms']:.0f} ms | ocular indicator {row['alert']} | Q to exit"]
    for i, line in enumerate(lines):
        cv2.putText(image, line, (12, 24+24*i), cv2.FONT_HERSHEY_SIMPLEX, .52, (50, 245, 220), 1, cv2.LINE_AA)
    cv2.imshow("AX309 ocular monitor", image)
    return cv2.waitKey(1) & 255 in (27, ord("q"))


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
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.backend == "fpga" and (not args.port or args.fixed)) or (args.backend == "cpu" and args.port):
        parser.error("FPGA mode needs --port. --fixed is the CPU reference mode.")
    if not 0 <= args.wait_ms <= 250 or not 0 < args.max_age_ms <= 2000 or not 0 <= args.unknown_margin < float("inf"):
        parser.error("Invalid wait, freshness or confidence threshold")
    live = args.camera is not None
    if live and args.output is None:
        args.output = ROOT/"RESULTS/runs"/f"live-{args.backend}-{time.time_ns()}.csv"
    camera = None
    stream = None
    link = None
    batches = None
    rolling = RollingOcular(json.loads(args.policy.read_text()) if args.policy else None)
    totals = {"frames": 0, "invalid_frames": 0, "stale_frames": 0, "dropped_before_inference": 0, "failures": 0}
    writer = None
    mode = "CPU fixed reference" if args.fixed else "CPU FP32"
    observations = []
    try:
        model_id = verify_assets()
        if live:
            camera = LiveSource(ImageSource(camera=args.camera, preview=not args.headless))
            batches = camera.batches(args.batch, args.wait_ms/1000)
        elif args.video:
            batches = replay_batches(ImageSource(video=args.video).frames(), args.batch)
        else:
            batches = replay_batches(read_rois(args.rois or FIXTURE), args.batch)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            stream = args.output.open("x", encoding="utf-8", newline="", buffering=1)
        fixed = FixedReference() if args.fixed else None
        cpu = NativeCPU(args.threads) if args.backend == "cpu" and fixed is None else None
        if args.backend == "fpga":
            link = StreamLink(args.port)
            mode = f"FPGA P{link.lanes} fixed"
        print(f"{mode} | model {model_id[:8]} | batch {args.batch}", flush=True)
        last_id = -1
        quit_requested = False
        for number, batch in enumerate(batches):
            t0 = time.monotonic_ns()
            eligible = [f for f in batch if not live or (t0-f.capture_ns)/1e6 <= args.max_age_ms]
            error = None
            try:
                result = infer_frames(eligible, cpu, link, fixed)
            except (LinkError, OSError, ValueError, cv2.error) as exc:
                error = str(exc)
                result = Inference({})
                totals["failures"] += 1
            done = time.monotonic_ns()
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
                for i, side in enumerate(SIDES):
                    eye = (result.hardware or {}).get((f.id, i))
                    row[side+"_compute_cycles"] = eye.compute_cycles if eye else None
                    row[side+"_service_cycles"] = eye.service_cycles if eye else None
                    row[side+"_sample_id"] = eye.sequence if eye else None
                    row[side+"_logits"] = scores[i].tolist() if scores[i] is not None else None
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
                quit_requested = show(batch[-1], row, mode)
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
        if stream:
            stream.close()
        if live and not args.headless:
            cv2.destroyAllWindows()
        print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
