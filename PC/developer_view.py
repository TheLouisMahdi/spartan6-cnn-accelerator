"""Live frame timing and a same-input transport comparison."""
from collections import deque
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from fpga_host import BAUD, CLOCK_HZ
from monitor_text import draw_text

WINDOW = "AX309 Developer Tools"
HISTORY_MS = 12_000
ROOT = Path(__file__).resolve().parents[1]
BACKGROUND = (30, 25, 21)
PANEL = (41, 35, 30)
GRID = (64, 55, 47)
TEXT = (235, 236, 222)
MUTED = (180, 162, 145)
CPU = (238, 193, 114)
FPGA = (179, 231, 106)
AMBER = (120, 191, 241)


def ms(value):
    return "--" if value is None else f"{value:.3f} ms"


def host_events(row):
    capture = row.get("capture_ns")
    if capture is None:
        return []
    events = [
        (capture, "CAPTURE", "Camera frame received"),
        (row.get("roi_ready_ns"), "PREP", "Eye crops ready"),
        (row.get("dispatch_ns"), "DISPATCH", "Submit eye tasks"),
        (row.get("cpu_start_ns"), "CPU", "Laptop left-eye inference starts"),
        (row.get("cpu_end_ns"), "CPU", "Laptop left-eye scores ready"),
        (row.get("join_ns"), "JOIN", "Both tasks returned"),
        (row.get("decision_ns") if row.get("run_mode") == 3 else None, "DECISION", "Fatigue state updated"),
    ]
    jtag = row.get("transport") == "jtag"
    bus = "JTAG" if jtag else "UART"
    for side in ("left", "right"):
        uart_start = row.get(f"{side}_uart_start_ns")
        uart_write = row.get(f"{side}_uart_write_ms")
        uart_return = uart_start + round(uart_write * 1e6) if uart_start is not None and uart_write is not None else None
        events.extend(((uart_start, bus, f"{side.title()} eye request starts"),
                       (None if jtag else uart_return, bus, f"{side.title()} host write returns"),
                       (row.get(f"{side}_uart_reply_ns"), bus, f"{side.title()} reply received")))
    return [((stamp-capture)/1e6, stage, detail)
            for stamp, stage, detail in sorted((e for e in events if e[0] is not None), key=lambda e: e[0])]


def board_timing_sample(row):
    cycles = row.get("right_compute_cycles")
    if cycles is None or row.get("stale") or row.get("error"):
        return None, None
    kernel = row.get("fpga_kernel_batch_ms", cycles * 1e3 / CLOCK_HZ)
    transfer = row.get("fpga_request_batch_ms", row.get("right_uart_request_ms"))
    if row.get("run_mode") == 2:
        if row.get("compared_eyes") != 2 or row.get("left_compute_cycles") is None:
            return None, None
        return row.get("cpu_model_batch_ms"), kernel
    if row.get("run_mode") == 3:
        return transfer, row.get("pipeline_ms")
    return kernel, transfer


def board_references():
    readings = {}
    provenance = None
    for bus, filename in (("uart", "board.json"), ("jtag", "board-jtag.json")):
        try:
            data = json.loads((ROOT / "docs/thesis" / filename).read_text(encoding="utf-8"))
            stats, count = data["summary"], data["crop_count"]
            identity = (data["model_sha256"], data["cpu"]["inputs_sha256"])
            cpu = stats["paired_cpu_floor_total_ms"] / count
            board = stats[f"paired_board_{bus}_worst_total_ms"] / count
            if (data["clock_hz"] == CLOCK_HZ and data["lanes"] == 8
                    and stats["exact_pair_matches"] == count * data["repeats_per_crop"]
                    and all(math.isfinite(value) and value > 0 for value in (cpu, board))
                    and (provenance is None or identity == provenance)):
                readings["cpu"] = cpu
                readings[bus] = board
                provenance = identity
        except (OSError, ValueError, TypeError, KeyError, ZeroDivisionError):
            continue
    return readings


def cortex_a7_reference():
    try:
        a7 = json.loads((ROOT / "docs/thesis/cortex-a7.json").read_text(encoding="utf-8"))
        board = json.loads((ROOT / "docs/thesis/board-jtag.json").read_text(encoding="utf-8"))
        times = a7["pair_floor_ms"]
        if (a7["cpu"] == "Cortex-A7" and a7["frequency_hz"] == 800_000_000
                and a7["model_sha256"] == board["model_sha256"] and a7["input_sha256"] == board["cpu"]["inputs_sha256"]
                and a7["scores"] == board["cpu"]["scores"] and len(times) == board["crop_count"]
                and times and all(math.isfinite(t) and t > 0 for t in times)):
            return sum(times) / len(times)
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def chart(image, history, series, bounds, units, minimum):
    left, top, right, bottom = bounds
    samples = [sample[index] for sample in history for index, _ in series if sample[index] is not None]
    ceiling = max(minimum, max(samples, default=0) * 1.15)
    decade = 10 ** math.floor(math.log10(ceiling))
    ceiling = decade * next(tick for tick in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)
                            if tick >= ceiling / decade)
    for tick in range(5):
        y = round(bottom - tick*(bottom-top)/4)
        cv2.line(image, (left, y), (right, y), GRID, 1, cv2.LINE_AA)
        draw_text(image, f"{ceiling*tick/4:.1f}", left-47, y+5, .43, MUTED)
    for seconds in (0, 4, 8, 12):
        x = round(right-seconds*(right-left)/12)
        cv2.line(image, (x, top), (x, bottom), GRID, 1, cv2.LINE_AA)
        draw_text(image, f"-{seconds}s" if seconds else "now", x-12, bottom+20, .43, MUTED)
    draw_text(image, units, left-47, top-12, .44, MUTED)
    if not samples:
        draw_text(image, "Waiting for samples", left+23, (top+bottom)//2, .52, MUTED)
        return
    latest = history[-1][0]
    for index, color in series:
        previous = None
        for sample in history:
            stamp, value = sample[0], sample[index]
            if value is None:
                previous = None
                continue
            x = round(right - (latest-stamp)*(right-left)/HISTORY_MS)
            y = round(bottom - value*(bottom-top)/ceiling)
            if previous is not None and stamp-previous[0] <= 500:
                cv2.line(image, previous[1], (x, y), color, 2, cv2.LINE_AA)
            previous = (stamp, (x, y))
        if previous is not None:
            cv2.circle(image, previous[1], 3, color, -1, cv2.LINE_AA)


class DeveloperView:
    def __init__(self, opened=False):
        self.opened = opened
        self.created = False
        self.last_draw = float("-inf")
        self.timestamps = deque(maxlen=24)
        self.history = deque(maxlen=384)
        self.reference = board_references()
        self.a7_floor = cortex_a7_reference()
        self.run_mode = None

    def record(self, row):
        run_mode = row.get("run_mode")
        if run_mode != self.run_mode:
            self.history.clear()
            self.timestamps.clear()
            self.run_mode = run_mode
        stamp = row.get("capture_ns")
        if stamp is None:
            return
        stamp /= 1e6
        now = perf_counter()
        self.timestamps.append(now)
        span = now-self.timestamps[0]
        fps = (len(self.timestamps)-1)/span if span > 0 else None
        self.history.append((stamp, *board_timing_sample(row), fps))
        while self.history and stamp-self.history[0][0] > HISTORY_MS:
            self.history.popleft()

    def render(self, row):
        canvas = np.full((800, 1320, 3), BACKGROUND, np.uint8)
        cv2.rectangle(canvas, (0, 0), (1319, 84), PANEL, -1)
        draw_text(canvas, "AX309 performance", 28, 43, 1.12, TEXT, 2)
        lanes = row.get("fpga_lanes")
        jtag = row.get("transport") == "jtag"
        bus = "JTAG" if jtag else "UART"
        tck = row.get("jtag_clock_hz") or 0
        timing = f"JTAG at {tck / 1e6:g} MHz TCK" if jtag else f"UART at {BAUD / 1e6:g} Mbaud"
        draw_text(canvas, f"P{lanes} at 50 MHz    /    {timing}" if lanes else "No active FPGA link",
                  30, 70, .56, FPGA)
        draw_text(canvas, "T  Toggle tools", 1105, 56, .55, MUTED)
        for bounds in ((24,110,582,475), (24,493,582,770),
                       (602,110,1295,475), (602,493,1295,770)):
            x0,y0,x1,y1=bounds
            cv2.rectangle(canvas, (x0,y0), (x1,y1), PANEL, -1)
        sequence = row.get("right_sample_id")
        tag = f" / seq {sequence:08X}" if sequence is not None else ""
        draw_text(canvas, f"Frame trace   /   {row.get('frame_id', '--')}{tag}", 47, 145, .69, TEXT, 2)
        draw_text(canvas, "Elapsed from capture", 47, 175, .52, MUTED)
        for index, (offset, stage, detail) in enumerate(host_events(row)):
            y = 211+index*24
            color = CPU if stage == "CPU" else FPGA if stage in ("JTAG", "UART") else TEXT
            draw_text(canvas, ms(offset), 47, y, .50, color)
            draw_text(canvas, stage if stage in ("JTAG", "UART", "CPU") else stage.title(), 165, y, .48, color)
            draw_text(canvas, detail, 252, y, .50, TEXT)
        draw_text(canvas, f"Frame age {ms(row.get('frame_age_ms'))}  /  Skipped {row.get('frame_gap', '--')}", 47, 453, .49, MUTED)

        draw_text(canvas, "Where the time goes", 47, 531, .69, TEXT, 2)
        cycles = sum(row.get(f"{side}_compute_cycles") or 0 for side in ("left", "right"))
        upload_times = [v for side in ("left", "right") if (v := row.get(f"{side}_uart_write_ms")) is not None]
        fps = self.history[-1][3] if self.history else None
        values = [("CNN compute on FPGA", ms(cycles * 1e3 / CLOCK_HZ) if cycles else "--", FPGA),
                  ("Eye uploads via XSDB" if jtag else "Serial write calls", ms(sum(upload_times)) if upload_times else "--", AMBER),
                  (f"Complete {bus} request", ms(row.get("fpga_request_batch_ms")), TEXT),
                  ("Monitor refresh", f"{fps:.1f} FPS" if fps is not None else "--", CPU)]
        run_mode = row.get("run_mode")
        if run_mode == 2:
            values[1] = ("Laptop CPU request", ms(row.get("cpu_request_batch_ms")), CPU)
        elif run_mode == 3:
            values[3] = ("Capture to decision", ms(row.get("pipeline_ms")), FPGA)
        for index,(title,value,color) in enumerate(values):
            y=580+index*45
            draw_text(canvas, title, 47, y, .56, MUTED)
            draw_text(canvas, value, 393, y, .63, color, 2)

        title, labels, colors, caption = {
            1: ("01  Split eyes", ("Right-eye CNN", f"{bus} round trip"), (FPGA, AMBER),
                "Laptop CPU classifies the left eye."),
            2: ("02  Two-eye compute comparison", ("Laptop CPU FP32", "FPGA fixed point"), (CPU, FPGA),
                "Same two crops from each frame / CNN time only"),
            3: ("03  Cortex-A7 reference / live latency", (f"{bus} request", "Capture to decision"), (AMBER, FPGA),
                "Camera frame receipt through fatigue decision / milliseconds"),
            4: ("04  FPGA-only eye classification", ("Two-eye CNN", f"{bus} round trip"), (FPGA, AMBER),
                "Both eye classifications run on the board."),
        }.get(run_mode, ("Live frame latency", ("CNN time", f"{bus} round trip"), (FPGA, AMBER),
                         "FPGA counters and host wall time"))
        draw_text(canvas, title, 628, 145, .69, TEXT, 2)
        values = board_timing_sample(row)
        for x, tag, value, color in zip((628, 948), labels, values, colors):
            draw_text(canvas, f"{tag}  {ms(value)}", x, 181, .55, color)
        chart(canvas, self.history, tuple(enumerate(colors, 1)), (682,222,1265,407), "ms", 1)
        draw_text(canvas, caption, 628, 454, .49, MUTED)

        draw_text(canvas, "Same four eye pairs / ms per pair", 628, 531, .69, TEXT, 2)
        reference = self.reference
        sources = (("cpu", "MicroBlaze XMD floor", CPU), ("uart", "Physical FPGA / UART", MUTED),
                   ("jtag", "Physical FPGA / JTAG", FPGA))
        if run_mode == 3:
            reference = {"jtag": self.reference["jtag"]} if "jtag" in self.reference else {}
            if self.a7_floor is not None:
                reference["a7"] = self.a7_floor
            sources = (("a7", "Cortex-A7 issue floor", CPU), ("jtag", "Physical FPGA / JTAG", FPGA))
        ceiling = max(reference.values(), default=1)
        for index, (kind, tag, color) in enumerate(sources):
            y = 573 + 43*index
            duration = reference.get(kind)
            draw_text(canvas, tag, 628, y, .55, TEXT)
            cv2.rectangle(canvas, (860, y-14), (1150, y), GRID, -1)
            if duration is not None:
                cv2.rectangle(canvas, (860, y-14), (860+round(290*duration/ceiling), y), color, -1)
            draw_text(canvas, ms(duration), 1170, y, .53, color)
        if run_mode == 3:
            note = "800 MHz A7 / same fixed-point scores" if self.a7_floor is not None else "Cortex-A7 record unavailable"
            draw_text(canvas, note, 628, 700, .55, TEXT)
            draw_text(canvas, "A7 emulated issue floor / FPGA measured board time", 628, 749, .49, MUTED)
        elif "jtag" in reference and "uart" in reference:
            gain = reference["uart"] / reference["jtag"]
            text = f"JTAG vs UART   {gain:.2f}x speedup" if gain >= 1 else f"UART vs JTAG   {1/gain:.2f}x speedup"
            draw_text(canvas, text, 628, 714, .61, FPGA if gain >= 1 else AMBER, 2)
        if run_mode != 3:
            draw_text(canvas, "Mean XMD floor and mean worst measured board time", 628, 749, .49, MUTED)
        return canvas

    def show(self, row):
        self.record(row)
        if not self.opened:
            return
        if self.created:
            try:
                visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
            except cv2.error:
                visible = False
            if not visible:
                self.opened = self.created = False
                return
        else:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(WINDOW, 1060, 642)
            cv2.moveWindow(WINDOW, 420, 100)
            self.created = True
        now = perf_counter()
        if now - self.last_draw >= .12:
            cv2.imshow(WINDOW, self.render(row))
            self.last_draw = now

    def toggle(self):
        self.opened = not self.opened
        if not self.opened and self.created:
            cv2.destroyWindow(WINDOW)
            self.created = False
        self.last_draw = float("-inf")
