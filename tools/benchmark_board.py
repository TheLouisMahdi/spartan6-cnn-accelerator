"""Compare a physical P8 UART board with the 50 MHz MicroBlaze XMD baseline."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from benchmark_embedded import FIXTURES, PAIRS, ROOT, cpu_times, simulate_cpu, verified_model_hash
from windows_fpga import settings_path

sys.path.insert(0, str(ROOT / "PC"))
from accelerator_link import StreamLink
from accelerator_model import verify_assets
from fpga_host import BAUD, CLOCK_HZ, EYE_RX_BYTES, EYE_TX_BYTES, PIXELS, Eye
from jtag_link import JtagLink, REQUEST_BYTES, REPLY_BYTES

EXPECTED_CYCLES = 122_368
REPEATS = 5


def measure_board(port, crops, transport, frequency):
    measurements = [[] for _ in crops]
    pairs = [[] for _ in PAIRS]
    link = JtagLink(frequency) if transport == "jtag" else StreamLink(port)
    try:
        if link.lanes != 8:
            raise ValueError("Program the public P8 bitstream before running the reference comparison.")
        for repeat in range(REPEATS):
            for index, crop in enumerate(crops):
                eye = Eye(repeat * len(crops) + index, perf_counter_ns(), 1, crop)
                reply, = link.infer([eye])
                if reply.compute_cycles != EXPECTED_CYCLES:
                    raise ValueError(f"Unexpected P8 cycles on crop {index}: {reply.compute_cycles}")
                measurements[index].append(dict(
                    logits=list(reply.logits), cycles=reply.compute_cycles, sequence=reply.sequence,
                    uart_ms=reply.request_ms, host_write_ms=reply.write_ms, host_read_wait_ms=reply.read_wait_ms))
        for repeat in range(REPEATS):
            for index, (left, right) in enumerate(PAIRS):
                frame = repeat * len(PAIRS) + index + REPEATS * len(crops)
                stamp = perf_counter_ns()
                eyes = [Eye(frame, stamp, side, crops[crop]) for side, crop in enumerate((left, right))]
                started = perf_counter_ns()
                replies = link.infer(eyes)
                elapsed_ms = (perf_counter_ns() - started) / 1e6
                if any(reply.compute_cycles != EXPECTED_CYCLES for reply in replies):
                    raise ValueError(f"Unexpected P8 cycles on paired input {index}.")
                pairs[index].append(dict(uart_ms=elapsed_ms, scores=[list(reply.logits) for reply in replies]))
    finally:
        link.close()
    return measurements, pairs, getattr(link, "frequency", None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="Board serial port, such as COM26")
    parser.add_argument("--transport", choices=("uart", "jtag"), default="uart")
    parser.add_argument("--jtag-frequency", type=int, default=12_000_000)
    parser.add_argument("--ise", type=Path, help="Xilinx ISE_DS directory or settings64.bat")
    parser.add_argument("--cpu-record", type=Path, help="Reuse the validated CPU record from a previous board run")
    parser.add_argument("--output", type=Path, default=ROOT / "RESULTS/board-reference.json")
    args = parser.parse_args()
    if (args.transport == "uart") != bool(args.port):
        parser.error("UART needs a COM port. JTAG uses the Xilinx programmer.")
    label = args.transport.upper()
    model = verified_model_hash()
    if verify_assets() != model:
        raise ValueError("The comparison requires the pinned public model.")
    raw = bytes.fromhex((FIXTURES / "inputs.hex").read_text())
    if len(raw) != 4 * PIXELS:
        raise ValueError("Expected the four pinned benchmark crops.")
    crops = [raw[i:i+PIXELS] for i in range(0, len(raw), PIXELS)]

    print(f"Measuring {REPEATS * len(crops)} single and {REPEATS * len(PAIRS)} paired P8 requests...", flush=True)
    measured, pairs, frequency = measure_board(args.port, crops, args.transport, args.jtag_frequency)
    if args.cpu_record:
        cpu = json.loads(args.cpu_record.read_text(encoding="utf-8"))["cpu"]
    else:
        print("Board port released. Running the same crops in MicroBlaze XMD...", flush=True)
        with TemporaryDirectory(prefix="spartan-board-cpu-") as scratch:
            cpu = simulate_cpu(Path(scratch), settings_path(args.ise).parent)
    cpu_ms = cpu_times(cpu, model)
    for index, replies in enumerate(measured):
        if any(reply["logits"] != cpu["scores"][index] for reply in replies):
            raise ValueError(f"Physical FPGA and MicroBlaze scores differ on crop {index}.")
        uart = [reply["uart_ms"] for reply in replies]
        print(f"Crop {index}: XMD CPU floor {cpu_ms[index]:.3f} ms | "
              f"board {label} median {median(uart):.3f} ms | worst {max(uart):.3f} ms")
    all_uart = [reply["uart_ms"] for replies in measured for reply in replies]
    ratio = min(cpu_ms) / max(all_uart)
    pair_cpu_ms, pair_uart_worst_ms = [], []
    for (left, right), replies in zip(PAIRS, pairs):
        if any(reply["scores"] != [cpu["scores"][left], cpu["scores"][right]] for reply in replies):
            raise ValueError(f"Physical FPGA and MicroBlaze scores differ on pair {(left, right)}.")
        pair_cpu_ms.append(cpu_ms[left] + cpu_ms[right])
        pair_uart_worst_ms.append(max(reply["uart_ms"] for reply in replies))
    pair_ratio = sum(pair_cpu_ms) / sum(pair_uart_worst_ms)
    record = dict(
        version=1, observed_utc=datetime.now(timezone.utc).isoformat(), clock_hz=CLOCK_HZ,
        baud=BAUD if args.transport == "uart" else None, jtag_clock_hz=frequency, lanes=8, transport=args.transport,
        model_sha256=model, crop_count=len(crops), repeats_per_crop=REPEATS, cpu=cpu,
        uart_request_bytes=EYE_TX_BYTES, uart_reply_bytes=EYE_RX_BYTES, measurements=measured,
        pairs=[dict(crops=pair, measurements=replies) for pair, replies in zip(PAIRS, pairs)],
        summary=dict(cpu_floor_min_ms=min(cpu_ms), board_uart_min_ms=min(all_uart),
                     board_uart_median_ms=median(all_uart), board_uart_max_ms=max(all_uart),
                     min_cpu_floor_over_max_board_uart=ratio, exact_score_matches=len(all_uart),
                     paired_cpu_floor_total_ms=sum(pair_cpu_ms),
                     paired_board_uart_worst_total_ms=sum(pair_uart_worst_ms),
                     paired_speedup_floor=pair_ratio, exact_pair_matches=len(PAIRS)*REPEATS),
        scope=f"Physical AX309 {label} request through host reply receipt. MicroBlaze XMD instruction floor at 50 MHz."
    )
    if args.transport == "jtag":
        record.pop("uart_request_bytes")
        record.pop("uart_reply_bytes")
        record.update(jtag_request_bytes=REQUEST_BYTES, jtag_reply_bytes=REPLY_BYTES)
        for measurement in [item for crop in measured for item in crop] + [item for pair in pairs for item in pair]:
            measurement["jtag_ms"] = measurement.pop("uart_ms")
            if "host_write_ms" in measurement:
                measurement["upload_scan_ms"] = measurement.pop("host_write_ms")
                measurement["result_wait_ms"] = measurement.pop("host_read_wait_ms")
        record["summary"] = {key.replace("uart", "jtag"): value for key, value in record["summary"].items()}
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        staged = Path(scratch) / output.name
        staged.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(output)
    print(f"Conservative observed comparison: {ratio:.3f}x over the worst board {label} request")
    print(f"Paired FPGA classification: {pair_ratio:.3f}x over the sum of worst measured pair requests")
    print(f"Record: {output}")


if __name__ == "__main__":
    main()
