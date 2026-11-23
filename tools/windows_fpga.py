"""Isolated ISE runs and temporary SVF programming for owner-side Windows validation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FPGA = ROOT/"FPGA"
sys.path.insert(0,str(ROOT/"PC"))

TOP = "stream_top"
STREAM = (TOP, "stream_controller", "stream_cnn", "packet_rx", "packet_tx",
          "uart_rx", "uart_tx", "board_display", "key_filter")
RECORD = "build.json"


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings_path(explicit):
    candidates = [explicit, os.getenv("ISE_SETTINGS")]
    if os.getenv("XILINX"):
        candidates.append(str(Path(os.environ["XILINX"]).parent/"settings64.bat"))
    candidates.append(r"C:\Xilinx\14.7\ISE_DS\settings64.bat")
    for arg in filter(None,candidates):
        path = Path(arg).expanduser().resolve()
        if path.is_dir():
            path = path/"settings64.bat"
        if path.is_file():
            return path
        if explicit:
            break
    raise FileNotFoundError("ISE 14.7 settings64.bat unavailable. Use -IseSettings with its full path.")


def invoke(folder, env, filename, body, limit):
    wrapper = folder/filename
    wrapper.write_text("@echo off\nsetlocal\n"+body+"\n",encoding="ascii")
    with (folder/(wrapper.stem+".log")).open("w",encoding="utf-8") as log:
        p = subprocess.run([os.environ.get("COMSPEC","cmd.exe"),"/d","/c",wrapper.name],cwd=folder,env=env,
                           stdout=log,stderr=subprocess.STDOUT,timeout=limit)
    if p.returncode:
        raise RuntimeError(f"{wrapper.name} failed (exit {p.returncode}). See {log.name}")


def utilization(directory, top):
    report = next((path for path in (directory/f"{top}_map.mrp",directory/f"{top}.mrp") if path.is_file()), None)
    mapped = report.read_text(errors="replace") if report else ""
    fields = {"lut":"Number of Slice LUTs", "ff":"Number of Slice Registers", "dsp":"Number of DSP48A1s",
              "bram18":"Number of RAMB16BWERs", "bram9":"Number of RAMB8BWERs"}
    counts = {}
    for name,key in fields.items():
        match = re.search(key+r":\s*([\d,]+)",mapped)
        counts[name] = int(match[1].replace(",","")) if match else None
    timing_file = directory/f"{top}.twr"
    timing = timing_file.read_text(errors="replace") if timing_file.is_file() else ""
    clock = re.search(r"Minimum period\s+(?:is\s+|:\s*)?([\d.]+)\s*ns",timing,re.I)
    err = re.search(r"(\d+) timing errors? detected",timing,re.I)
    period = float(clock[1]) if clock else None
    constraint = re.search(r'Timing constraint:\s*TS_board_clock\s*=\s*PERIOD\s+TIMEGRP\s+"board_clock"\s+([\d.]+)\s*ns', timing, re.I)
    met = bool(constraint and float(constraint[1]) == 20 and period and 0 < period <= 20
               and err and int(err[1]) == 0 and "all constraints were met" in timing.lower())
    # The report may list multiple domains. Never derive an Fmax if none was printed.
    return dict(**counts, timing_met=met, reported_min_period_ns=period,
                reported_fmax_mhz=1000/period if period and period>0 else None)


def exact_widths(reference):
    """Bound every possible uint8 input using per-channel integer intervals."""
    import numpy as np
    lo = np.full(3, -32639, dtype=np.int64)  # round((0-127)*65536/255)
    hi = np.full(3, 32897, dtype=np.int64)
    activation_peak = 32897
    result_peak = accumulator_peak = 0
    for layer, shift in enumerate(reference.shifts):
        weights = reference.params[f"w{layer}"]
        bias = reference.params[f"b{layer}"] + (1 << (shift - 1))
        positive = weights.clip(min=0).sum((2, 3))
        negative = weights.clip(max=0).sum((2, 3))
        # Include every partial sum and individual product, even when terms cancel.
        partial_bound = np.abs(bias) + (positive - negative) @ np.maximum(abs(lo), abs(hi))
        accumulator_peak = max(accumulator_peak, int(partial_bound.max()))
        lo, hi = ((bias + positive @ lo + negative @ hi) >> shift,
                  (bias + positive @ hi + negative @ lo) >> shift)
        result_peak = max(result_peak, int(np.abs(lo).max()), int(np.abs(hi).max()))
        if layer < 2:
            lo, hi = lo.clip(min=0), hi.clip(min=0)
        if layer < 3:
            activation_peak = max(activation_peak, int(np.abs(lo).max()), int(np.abs(hi).max()))
    widths = dict(ACT_BITS=activation_peak.bit_length()+1, ACC_BITS=accumulator_peak.bit_length()+1,
                  RESULT_BITS=result_peak.bit_length()+1)
    if widths["ACT_BITS"] > 32 or widths["ACC_BITS"] > 48 or widths["RESULT_BITS"] > 32:
        raise ValueError("Model exceeds the stream CNN numerical contract")
    return widths


def stage_stream_sources(directory, generated, lanes, widths, *, top=TOP, sources=STREAM):
    (directory/"rtl").mkdir()
    (directory/"generated").mkdir()
    for name in sources:
        shutil.copy2(FPGA/"rtl"/(name+".v"),directory/"rtl")
    shutil.copy2(FPGA/"rtl/crc16_function.vh",directory/"rtl")
    hardware_top = directory/"rtl"/(top+".v")
    top_text = hardware_top.read_text()
    top_text, count = re.subn(r"\bLANES=\d+", f"LANES={lanes}", top_text, count=1)
    if count!=1:
        raise ValueError("Selected top has no lane parameter")
    if lanes == 8:
        top_text = top_text.replace("BIAS_INCLUDES_ROUNDING=0", "BIAS_INCLUDES_ROUNDING=1")
        for name, bits in widths.items():
            top_text, changed = re.subn(r"\b" + name + r"=\d+", f"{name}={bits}", top_text, count=1)
            if changed != 1:
                raise ValueError(f"Missing RTL width parameter {name}")
    hardware_top.write_text(top_text, encoding="ascii", newline="\r\n")
    pinned = ["omz_config.vh", *(p.name for p in sorted(generated.glob(f"stream_p{lanes}_*.hex")))]
    for name in pinned:
        shutil.copy2(generated/name,directory/"generated")
    if lanes == 8:
        # Addition modulo 2^48 commutes with accumulation. Fold the final
        # rounding constant into each bias once, saving an adder per lane.
        bias_path = directory / "generated/stream_p8_b.hex"
        rows = [int(line, 16) for line in bias_path.read_text().split()]
        mask = (1 << 48) - 1
        row = 0
        for channels, shift in zip((10, 20, 50, 2), (14, 14, 15, 15)):
            for first in range(0, channels, 8):
                packed = rows[row]
                for lane in range(min(8, channels - first)):
                    offset = lane * 48
                    bias = ((packed >> offset) + (1 << (shift - 1))) & mask
                    packed = (packed & ~(mask << offset)) | (bias << offset)
                rows[row] = packed
                row += 1
        bias_path.write_text("".join(f"{word:096x}\n" for word in rows), encoding="ascii", newline="\r\n")
    return pinned


def build(args):
    env = dict(os.environ, SPARTAN_ISE_SETTINGS=str(settings_path(args.ise_settings)))
    from accelerator_model import verify_assets, GENERATED
    model = verify_assets()
    directory = args.output.resolve()
    directory.mkdir(parents=True,exist_ok=False)
    transport = getattr(args, "transport", "uart")
    top, sources = ("jtag_top", ("jtag_top", "jtag_scan", "stream_cnn")) if transport == "jtag" else (TOP, STREAM)
    if transport == "jtag" and args.lanes != 8:
        raise ValueError("The JTAG transport uses the P8 core.")
    record = dict(status="FAIL", timing_met=False, lanes=args.lanes, model_sha256=model,
                  clock_hz=50000000, baud=1000000 if transport == "uart" else None, transport=transport)
    try:
        widths = None
        if args.lanes == 8:
            from accelerator_model import FixedReference
            widths = exact_widths(FixedReference())
            record.update(widths=widths, bias_includes_rounding=True)
        pinned = stage_stream_sources(directory, GENERATED, args.lanes, widths, top=top, sources=sources)
        for name in ("owner_build.tcl","board_pins.ucf","generate_svf.cmd","program.tcl","play_ise_svf.tcl"):
            shutil.copy2(FPGA/name,directory)
        if transport == "jtag":
            with (directory/"board_pins.ucf").open("a", encoding="ascii") as constraints:
                constraints.write('\nNET "tap_drck" TNM_NET = "jtag_clock";\n'
                                  'TIMESPEC "TS_jtag_clock" = PERIOD "jtag_clock" 83.333 ns HIGH 50%;\n')
        (directory/"variant.tcl").write_text(f"set top {top}\nset sources {{{' '.join(sources)}}}\n"
           f"set roms {{{' '.join(name for name in pinned if name.endswith('.hex'))}}}\n",encoding="ascii")
        invoke(directory,env,"run-ise.cmd", 'call "%SPARTAN_ISE_SETTINGS%"\nif errorlevel 1 exit /b 1\n'
                    'call xtclsh owner_build.tcl\nexit /b %errorlevel%',1800)
        record.update(utilization(directory, top))
        if transport == "jtag":
            timing = (directory / f"{top}.twr").read_text(errors="replace")
            constraint = re.search(r'Timing constraint: TS_jtag_clock\b[\s\S]*?'
                                   r'(\d+) timing errors? detected[\s\S]*?Minimum period is\s+([\d.]+)ns', timing)
            if not constraint or int(constraint[1]) != 0 or not 0 < float(constraint[2]) <= 83.333:
                raise RuntimeError("The 12 MHz JTAG timing constraint was not verified.")
            record["jtag_max_tck_hz"] = 12_000_000
            record["jtag_min_period_ns"] = float(constraint[2])
        bit = directory/f"{top}.bit"
        if not bit.is_file() or not record["timing_met"]:
            raise RuntimeError("No bitstream with verified 20 ns timing. Inspect implementation reports.")
        shutil.copyfile(bit, directory/"eye_top.bit")
        invoke(directory,env,"run-impact.cmd",'call "%SPARTAN_ISE_SETTINGS%"\nif errorlevel 1 exit /b 1\n'
               'call impact -batch generate_svf.cmd\nexit /b %errorlevel%',180)
        for name in ("eye_top.bit","eye_top.svf"):
            if not (directory/name).stat().st_size:
                raise ValueError(f"Empty programming artifact: {name}")
        files = [*sorted((directory/"rtl").glob("*")), *sorted((directory/"generated").glob("*")),
                 *(directory/n for n in ("variant.tcl","owner_build.tcl","board_pins.ucf","generate_svf.cmd",
                                     "program.tcl","play_ise_svf.tcl","eye_top.bit","eye_top.svf"))]
        record["sha256"] = {p.relative_to(directory).as_posix():hash_file(p) for p in files}
        record["report_sha256"] = {p.name:hash_file(p) for p in sorted(directory.iterdir())
                                    if p.suffix in (".syr",".mrp",".twr",".par")}
        record["status"]="PASS"
    except Exception as exc:
        record["error"]=str(exc)
        raise
    finally:
        (directory/RECORD).write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")


def program(args):
    folder = args.output.resolve()
    record = json.loads((folder/RECORD).read_text())
    if record.get("status") != "PASS" or record.get("timing_met") is not True or record.get("lanes") not in (4, 8):
        raise ValueError("Program only a completed, timing-checked build")
    checked = record.get("sha256",{})
    required = {"eye_top.bit","eye_top.svf","program.tcl","play_ise_svf.tcl","board_pins.ucf","owner_build.tcl"}
    if not required.issubset(checked):
        raise ValueError("Build manifest lacks required programming files")
    for name,sha in checked.items():
        path = (folder/name).resolve()
        if not path.is_relative_to(folder) or hash_file(path)!=sha:
            raise ValueError(f"Build artifact changed: {name}")
    tool = args.xsdb or shutil.which("xsdb.bat") or r"C:\Xilinx\Vivado\2023.2\bin\xsdb.bat"
    tool = str(Path(tool).expanduser().resolve())
    if not Path(tool).is_file():
        raise FileNotFoundError("XSDB unavailable. Use -Xsdb full path to xsdb.bat.")
    invoke(folder,dict(os.environ,SPARTAN_XSDB=tool),"run-program.cmd",
           'call "%SPARTAN_XSDB%" program.tcl\nexit /b %errorlevel%',180)
    if "PASS: actual CNN/UART bitstream loaded" not in (folder/"run-program.log").read_text(errors="replace"):
        raise ValueError("XSDB did not confirm FPGA DONE and USERCODE. See run-program.log.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    b = sub.add_parser("build")
    b.add_argument("--output",required=True,type=Path)
    b.add_argument("--lanes",type=int,choices=(4,8),default=8)
    b.add_argument("--ise-settings")
    b.add_argument("--transport", choices=("uart", "jtag"), default="uart")
    p = sub.add_parser("program")
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--xsdb")
    args = parser.parse_args()
    if os.name!="nt":
        parser.error("Use Windows with Xilinx ISE 14.7 or XSDB")
    try:
        (build if args.action=="build" else program)(args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{args.action.upper()} FAILED: {exc}\n")
    print(f"{args.action.upper()} PASS {args.output.resolve()}")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
