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

COMMON = ("packet_rx","packet_tx","uart_rx","uart_tx","board_display","key_filter")
STREAM = ("stream_top","stream_controller","stream_cnn",*COMMON)
LEGACY = ("eye_top","omz_cnn","command_controller","activity_status","blink_event","binocular_timer",
          "latency_meter","eye_cnn","eye_cnn_parallel","activation_store","cnn_addresses",
          "model_store","mac_int8","requantize_q24",*COMMON)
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
    met = bool("TS_board_clock" in timing and ((err and int(err[1])==0) or
               (not err and re.search("all constraints were met",timing,re.I))))
    period = float(clock[1]) if clock else None
    # The report may list multiple domains. Never derive an Fmax if none was printed.
    return dict(**counts, timing_met=met, reported_min_period_ns=period,
                reported_fmax_mhz=1000/period if period and period>0 else None)


def build(args):
    env = dict(os.environ, SPARTAN_ISE_SETTINGS=str(settings_path(args.ise_settings)))
    from accelerator_model import verify_assets
    model = verify_assets()
    directory = args.output.resolve()
    directory.mkdir(parents=True,exist_ok=False)
    record = dict(status="FAIL", timing_met=False, lanes=args.lanes, model_sha256=model, clock_hz=50000000, baud=1000000)
    try:
        top = "eye_top" if args.lanes in (1,2) else "stream_top"
        names = LEGACY if top=="eye_top" else STREAM
        (directory/"rtl").mkdir()
        (directory/"generated").mkdir()
        for name in names:
            shutil.copy2(FPGA/"rtl"/(name+".v"),directory/"rtl")
        shutil.copy2(FPGA/"rtl/crc16_function.vh",directory/"rtl")
        hardware_top = directory/"rtl"/(top+".v")
        top_text = hardware_top.read_text()
        param = "PE_COUNT" if top=="eye_top" else "LANES"
        top_text, count = re.subn(r"\b"+param+r"=\d+",f"{param}={args.lanes}",top_text,count=1)
        if count!=1:
            raise ValueError("Selected top has no lane parameter")
        hardware_top.write_text(top_text,encoding="ascii")
        pinned = ["omz_config.vh"]
        if top=="eye_top":
            pinned += ["model_config.vh","model.hex","omz_biases.hex",*(f"omz_weights{i}.hex" for i in range(3))]
        else:
            pinned += [p.name for p in sorted((FPGA/"generated").glob(f"stream_p{args.lanes}_*.hex"))]
        for name in pinned:
            shutil.copy2(FPGA/"generated"/name,directory/"generated")
        for name in ("owner_build.tcl","board_pins.ucf","generate_svf.cmd","program.tcl","play_ise_svf.tcl"):
            shutil.copy2(FPGA/name,directory)
        (directory/"variant.tcl").write_text(f"set top {top}\nset sources {{{' '.join(names)}}}\n"
           f"set roms {{{' '.join(name for name in pinned if name.endswith('.hex'))}}}\n",encoding="ascii")
        invoke(directory,env,"run-ise.cmd", 'call "%SPARTAN_ISE_SETTINGS%"\nif errorlevel 1 exit /b 1\n'
                    'call xtclsh owner_build.tcl\nexit /b %errorlevel%',1800)
        record.update(utilization(directory,top))
        bit = directory/f"{top}.bit"
        if not bit.is_file() or not record["timing_met"]:
            raise RuntimeError("No bitstream with verified 20 ns timing. Inspect implementation reports.")
        if top!="eye_top":
            shutil.copyfile(bit,directory/"eye_top.bit")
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
    if record.get("status")!="PASS" or not record.get("timing_met"):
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
    b.add_argument("--lanes",type=int,choices=(1,2,4,8),default=4)
    b.add_argument("--ise-settings")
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
