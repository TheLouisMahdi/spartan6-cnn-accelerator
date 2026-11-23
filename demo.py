"""Run the dual-eye MicroBlaze and P8 UART experiment from source on Windows."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "RESULTS/demo.json"
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "PC")]
from windows_fpga import settings_path
from simulator_tools import simulator_paths


def run_tool(name, *arguments, work=None):
    command = [sys.executable, "-B", "-S", str(ROOT / "tools" / name), *map(str, arguments)]
    process = subprocess.run(command, cwd=ROOT)
    if process.returncode and work:
        logs = [p for p in work.rglob("*.log") if p.stat().st_size]
        if logs:
            latest = max(logs, key=lambda path: path.stat().st_mtime_ns)
            with latest.open("rb") as stream:
                stream.seek(max(0, latest.stat().st_size - 2000))
                print(stream.read().decode(errors="replace"), file=sys.stderr)
    process.check_returncode()


def find_icarus(explicit):
    override = explicit or os.getenv("SPARTAN_IVERILOG")
    try:
        compiler, _, env = simulator_paths(explicit)
    except FileNotFoundError:
        if override:
            raise ValueError("The selected Icarus directory must contain both iverilog.exe and vvp.exe.") from None
    else:
        version = subprocess.run([compiler, "-V"], env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, errors="replace", timeout=15)
        if version.returncode == 0 and "Icarus Verilog version 13.0 " in version.stdout:
            return compiler
        if override:
            raise ValueError("This experiment uses Icarus 13.0. Select its iverilog.exe with --iverilog.")
    cache = Path(os.environ["LOCALAPPDATA"]) / "Spartan6Eye" / "iverilog-13.0"
    if not (cache / "provenance.json").is_file():
        print("First run: downloading the pinned Icarus 13.0 simulator to the user cache...", flush=True)
    run_tool("install_icarus.py", "--output", cache)
    compiler, _, _ = simulator_paths(cache / "ucrt64/bin/iverilog.exe")
    return compiler


def run(args):
    if os.name != "nt":
        raise ValueError("Use Windows with the Xilinx ISE 14.7 EDK MicroBlaze simulator.")
    try:
        ise = settings_path(args.ise).parent
    except FileNotFoundError:
        raise FileNotFoundError("Xilinx ISE 14.7 with EDK is required. Select the ISE_DS directory with --ise.") from None
    for binary in ("bin/nt64/xmd.exe", "gnu/microblaze/nt/bin/mb-gcc.exe",
                   "gnu/microblaze/nt/bin/mb-nm.exe", "gnu/microblaze/nt/bin/mb-objdump.exe"):
        if not (ise / "EDK" / binary).is_file():
            raise FileNotFoundError(f"Missing EDK tool: {ise / 'EDK' / binary}. Select the ISE_DS directory with --ise.")
    compiler = find_icarus(args.iverilog)
    with TemporaryDirectory(prefix="spartan-eye-") as directory:
        work = Path(directory)
        wire, cpu = work / "uart", work / "cpu"
        print("1/2  Host -> simulated P8 -> host | sending four right eyes over 1 Mbaud UART", flush=True)
        run_tool("simulate_stream.py", "--measure-pairs", "--iverilog", compiler, "--output", wire, work=wire)
        print("2/2  MicroBlaze at 50 MHz | compiling the CPU reference, running XMD and joining eyes", flush=True)
        run_tool("benchmark_embedded.py", "--simulate", "--ise", ise, "--frames", wire / "frames.json",
                 "--output", cpu, work=cpu)
        RESULT.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=RESULT.parent) as staging:
            candidate = Path(staging) / RESULT.name
            shutil.copyfile(cpu / "embedded.json", candidate)
            candidate.replace(RESULT)
    print(f"Verified report: {RESULT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ise", type=Path, help="Xilinx 14.7 ISE_DS directory or settings64.bat")
    parser.add_argument("--iverilog", type=Path, help="Path to an existing Icarus Verilog 13.0 compiler")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Demo failed: {exc}\n")
