"""Resolve a single simulator installation across preserved and new benches."""
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def simulator_paths(explicit=None):
    suffix = ".exe" if os.name=="nt" else ""
    default = ROOT/"RESULTS/tools/iverilog/ucrt64/bin"/("iverilog"+suffix)
    override = explicit or os.getenv("SPARTAN_IVERILOG")
    found = override or (str(default) if default.is_file() else shutil.which("iverilog"))
    compiler = Path(found).resolve() if found else default
    runner = compiler.with_name("vvp"+suffix)
    if not compiler.is_file() or not runner.is_file():
        raise FileNotFoundError("Icarus and vvp must be in the same directory. Use Test-All.ps1 -Icarus.")
    return str(compiler),str(runner),dict(os.environ,PATH=str(compiler.parent)+os.pathsep+os.environ["PATH"])
