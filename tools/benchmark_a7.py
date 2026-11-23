"""Compile and functionally emulate the fixed-point workload on one Cortex-A7."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from unicorn import Uc, UC_ARCH_ARM, UC_HOOK_BLOCK, UC_MODE_ARM
from unicorn.arm_const import (UC_ARM_REG_C1_C0_2, UC_ARM_REG_FPEXC, UC_ARM_REG_LR,
                               UC_ARM_REG_PC, UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_SP,
                               UC_CPU_ARM_CORTEX_A7)

from benchmark_embedded import FIXTURES, PAIRS, ROOT, SOURCE, THESIS, digest, prepare

GCC = Path("C:/Xilinx/Vitis/2023.2/gnu/aarch32/nt/gcc-arm-none-eabi/bin/arm-none-eabi-gcc.exe")
FREQUENCY = 800_000_000
FLAGS = ("-O3", "-std=c99", "-mcpu=cortex-a7", "-marm", "-mfpu=neon-vfpv4", "-mfloat-abi=softfp",
         "-ffreestanding", "-fno-builtin", "-nostdlib", "-fno-unwind-tables", "-fno-asynchronous-unwind-tables")
LOAD, INPUT, OUTPUT, STACK, END = 0x10000, 0x200000, 0x201000, 0x3E0000, 0x3F0000


def run(scratch, gcc):
    model = prepare(scratch)
    ld = scratch / "layout.ld"
    ld.write_text("ENTRY(infer_eye)\nSECTIONS { . = 0x10000; .text : { *(.text*) } "
                  ".rodata : { *(.rodata*) } .data : { *(.data*) } "
                  ".bss (NOLOAD) : { *(.bss*) *(COMMON) } _end = .; }\n", encoding="ascii")
    subprocess.run([gcc, *FLAGS, "-Wl,-T,layout.ld", "eye.c", "-o", "eye.elf"], cwd=scratch, check=True)
    nm = gcc.with_name("arm-none-eabi-nm.exe")
    objcopy = gcc.with_name("arm-none-eabi-objcopy.exe")
    subprocess.run([objcopy, "-O", "binary", "eye.elf", "eye.bin"], cwd=scratch, check=True)
    symbols = {}
    for line in subprocess.check_output([nm, "-n", "eye.elf"], cwd=scratch, text=True).splitlines():
        parts = line.split()
        if len(parts) == 3:
            symbols[parts[2]] = int(parts[0], 16)
    if not LOAD <= symbols["infer_eye"] < symbols["_end"] < INPUT:
        raise ValueError("The ARM ELF overlaps the input memory.")
    board = json.loads((THESIS / "board-jtag.json").read_text())
    fixture = FIXTURES / "inputs.hex"
    if board["model_sha256"] != model or board["cpu"]["inputs_sha256"] != digest(fixture):
        raise ValueError("The Cortex-A7 and JTAG benchmark must use the same model and inputs.")
    pixels = bytes.fromhex(fixture.read_text())
    if len(pixels) != 4 * 3072:
        raise ValueError("The benchmark expects exactly four crops.")
    binary = scratch / "eye.bin"
    emulator = Uc(UC_ARCH_ARM, UC_MODE_ARM)
    emulator.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_A7)
    emulator.mem_map(LOAD, 0x400000)
    emulator.mem_write(LOAD, binary.read_bytes())
    emulator.reg_write(UC_ARM_REG_C1_C0_2, 0x00F00000)
    emulator.reg_write(UC_ARM_REG_FPEXC, 1 << 30)
    blocks = Counter()
    emulator.hook_add(UC_HOOK_BLOCK, lambda uc, address, size, _: blocks.update([(address, size)]))
    counts, scores = [], []
    for crop, expected in enumerate(board["cpu"]["scores"]):
        blocks.clear()
        emulator.mem_write(INPUT, pixels[crop * 3072:(crop + 1) * 3072])
        for register, address in ((UC_ARM_REG_R0, INPUT), (UC_ARM_REG_R1, OUTPUT),
                                  (UC_ARM_REG_SP, STACK), (UC_ARM_REG_LR, END)):
            emulator.reg_write(register, address)
        emulator.emu_start(symbols["infer_eye"], END, timeout=20_000_000)
        if emulator.reg_read(UC_ARM_REG_PC) != END:
            raise RuntimeError("Cortex-A7 inference did not return.")
        observed = list(struct.unpack("<ii", emulator.mem_read(OUTPUT, 8)))
        if observed != expected:
            raise ValueError(f"Cortex-A7 score differs on crop {crop}: {observed}")
        count = sum(size // 4 * visits for (_, size), visits in blocks.items())
        if not count or any(size % 4 for _, size in blocks):
            raise RuntimeError("Invalid ARM-mode block trace.")
        counts.append(count)
        scores.append(observed)
        print(f"Crop {crop}: {count:,} ARM instruction slots, exact scores {observed}", flush=True)
    floor = [(n + 1) // 2 * 1000 / FREQUENCY for n in counts]
    return dict(cpu="Cortex-A7", cores=1, frequency_hz=FREQUENCY, max_issue_per_cycle=2, precision="fixed-point",
                execution="Unicorn Cortex-A7 ARMv7-A, ARM state",
                compiler=subprocess.check_output([gcc, "--version"], text=True).splitlines()[0], flags=FLAGS,
                model_sha256=model, input_sha256=digest(fixture), source_sha256=digest(SOURCE),
                binary_sha256=digest(binary), instruction_slots=counts, scores=scores,
                eye_floor_ms=floor, pair_floor_ms=[floor[left]+floor[right] for left, right in PAIRS],
                scope="Optimistic instruction-issue floor. Cache, dependency, branch and memory stalls are omitted.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", type=Path, default=GCC)
    parser.add_argument("--output", type=Path, default=ROOT / "RESULTS/cortex-a7.json")
    args = parser.parse_args()
    if not args.compiler.is_file():
        parser.error("Select an ARM bare-metal GCC with --compiler.")
    with TemporaryDirectory(prefix="spartan-a7-") as folder:
        result = run(Path(folder), args.compiler.resolve())
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        staged = Path(folder) / output.name
        staged.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        staged.replace(output)
    print(f"Mean two-eye instruction floor at 800 MHz: {sum(result['pair_floor_ms']) / 4:.3f} ms")


if __name__ == "__main__":
    main()
