# Windows hardware delivery

The input ZIP did not contain `AGENTS.md` or `Deliver-Windows.ps1`. The latter was created to carry out the user's explicit Windows delivery request. No missing mission text was invented. The source ZIP SHA256 and original 156-file verification are recorded in `RESULTS/delivery/connections.json`.

## Use the release

Install Python 3.11 x64 with the `py` launcher. From the extracted project directory:

```powershell
.\Setup-Windows.ps1 -Offline -CameraAssets
.\Run-CPU.ps1 --batch 2 --output RESULTS\runs\my-cpu.csv
.\Deliver-Windows.ps1 -Stage Program -BuildDirectory RESULTS\build-p4
.\Run-FPGA.ps1 --port COM26 --batch 2 --output RESULTS\runs\my-fpga.csv
```

ISE 14.7 is required to rebuild. XSDB/hw_server 2023.2 and the Xilinx cable driver are required to program. The delivery entry point starts a local hw_server if needed. The release contains verified Python wheels, Icarus 13.0 with its dependencies/licenses, and the version-1 Face Landmarker asset. The virtual environment itself is created locally and is not distributed.

Programming is temporary SRAM configuration. Repeat the Program stage after a board power cycle. The delivered `build.json` authenticates programming files and refuses altered files or a build without passing timing. COM26 is the observed port on the measured machine; discovery selects a single CP210x automatically, or use `-Port` on another machine.

## Reproduce all stages

Use fresh output directories; results are never silently overwritten:

```powershell
$stamp=Get-Date -Format yyyyMMdd-HHmmss
.\Deliver-Windows.ps1 -Stage All -Port COM26 `
  -BuildDirectory "RESULTS\build-p4-$stamp" `
  -BenchmarkDirectory "RESULTS\runs\bench-p4-$stamp" `
  -ReportDirectory "RESULTS\delivery\comparison-$stamp" `
  -OutputZip "dist\Spartan6-CNN-$stamp.zip"
```

Stages may also be run independently: Discover, Setup, Software, RTL, Build, Program, Benchmark, Report, Package. RTL includes the baseline software and RTL suite, followed by stream P4/P8 arithmetic and P4 UART tests. Synthetic training is an optional opt-in test, outside this inference delivery. PyTorch is needed only for that training workflow.

## Read the evidence

Final single-eye, one-credit medians on the Ryzen 5 4600H (four OpenCV threads):

| Scope | CPU FP32 | Physical FPGA P4 |
|---|---:|---:|
| CNN kernel | 0.29970 ms | 3.98082 ms |
| Prepared-input request including UART on FPGA | 0.36805 ms | 41.19385 ms |

The CPU is 13.28 times faster for the kernel and 111.92 times faster for the single-eye request. The recorded measurement contains 800 hardware eye rows, zero exact fixed-point mismatches and 10 unique synthetic valid eye tensors. Other batches and one/two-credit modes are included in the full report.

- `RESULTS/delivery/connections.json`: host CPU, USB identifiers, UART and tool paths.
- `RESULTS/delivery/jtag-reconnected.log`: physical XC6SLX9 IDCODE and cable serial.
- `RESULTS/build-p4/build.json`: bitstream hashes, utilization and passing routed timing.
- `RESULTS/build-p4/run-program.log`: successful SVF transfer, DONE and USERCODE.
- `RESULTS/runs/bench-p4-final`: final physical/CPU measurement and per-eye/per-batch CSVs.
- `RESULTS/delivery/comparison`: tables, speed ratios and the throughput figure.
- `RESULTS/delivery/measurement.json`: concise final measurement and validation record.

The repository also contains portable copies at `RESULTS/delivery/benchmark` and `RESULTS/delivery/build-p4`; the release retains the original build/run directories too.

The FPGA actually runs at 50 MHz. The timing report's maximum frequency is static timing evidence, not a claim that the board was overclocked. Kernel time uses the FPGA cycle counter divided by the constrained 50 MHz clock. Request latency and throughput are measured on the host, including physical UART traffic. Native CPU inference uses OpenCV DNN FP32 with four threads; the board uses the fixed-point model.

The bundled input is a synthetic, unlabeled replay with invalid-eye cases. It establishes tested arithmetic/transport behavior and performance on those tensors. It does not measure real-world classification accuracy. Historical accuracy and other machine measurements in the original RESULTS documents remain historical.

`RELEASE_MANIFEST.sha256` authenticates every other file inside the product ZIP. Its external `.zip.sha256` file authenticates the ZIP itself. The repository's `MANIFEST.sha256` covers the final tracked source/evidence; original source verification is preserved separately.
