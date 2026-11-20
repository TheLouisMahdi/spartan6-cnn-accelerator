# Windows quick start

For the hardware-verified release, offline installation and the `Deliver-Windows.ps1` entry point, start with [DELIVERY.md](DELIVERY.md). The release includes a hash-locked wheelhouse and Icarus 13.0. PyTorch installation via `-ResearchTests` is needed only when explicitly running the optional synthetic training fixture.

Open PowerShell in the extracted project root. Install Python 3.11 x64 with the `py` launcher. If local policy blocks downloaded scripts, review them, then use a PowerShell session configured to allow your local project scripts.

## CPU replay and tests

```powershell
.\Setup-Windows.ps1
.\Run-CPU.ps1 --batch 2 --output 'RESULTS\runs\cpu-replay.csv'
.\Run-CPU.ps1 --fixed --batch 1
.\Benchmark.ps1 --output 'RESULTS\runs\bench-cpu' --threads 4
.\Generate-Report.ps1 --run 'RESULTS\runs\bench-cpu\report.json' --output 'RESULTS\runs\cpu-report'
```

The bundled fixture contains synthetic tensors and validity cases. It requires the included ONNX and ROM assets. The CPU path opens no UART or JTAG session.

```powershell
.\Setup-Windows.ps1 -ResearchTests
.\Test-All.ps1 -SoftwareOnly
.\Test-All.ps1 -Icarus 'C:\Tools\iverilog\bin\iverilog.exe'
```

Use Icarus Verilog 13.0 with `vvp.exe` beside `iverilog.exe`. If installed on PATH or at `RESULTS\tools\iverilog\ucrt64\bin`, omit `-Icarus`. Full tests run baseline regressions and new P4/P8 arithmetic plus P4 UART simulations. Existing regression logs and new simulator logs are under `RESULTS\runs`. Add `-StreamOnly` to run just the new RTL benches. The full serial simulation intentionally uses 50 clocks per UART bit.

## Build and temporarily program P4

Install ISE Design Suite 14.7 and its Spartan-6 device support. Install the cable driver and a supported XSDB/hw_server installation as in the original flow, typically Vivado 2023.2. Connect the AX309 power, JTAG and UART.

```powershell
.\Build-FPGA.ps1 -Lanes 4
.\Program-FPGA.ps1
& .\RESULTS\runtime\Scripts\python.exe -m serial.tools.list_ports -v
.\Run-FPGA.ps1 --port COM3 --batch 2 --output 'RESULTS\runs\fpga-replay.csv'
.\Benchmark.ps1 --port COM3 --expect-lanes 4 --acceptance --threads 4 --output 'RESULTS\runs\bench-p4'
```

Use the COM port assigned to the board. Before programming, start `hw_server.bat` from your Xilinx installation in a separate terminal, listening locally on port 3121. `Build-FPGA.ps1 -IseSettings` takes a `settings64.bat` path or its directory. `Program-FPGA.ps1 -Xsdb` takes a full path to `xsdb.bat`. Paths containing spaces are supported. For repeated builds use a fresh `-Output` directory and pass it to `-BuildDirectory`. Programming loads the SRAM configuration through SVF, and checks XC6SLX9 identity, DONE and USERCODE. Power cycling removes the temporary image.

A successful build produces `build.json`, ISE synthesis, map, place-and-route/timing reports, `eye_top.bit` and `eye_top.svf` under `RESULTS\build-p4`. Program only builds with a reported passing 20 ns clock constraint. Acceptance runs real UART traffic in one- and two-credit modes for an eye at a time and multiple frame batch sizes. It checks exact logits and echoed IDs for every eye.

### Compare against P1/P2 or evaluate P8

Each run uses the same default fixture unless you supply the same `--rois` path explicitly.

```powershell
.\Build-FPGA.ps1 -Lanes 1
.\Program-FPGA.ps1 -BuildDirectory 'RESULTS\build-p1'
.\Benchmark.ps1 --board legacy-p1 --port COM3 --acceptance --threads 4 --output 'RESULTS\runs\bench-p1'
.\Build-FPGA.ps1 -Lanes 2
.\Program-FPGA.ps1 -BuildDirectory 'RESULTS\build-p2'
.\Benchmark.ps1 --board legacy-p2 --port COM3 --acceptance --threads 4 --output 'RESULTS\runs\bench-p2'
.\Generate-Report.ps1 --run 'RESULTS\runs\bench-p1\report.json' --run 'RESULTS\runs\bench-p2\report.json' --run 'RESULTS\runs\bench-p4\report.json' --build 'RESULTS\build-p4\build.json' --output 'RESULTS\runs\comparison'
```

For P8, substitute `8` in the P4 build, directory and `--expect-lanes` settings. Use the new FPGA demo only with stream firmware. Reports include raw `batches.csv`, `eyes.csv`, `summary.csv` and `report.json`, followed by a comparison report, timing and speedup CSVs, optional ISE utilization, and `throughput.svg`.

## Camera, video and ROI format

```powershell
.\Setup-Windows.ps1 -CameraAssets
.\Run-CPU.ps1 --camera 0 --batch 2
.\Run-FPGA.ps1 --port COM3 --camera 0 --batch 2 --wait-ms 35 --max-age-ms 250
.\Run-FPGA.ps1 --port COM3 --video 'D:\My recordings\test.mp4' --output 'RESULTS\runs\fpga-video.csv'
```

Reprogram P4 or P8 if a legacy build is loaded. Use Q or Escape to close the preview. Video replay processes the same encoded source with the same ROI rules on both paths. OpenCV must report valid, strictly increasing presentation timestamps. For codecs that fail this condition, supply the original ROI timestamps by NPZ. Video and ROI replay use source media time and run without artificial pauses. By default camera CSVs go into `RESULTS\runs`, and video/ROI CSVs can be requested with `--output`. Offline runs with an output path also write an ocular JSON report. To include measured camera timing in a combined report, add `--live PATH_TO_CAMERA_CSV`.

NPZ arrays are `frame_id` (increasing integers in uint32 range, N), `capture_ns` (increasing unsigned timestamp in nanoseconds, N), `pixels` (uint8, N×2×3×32×32, BGR planar), and `valid` (bool, N×2). The side axis is subject left then subject right. Optional `labels` (integers, N×2) use -1 for unlabeled, 0 for OPEN, 1 for CLOSED. Only valid eyes may have labels. An invalid eye slot can contain zeros. Use independently labeled held-out data with `Benchmark.ps1 --rois FILE --labeled`. The fixture labels no eyes. Camera frames and crops are kept in memory by the new demo.

## Reproducible assets

From the project root after setup:

```powershell
& .\RESULTS\runtime\Scripts\python.exe -B .\tools\check_assets.py
& .\RESULTS\runtime\Scripts\python.exe -B .\tools\pack_weights.py
& .\RESULTS\runtime\Scripts\python.exe -B .\tools\make_fixtures.py
```

To regenerate the original quantization locally from the included validated ONNX, use `.\PC\run.cmd pretrained prepare`, then repack and rebuild. This updates deployment hashes. Default ROI replay needs only the included eye model. Setup fetches the Google version-1 model for camera and video and displays its SHA-256 for your run record.
