# Validation status — Windows delivery, 2026-11-20

| Check | Status | Evidence |
|---|---|---|
| Input ZIP CRC and original 156-file SHA256 manifest | PASS | `RESULTS/delivery/connections.json` and `input-archive-manifest.sha256`. |
| Pinned dependencies and packaged model/fixture | PASS | `RESULTS/delivery/setup-verified.log`, `installed-packages.txt`, hash-locked wheelhouse. |
| Software tests in isolated Python 3.11 environment | PASS | 132 tests, one optional synthetic-training skip; `RESULTS/delivery/software-final.log`. |
| Baseline regression stages 0–5 | PASS | `RESULTS/delivery/baseline-regression.log`, `RESULTS/runs/regression_16b93ebc293f`. Includes pretrained arithmetic, P1/P2 CNN, system UART, pretrained UART and timing simulation. |
| Stream P4/P8 arithmetic and P4 full bit-level UART | PASS | `RESULTS/delivery/stream-verified.log`, `RESULTS/runs/stream-verified`. |
| P4 ISE synthesis, map, routing, bitstream and SVF | PASS | `RESULTS/build-p4/build.json` and `.syr`, `.mrp`, `.par`, `.twr`. Zero timing errors, 12.721 ns reported minimum period; actual operating clock 50 MHz. |
| Physical JTAG identity and programming | PASS | `jtag-reconnected.log`, `RESULTS/build-p4/run-program.log`: XC6SLX9 IDCODE 24001093, DONE asserted, USERCODE 41454545. |
| CPU/FPGA product replay | PASS | `RESULTS/delivery/cpu-product.log` and `fpga-product.log`; 7 frames each, zero failures. Invalid input slots remain unavailable. |
| Physical P4/CPU benchmark | PASS | `RESULTS/runs/bench-p4-physical`: zero exact logit mismatches. The final isolated measurement is under `bench-p4-final` and `RESULTS/delivery/measurement.json`. |
| New labeled real-world accuracy | NOT_RUN | Bundled replay is synthetic and unlabeled. |
| P8 ISE build and physical programming | NOT_RUN | Experimental P8 is simulated only. |
| Original baseline performance and accuracy | HISTORICAL | Original `RESULTS/PROJECT_RESULTS.md` and `RESULTS/results.json`; not measurements of this machine. |

FPGA kernel time comes from its cycle counter at 50 MHz. Request time and throughput include physical UART traffic. CPU uses native OpenCV DNN FP32 with four threads. NumPy integer inference is the arithmetic reference, not the CPU speed baseline. Software protocol tests use scoped doubles; physical acceptance uses COM26.
