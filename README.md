# Spartan-6 CNN accelerator

This project compares the same pretrained Intel Open Model Zoo `open-closed-eye-0001` CNN on a Windows CPU and an ALINX AX309 FPGA. Both receive the same 3×32×32 BGR eye tensors. The native CPU path uses batched OpenCV DNN. The FPGA runs the whole fixed-point CNN in Verilog, including convolution, ReLU, max pooling, the final 1×1 classifier and spatial global max.

- Start with [DELIVERY.md](DELIVERY.md) for the verified Windows product and `Deliver-Windows.ps1`. [START_HERE_WINDOWS.md](START_HERE_WINDOWS.md) documents the individual commands.
- Build P4 for the new four-lane stream. P8 is an experimental eight-lane build. P1/P2 are the original comparison builds.
- [ARCHITECTURE.md](ARCHITECTURE.md), [NUMERIC_CONTRACT.md](NUMERIC_CONTRACT.md), [PROTOCOL.md](PROTOCOL.md) and [PERFORMANCE_MODEL.md](PERFORMANCE_MODEL.md) describe the implementation and analytical limits.
- [VALIDATION_STATUS.md](VALIDATION_STATUS.md) and [REQUIREMENTS_TRACE.csv](REQUIREMENTS_TRACE.csv) map implementation to permanent evidence.
- The original commands are in [RUN.md](RUN.md). The baseline results are in [RESULTS/PROJECT_RESULTS.md](RESULTS/PROJECT_RESULTS.md) and [RESULTS/results.json](RESULTS/results.json).

**HISTORICAL** on the original build, the FPGA CNN took about 7.35 ms per eye, and one separate live run measured 128.4 ms per pair including transport. The tested laptop ran the CNN faster. The supplied reports record 76.2% CEW eye-state accuracy, 75.8% macro-F1 and exact fixed-point agreement on 4,846 eyes. These figures describe the earlier work.

**Current Windows delivery:** P4 was built with ISE 14.7, met routed timing, and was programmed on the physical XC6SLX9 through a verified Xilinx cable. The CPU and physical UART paths were exercised on this machine. See [DELIVERY.md](DELIVERY.md), [validation status](VALIDATION_STATUS.md) and [measured results](RESULTS/delivery/measurement.json). The synthetic fixture is unlabeled; no new accuracy result is claimed. The ocular display is an educational demonstration using eye-state and capture timestamps.
