# MicroBlaze and Spartan-6 P8 benchmark

The four-pair comparison yielded **1.784×** modeled speedup for a serial CPU and FPGA split at 50 MHz. A single P8 request took **34.16131 ms**, including UART input and output. The corresponding MicroBlaze execution floor was about **282 ms** per eye, giving a conservative offload ratio of **8.255×** under the timing model. [Reference comparison record](embedded.json)

## Workload and baseline

The benchmark uses four deterministic images, each with three BGR channels and a 32 × 32 spatial resolution, with the same integer network, weights, and output decision on both paths. The baseline runs on the MicroBlaze simulator in XMD 14.7 using hardware multiplication, multiply-high, and a barrel shifter. GCC 4.6.4 compiles the scalar integer C with `-O3` for MicroBlaze v8.50.c. The P8 RTL targets XC6SLX9-2FTG256 on the ALINX AX309. The baseline reflects the LX9 family and common 50 MHz clock. CPU and P8 run as separate simulation targets. [MicroBlaze reference C](../../PC/microblaze/eye.c) · [OpenVINO eye model](https://docs.openvino.ai/2023.3/omz_models_model_open_closed_eye_0001.html) · [AX309 manual](https://www.alinx.com/public/upload/file/AX309_User_Manual.pdf) · [LX9 MicroBlaze reference designs](https://www.avnet.com/fsp/opasdata/d120001/medias/docus/7/AES-S6MB-LX9-G-MicroBlaze-Hardware-Platform-Overview-Read-Me.pdf)

## Measurement and hardware design

| Path | Time | Measurement scope |
| --- | ---: | --- |
| MicroBlaze, one eye | Floor of 281.99998 to 282.79998 ms | Conservative instruction floor from pixel normalization through both scores |
| P8 CNN kernel | 2.44736 ms | 122,368 simulated clock cycles following input loading |
| P8 with UART | 34.16131 ms | First request start bit to end of the final reply stop bit at 1 Mbaud |

XMD sampled execution in 10,000-step blocks. The floor excludes the final block and one initial debugger step. A taken branch and its delay slot can consume one debugger step, which makes the floor conservative. The timing assumes at most one completed instruction per clock and omits memory and pipeline stalls. The UART test sends 3,109 bytes and receives 59 bytes after negotiation. It checks the CRC, sequence, frame and eye identity, both scores, and hardware counters. [MicroBlaze architecture reference](https://docs.amd.com/api/khub/documents/a3F8VhqERbOzU8MqcGlAdQ/content) · [UART testbench](../../tests/rtl/tb_stream_wire.v)

P8 shares each input across up to eight simultaneous output-channel multiply-accumulates. On-chip ROM holds the weights. Two memory banks alternate between layers, and the first accumulation includes the bias. Each eye requires 647,800 multiply-accumulates. The RTL testbench checks 3,770 intermediate values and both scores per image. All eight final scores matched across XMD, RTL, and the reference fixtures. [CNN RTL](../../FPGA/rtl/stream_cnn.v) · [RTL cycle record](kernel.json)

After placement and routing, the P8 build met its 20 ns constraint. ISE reported a 19.421 ns minimum period with zero setup and hold errors, 1,392 of 1,430 slices, 5,239 LUTs, and 12 DSP blocks. [Implementation record](implementation.json) · [Timing report](ise/stream_top.twr) · [Resource report](ise/stream_top_map.mrp)

## Paired-eye results

The CPU-only floor sums both CPU eye times. The serial split sums left-eye CPU time and the right-eye UART transaction. The ideal overlap model takes the longer of those two paths. The host joins each frame's two decisions into a count of closed eyes. Times are in milliseconds.

| Left and right crop | CPU-only floor | Serial split | Ideal overlap | Serial speedup | Closed eyes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0, 1 | 564.80 | 316.16 | 282.00 | 1.786× | 0 |
| 2, 3 | 564.80 | 316.56 | 282.40 | 1.784× | 2 |
| 1, 3 | 565.20 | 316.96 | 282.80 | 1.783× | 1 |
| 0, 0 | 564.00 | 316.16 | 282.00 | 1.784× | 0 |
| **Total** | **2,258.80** | **1,265.85** | **1,129.20** | **1.784×** | |

The smallest right-eye time difference was 247.84 ms. It bounds the extra host overhead the serial model could absorb before the modeled gain disappears. The four-pair run measured each UART transaction independently in RTL. Hardware end-to-end performance and fatigue classification accuracy require separate measurements. The laptop CPU used in the live monitor is a different execution environment. [Benchmark driver](../../tools/benchmark_embedded.py)

## Reproduction

The one-command run requires Windows, Python 3.11, and Xilinx ISE 14.7 with EDK. It compiles the CPU and RTL from source, executes the four transactions, prints the per-pair join, and writes `RESULTS/demo.json`. Icarus Verilog 13 is installed from pinned packages when needed. The second command verifies the archived records. [Repository setup](../../README.md)

```powershell
py -3.11 demo.py
py -3.11 tools/benchmark_embedded.py
```
