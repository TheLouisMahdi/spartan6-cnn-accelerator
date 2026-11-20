# Performance model and resource budget

All new numbers in this file are **ANALYTICAL_ESTIMATE** unless labeled otherwise. The board limits and source constants are **STATIC_CHECK**. FPGA time uses the nominal 50 MHz board oscillator.

## Convolution and cycle schedule

| Stage | Evaluated sites/channel | Terms/site | Outputs | MACs/eye | P1 active | P2 active | P4 active | P8 active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Conv1 | 900 | 27 | 10 | 243,000 | 243,000 | 121,500 | 72,900 | 48,600 |
| Conv2 | 144 | 90 | 20 | 259,200 | 259,200 | 129,600 | 64,800 | 38,880 |
| Conv3 | 16 | 180 | 50 | 144,000 | 144,000 | 72,000 | 37,440 | 20,160 |
| Classifier | 16 | 50 | 2 | 1,600 | 1,600 | 800 | 800 | 800 |
| Total | | | | **647,800** | **647,800** | **323,900** | **175,940** | **108,440** |

For a layer with (G=ceil(C/lanes)) channel groups, (N) evaluated sites per channel, (K) terms and (M) stored/reduced sites per channel, active clocks are (G N K). CNN service clocks are (G N (K+H) + M C + M G). (H=6) for the original three bias, two drain and one quantize clock. (H=5) for the stream's one bias, three drain and one quantize clock. Writes/reductions use (MC), and spatial advance uses (MG). The tail remains partially occupied for groups whose output counts do not divide the lane count. The final two-channel layer uses at most two lanes.

| Variant | CNN clocks/eye | Non-MAC clocks | CNN ms/eye at 50 MHz | Kernel eyes/s | P2 kernel time / variant |
|---|---:|---:|---:|---:|---:|
| Original P1 | 731,676 | 83,876 | 14.634 | 68.34 | 0.50× |
| Original P2 | 367,739 | 43,839 | 7.355 | 135.97 | 1.00× |
| Stream P4 | 199,041 | 23,101 | 3.981 | 251.20 | 1.85× |
| Stream P8 experimental | 124,728 | 16,288 | 2.495 | 400.87 | 2.95× |

FPGA result service adds roughly 1,540 clocks to CNN cycles for the second-fragment copy and handshakes. The table assumes the 20 ns constraint closes. The desired approximately 3× target is approachable analytically with P8, while P4 is the default with DSP and routing headroom.

## Fixed communication budget

An 8N1 byte costs 10 µs. An eye sends 1,549 + 1,536 payload bytes and two 12-byte envelopes. A result returns 47 payload bytes and one 12-byte envelope.

| Scope | Host to board | Board to host |
|---|---:|---:|
| Raw BGR per binocular frame | 6,144 B / 61.44 ms | — |
| Stream one eye | 3,109 B / 31.09 ms | 59 B / 0.59 ms |
| Stream binocular frame | 6,218 B / 62.18 ms | 118 B / 1.18 ms |
| Stream HELLO once per session | 12 B / 0.12 ms | 28 B / 0.28 ms |
| Original stop-and-wait per eye | 3,126 B / 31.26 ms | 68 B / 0.68 ms |

One eye at a time on P4 has an ideal lower bound near 35.69 ms from first transmitted byte to last received byte. With two credits and sustained ordered traffic, the RX ceiling is about 32.16 eyes/s, or 16.08 complete frames/s. USB/driver buffering, host preparation, batch waiting, scheduling and publication can reduce those rates. Four-frame batches can need more than 250 ms for the oldest live frame even with ideal wire utilization. Defaults use a two-frame limit with 35 ms partial flush. Benchmark window=1 and window=2 isolate the transport effect. No payload coding is used because the BGR inputs must match and there is no measured compression benefit on representative eye ROIs.

## XC6SLX9 budget

**STATIC_CHECK** DS160 table 1 gives 1,430 slices, 5,720 LUTs, 11,440 FFs, 16 DSP48A1 slices and 32 physical 18 Kb BRAMs. The BRAM layout assumes 1,024×18 blocks for aligned ROM and activation pages.

| Resource | P4 planned | P8 planned | Notes |
|---|---:|---:|---|
| DSP48A1 | 8 | 16 | Two signed multiplies per lane; summation, addressing and counters in fabric |
| Coefficients, BRAM18 | 12 | 16 | 3×64-bit or 2×128-bit synchronous 1,024-word ROM pages |
| Activations, BRAM18 | 12 | 12 | 2 banks × 3 pages × 2 blocks |
| UART mailbox, BRAM18 | 1 | 1 | 2,048×8 writable mailbox, no initialization dependence |
| BRAM18 subtotal | 25 | 29 | Bias ROM and TX reply use fabric |
| LUT estimate | 1,600–2,920 | 2,400–4,240 | Allow 200–330 per lane plus 800–1,600 for memories/muxes, control/UART and display |
| FF estimate | about 2,100 | about 3,000 | 225 datapath bits/lane plus about 1,200 shared and BRAM interface bits before packing |

These are architectural budgets, not XST reports. Inspect synthesized memories for full 18 Kb initialized ROM blocks, DSP mapping and routed slack at 20 ns. XCN11014 documents the 9 Kb initialization limitation. P8 consumes the entire nominal DSP budget and has less routing/BRAM margin. No production Fmax or utilization is available until ISE runs.

## Timing and accuracy evidence

Use matching prepared tensors and batch shapes for CPU and FPGA. Compare CPU FP32 `setInput + forward` to hardware CNN clocks for model-only scope, and the CPU and FPGA prepared-input request envelopes for host-visible service scope. For an earlier FPGA build use the same benchmark input and settings for the ratio (T_{baseline}/T_{optimized}). The camera CSV separately reports preprocessing, queue/batch wait, capture-to-batch-completion latency, stale frames and gaps. Serial host write/read calls and analytical wire occupancy have different boundaries and may overlap kernel time. Do not sum or subtract them as disjoint wall time.

**HISTORICAL** original P2 board record 7.35 ms/eye, 14.71 ms/pair compute, 128.4 ms live mean pair request. Laptop inference was faster. Historical CEW 76.2% accuracy and 75.8% macro-F1, 4,846 eyes with zero exact fixed-logit mismatches. **NOT_RUN** for all new target builds, hardware, latency, speed and quality measurements.
