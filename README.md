# Spartan-6 eye-state accelerator

An undergraduate project that classifies each eye as open or closed on an ALINX AX309 board with a Xilinx Spartan-6 LX9 FPGA. The host locates the eyes, draws their bounding boxes and tracks changes across frames to count blinks. A four-layer convolutional network classifies each 32 × 32 BGR eye crop.

The Verilog implementation runs at 50 MHz. Its four-lane (P4) and eight-lane (P8) configurations compute several convolution products each clock and reuse intermediate values in on-chip memory. The host also supports a split workload in which one CPU core processes one eye while the FPGA processes the other.

## Results

| Execution mode | CNN time per pair of eyes | Evidence |
| --- | ---: | --- |
| Cortex-A9, one 800 MHz core with NEON | 3.657 ms | Instruction-based estimate |
| Spartan-6 P4, both eyes in sequence | 7.962 ms | Board cycle counters |
| Spartan-6 P8, both eyes in sequence | 4.989 ms | RTL simulation |
| Cortex-A9 and P8, one eye each | 2.495 ms | Estimate with full overlap |

The split workload projects a **1.47× kernel speedup** over the Cortex-A9 alone. On the physical P4 board, the median host request for two eyes took **72.318 ms** including UART communication. End-to-end speedup on a physical Cortex-A9 paired with P8 remains unmeasured.

The personalized model classified **64 of 64 held-out eye crops** correctly in one recording session. The repository contains the public baseline ROM and the code for personalization. The accuracy result belongs to the locally trained model. [Validation report](RESULTS/validation.md)
