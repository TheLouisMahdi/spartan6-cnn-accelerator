# Eye-state accelerator validation

## Classification

One participant provided 256 eye crops in a single recording session. Visual review accepted 254. The split kept frames together and shared no exact images across training (126 crops), validation (64) and test (64). The floating-point and fixed-point models both produced the following held-out results.

| Actual eye state | Predicted open | Predicted closed |
| --- | ---: | ---: |
| Open | 32 | 0 |
| Closed | 0 | 32 |

In a separate implementation check, the CPU and hybrid replay agreed on 254 eye labels from 127 paired frames. This replay includes training data. The eight-lane RTL matched the integer reference scores for all 127 right-eye inputs. Accuracy on new people, different camera angles and brief blink events requires separately labeled recordings.

## Compute time

Each configuration processes the same two eye crops. The FPGA clock is 50 MHz. The CPU reference executes a compiled FP32 NEON kernel for a single 800 MHz Cortex-A9 core. Its timing model estimates instruction issue cycles with ideal cache behavior.

| Configuration | Derivation | Time per pair |
| --- | --- | ---: |
| Cortex-A9 alone | Instruction-based estimate for both eyes | 3.65654 ms |
| Four FPGA lanes | 2 × 199,041 board cycles | 7.96164 ms |
| Eight FPGA lanes | 2 × 124,728 simulated cycles | 4.98912 ms |
| Cortex-A9 and eight FPGA lanes | Longer of the two concurrent single-eye kernels | 2.49456 ms |

The projected compute speedup is 3.65654 / 2.49456 = **1.466×**. Both FPGA-only configurations take longer than the modeled CPU for two eyes. The split design gains time by processing the eyes concurrently. The estimate excludes capture, landmark detection, dispatch, data transfer and synchronization.

## Communication

On the physical four-lane board, the host's two-eye request took a median **72.31835 ms** and a 95th percentile **74.75966 ms** across 124 frames after three warm-up frames. The current UART sends 3,109 bytes and receives 59 bytes per offloaded eye. At 1 Mbaud with ten wire bits per byte, the wire time alone is 31.68 ms.

The projected hybrid advantage leaves 1.16198 ms per pair for overhead on the critical path. A hypothetical 30 MHz SPI link carrying those same bytes at eight clocks per byte would spend 0.84480 ms clocking the data, leaving 0.31718 ms for all other overhead. These figures assume continuous transfers. Driver scheduling, gaps and synchronization require measurement before a system-level speedup can be claimed.

## FPGA implementation

ISE placed and routed the personalized designs for the XC6SLX9 at a 20 ns clock constraint.

| Configuration | LUTs | DSP blocks | 18 Kb / 9 Kb RAM blocks | Reported minimum period |
| --- | ---: | ---: | ---: | ---: |
| Four lanes | 2,997 | 8 | 25 / 0 | 12.212 ns |
| Eight lanes, bounded arithmetic | 5,223 | 12 | 27 / 2 | 19.405 ns |

The eight-lane design occupied 1,426 of 1,430 slices. Its reported timing comes from place and route. Physical inference measurements in this report use the four-lane design. Model and replay identifiers accompany the unrounded comparison figures. [Machine-readable results](metrics.json)
