# Spartan-6 P8 technical architecture

## System and interfaces

```mermaid
flowchart LR
    CAM["Webcam or phone video"] --> CPU["Laptop: landmarks and planar BGR crops"]
    CPU --> HOST["Host: frame ID, eye side, sequence, CRC"]
    HOST -->|"XSDB / hw_server / USB programmer"| TAP["JTAG TAP / USER1"]
    TAP --> SCAN["jtag_scan: shift, CRC, staging RAM"]
    SCAN -->|"Request / acknowledge clock crossing"| CTRL["jtag_top: load, verify, start, reply"]
    CTRL --> P8["stream_cnn: eight channel lanes"]
    P8 --> CTRL
    CTRL -->|"Two scores and cycle counts per eye"| TAP
    TAP --> JOIN["Host: join by frame and eye"]
    JOIN --> PANEL["Binocular closure, PERCLOS and fatigue panel"]
    KEYS["AX309 buttons"] -->|"Read-only JTAG SAMPLE"| CPU
```

| Interface | Role |
| --- | --- |
| Webcam or phone video | OpenCV captures frames. MediaPipe locates the eyes. The host extracts, resizes and packs each eye into 3,072 bytes of planar BGR data. |
| JTAG configuration | XSDB drives the Xilinx programmer through `hw_server` and plays the ISE SVF. The programming script checks the target ID, DONE and USERCODE. |
| JTAG inference | `BSCAN_SPARTAN6` exposes USER1. At 12 MHz TCK, the host shifts a 3,084-byte request per eye and polls a 35-byte reply. The request carries sequence ID, frame ID, eye side, pixels and CRC-16. The reply includes status, both signed scores, two cycle counters and a model fingerprint. |
| JTAG buttons | XSDB uses SAMPLE to read the four active-low pins through the 612-bit boundary register, then reselects USER1. Software acts on new presses and assigns the inference mode. |
| UART inference | The alternate `stream_top` build uses the AX309 CP2102 USB-UART bridge at 1 Mbaud, 8N1. Its packet receiver and transmitter handle framing and CRC-16, and `stream_controller` loads and starts the same P8 kernel. |

The JTAG build handles one outstanding eye request. `jtag_scan` stages pixels in dual-clock block RAM and checks the packet CRC. A request toggle crosses into the 50 MHz domain through two synchronizer registers. `jtag_top` copies the staged pixels to the CNN while recalculating the pixel CRC, runs the core after verification, and publishes the stable reply with an acknowledge toggle. The host checks reply CRC, model fingerprint, sequence, frame ID and eye side. It joins two valid results for the same frame and treats missing or stale eyes as unavailable. [JTAG host](../PC/jtag_link.py) · [JTAG RTL](../FPGA/rtl/jtag_top.v) · [Scan RTL](../FPGA/rtl/jtag_scan.v) · [UART RTL](../FPGA/rtl/stream_top.v) · [Datasheets](SOURCES.md)

| Key | Execution |
| --- | --- |
| 1 | The host CPU classifies the left eye and P8 classifies the right. The panel joins the two results. |
| 2 | P8 and the laptop CPU each classify both eyes. Developer Tools compares their live model timings for the same crops. |
| 3 | P8 classifies both eyes. The live chart shows FPGA request and frame receipt-to-decision times. The benchmark chart shows the archived Cortex-A7 reference. |
| 4 | P8 classifies both eyes and the host releases its eye CNN. The host continues video capture, cropping, binocular aggregation and display. |

## CNN datapath

P8 broadcasts one activation to up to eight output-channel lanes. Synchronous weight ROMs deliver eight signed 16-bit weights per word. Distributed bias ROM supplies 48-bit values with the rounding offset folded in. Two on-chip activation banks alternate between layers. The bounded build uses 25-bit activations, 42-bit accumulators and 27-bit requantized values. The input expression is `257 * (pixel - 127) + (pixel == 255)`. A pipeline reads the activation and weights, multiplies the low and high parts, combines the partial products, and accumulates them. The controller drains the pipeline, requantizes, pools where applicable, writes results and advances to the next position or channel group. The final stage takes the spatial maximum separately for each class. [CNN RTL](../FPGA/rtl/stream_cnn.v) · [Quantization shifts](../FPGA/generated/omz_config.vh)

| Stage | Operation | Stored output | MACs per eye |
| --- | --- | --- | ---: |
| 0 | 3 × 3 convolution, ReLU, 2 × 2 max pooling, shift 14 | 10 × 15 × 15 | 243,000 |
| 1 | 3 × 3 convolution, ReLU, 2 × 2 max pooling, shift 14 | 20 × 6 × 6 | 259,200 |
| 2 | 3 × 3 convolution, shift 15 | 50 × 4 × 4 | 144,000 |
| 3 | 1 × 1 convolution, shift 15, spatial max per class | 2 scores | 1,600 |
| **Total** | | | **647,800** |

The RTL replay reports **122,368 cycles per eye**, including **108,440 product-valid cycles**, after the crop has been loaded. At 50 MHz those intervals are 2.44736 ms and 2.16880 ms respectively. The paired kernel time is 4.89472 ms. The eight lanes parallelize output channels within one eye. Two eyes reuse the same core sequentially. [RTL cycle record](thesis/kernel.json) · [UART RTL record](thesis/embedded.json)

## Implementation and limits

The target is the ALINX AX309 with an XC6SLX9-2FTG256C and a 50 MHz board clock. Xilinx ISE 14.7 synthesized, mapped, placed and routed each transport separately. The table uses final MAP and TRACE figures.

| Resource or timing | JTAG P8 | UART P8 | XC6SLX9 capacity or constraint |
| --- | ---: | ---: | ---: |
| Occupied slices | 1,393 | 1,392 | 1,430 |
| Slice LUTs, all uses | 4,709 | 5,239 | 5,720 |
| Slice LUTs used as logic | 4,613 | 5,209 | 5,720 |
| Slice registers, all uses | 2,612 | 2,624 | 11,440 |
| Registers used as flip-flops | 2,567 | 2,579 | 11,440 |
| DSP48A1 blocks | 12 | 12 | 16 |
| RAMB16BWER blocks | 28 | 27 | 32 |
| RAMB8BWER blocks | 2 | 2 | 64 half-blocks |
| Board clock minimum period | 18.461 ns | 19.421 ns | 20 ns |
| JTAG clock minimum period | 7.879 ns | | 83.333 ns |
| Setup / hold errors | 0 / 0 | 0 / 0 | 0 / 0 |

The FPGA reports quantify implemented logic as LUTs, flip-flops, DSPs and RAM blocks. They provide no equivalent NAND gate count. A LUT implements a programmable truth table, so its count cannot be relabeled as a gate count. The 18 Kb and 9 Kb RAM entries share the same physical pool. JTAG uses 97.4% of the slices and leaves 37, which limits expansion or a second eye core. On-chip storage holds the model and activations. The design uses no external memory controller. The XC6SLX9 fabric supplies programmable logic and has no integrated Cortex-A7 processor. [Family overview](https://docs.amd.com/api/khub/documents/zd3RzGl6jfg7bYjaTp0k2Q/content) · [UART MAP report](thesis/ise/stream_top_map.mrp) · [Release MAP and TRACE reports](https://github.com/TheLouisMahdi/spartan6-cnn-accelerator/releases/tag/v1.0.0)

## Embedded CPU references

Both reference processors execute the same fixed-point `infer_eye` C function on the same four crops, with identical integer weights and expected scores. The four output pairs match the FPGA exactly. The two references run on the host as instruction-level models and consume no XC6SLX9 resources. The deployed bitstream contains the P8 accelerator and its transport.

| Reference | Selection and integration | Timing method |
| --- | --- | --- |
| MicroBlaze v8.50.c | A Xilinx soft processor available in Spartan-6 LX9 reference platforms provides a fabric-era comparison at the AX309's 50 MHz clock. The driver compiles the common C with EDK MicroBlaze GCC 4.6.4 using hardware multiply, multiply-high and a barrel shifter. XMD 14.7 loads and steps the ELF in its MicroBlaze simulator. | Completed step blocks give a conservative instruction floor. The calculation allows one completed instruction per clock and omits memory and pipeline stalls. |
| Cortex-A7 ARMv7-A | An embedded application-core reference models one 800 MHz Cortex-A7, using NXP i.MX 7Solo as the frequency reference. Vitis GCC 12.2.0 compiles the same C for Cortex-A7 in ARM state. Unicorn 2.1.4 loads the bare-metal image, supplies the crop and reads two scores. Key 3 displays the recorded result. | The runner counts 2,176,535 visited ARM instruction slots per crop. The model uses at most two issue slots per cycle and omits dependency, branch, cache and memory stalls. |

[Fixed-point CPU kernel](../PC/microblaze/eye.c) · [MicroBlaze driver](../tools/benchmark_embedded.py) · [XMD harness](../tools/microblaze_iss.tcl) · [Cortex-A7 driver](../tools/benchmark_a7.py) · [Processor references](SOURCES.md#embedded-processor-references)

## Latency evidence

| Path | Per pair | Scope |
| --- | ---: | --- |
| P8 CNN | 4.895 ms | Two on-device kernel invocations, excluding data movement |
| AX309 JTAG | 37.731 ms | Physical host request to host reply |
| AX309 UART | 72.249 ms | Physical host request to host reply |
| MicroBlaze XMD | 564.700 ms | Conservative 50 MHz instruction floor |
| Cortex-A7 Unicorn | 2.721 ms | Optimistic 800 MHz instruction-issue floor |

For each transport, the paired figure averages the slowest of five measurements for each of the four fixed pairs. JTAG is **1.91× faster than UART** in these physical tests and **14.97× faster than the modeled MicroBlaze floor** for the same pairs. The earlier **8.25×** result compares one FPGA eye request at the simulated UART pins against the MicroBlaze floor. The Cortex-A7 record establishes matching scores and an issue floor. Real Cortex-A7 timing and its speed relative to the FPGA remain unmeasured. [Physical JTAG](thesis/board-jtag.json) · [Physical UART](thesis/board.json) · [MicroBlaze](thesis/embedded.json) · [Cortex-A7](thesis/cortex-a7.json)

The JTAG request payload alone takes at least 2.056 ms to shift per eye at 12 MHz. The kernel accounts for about 13% of the measured JTAG pair latency. The rest includes host and programmer work, scan transfers, staging, CRC checks and reply polling. The archived fixed-crop benchmark begins after preprocessing. Key 3 measures the additional live path from host frame receipt to the updated fatigue decision. [Physical JTAG record](thesis/board-jtag.json) · [Live timing code](../PC/accelerator_demo.py)
