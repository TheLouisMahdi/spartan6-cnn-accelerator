# Architecture

```mermaid
flowchart TD
    A["Camera, video or saved ROI"]
    B["Canonical BGR eye tensors"]
    C["Batch of up to four frames"]
    D["OpenCV DNN on CPU"]
    E["Credit-based AX309 UART"]
    F["Fixed-point CNN lanes"]
    G["Capture-time ocular metrics"]
    A --> B --> C
    C --> D --> G
    C --> E --> F --> G
```

The eye-state network and classification rules are common across launch modes. For the native comparison, OpenCV evaluates the pinned pretrained graph in FP32. The board evaluates its existing fixed-point conversion. The exact CPU reference uses the exported integer weights and is the authority for bitwise comparisons. MediaPipe landmarks, ROI extraction, validity handling and ocular aggregation run on the host.

## Accelerator

```mermaid
flowchart LR
    A["Activation RAM"]
    W["Packed weight ROM"]
    M["Parallel output-channel MACs"]
    Q["Rounding and pooling"]
    B["Alternate RAM or logits"]
    A --> M
    W --> M --> Q --> B
```

P4 broadcasts one signed input activation every issue clock. Each live lane reads a different coefficient from its slice of the same registered ROM word and maintains its own accumulator. P8 uses the same state machine and eight slices. Each 32×16 product is reconstructed from two registered DSP-sized products. A separate product-join register keeps that addition out of the accumulator feedback path. The initial bias is read from a small lane-packed distributed ROM. All terms for a group of output channels are issued together. The sequencer visits a spatial position and its pool members, drains the pipeline, applies requantization, reduces the max and commits valid channels one at a time to the opposite bank. The next group naturally masks the tail. The last layer runs two lanes per site and performs a signed global max for each output.

The stage order is ISSUE (synchronous activation and weight read), registered partial multiply, registered product join, and accumulator commit. There are three drain clocks after the last issue. Reset clears pipeline valid bits and cancels busy. For a fresh start the ingress commits all 3,072 bytes before asserting start. SRAM contents need no reset. A is written by ingress only when idle. Reading a bank and writing the result bank use distinct storage in each layer. Manual start or input writes while busy have no effect.

Two 3×1,024-word activation banks hold all intermediates on chip. Each page is 32 bits. The 3,072-input tensor overlays layer 2's 720-element destination in bank A. Bank B holds up to 2,250 values. Coefficient pages use 1,024 wide words, 16 bits per lane. P4 needs three pages and P8 two. No per-sample weight reload occurs. The ROM contents are exported from the original quantized model.

## Serial ownership

The packet mailbox is shared by CRC-checked fragment copies and the packet receiver. Once a fragment is committed, the controller releases the parser and copies one byte per clock. The next packet's header grants more than 5,000 clocks before it can write that mailbox. At fixed UART speed the core finishes before the next eye's first fragment is committed. UART RX of the next eye, work on the current eye, and UART TX of a prior reply can overlap. The core processes one eye at a time. At most two eyes are outstanding from the host, and one live result packet owns the TX buffer at a time. See [PROTOCOL.md](PROTOCOL.md).

## Defense map

| Contribution | Implementation | Owner-side evidence |
|---|---|---|
| Fully RTL fixed CNN | `stream_cnn.v`, pinned ROM | `tb_stream_cnn.v` compares 3,770 layer writes and both logits for each fixture |
| Genuine channel-level parallelism | P4/P8 PE generate loops and independent ROM slices | Test counts valid lanes and work cycles, including tails and drain |
| Efficient fixed-baud transfer | `stream_controller.v`, `accelerator_link.py` | `tb_stream_wire.v` measures RX and TX overlap and checks recovery |
| Identical-input comparison | `accelerator_bench.py`, `generate_report.py` | Raw ordered eyes and batch rows, exact hardware/integer comparison |
| Ocular demonstration | `accelerator_demo.py`, `ocular_metrics.py` | Missing/stale observations, original-time metrics and replay |
