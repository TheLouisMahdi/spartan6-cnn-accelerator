# Engineering decisions

| Decision | Rationale |
|---|---|
| Keep the official OMZ graph and existing weight quantization | Maintains the baseline's trained model, class semantics, dataset history and reproducibility without a new training dependency. |
| Make P4 the default build | Independent channel lanes, safe tail behavior and an analytical 8-DSP budget leave headroom on LX9. Actual fit and timing require ISE. |
| Include P8 experimentally | Approximately 2.95× estimated original-P2 kernel ratio at the same clock. Consumes the nominal DSP count, making fit and timing risk higher. |
| Pack weights by channel group and tap | One wide read per clock yields independent weights for all lanes without replicated full-network copies. Separate weight ROM pages limit BRAM rounding. |
| Keep 32-bit activations and 48-bit sums | Preserves all original fixed-point integer results. Split multiplication uses two DSP-compatible terms. Application precision changes only when explicitly chosen. |
| Time-multiplex one engine across eyes | Bounded storage and weight reuse. The UART is slower than the kernel and naturally supplies a useful input guard. |
| Two 1,536-byte fragments per eye and at most two outstanding eyes | Both fit the existing mailbox. Sequential UART data transfer overlaps CNN work and reply transmission without a second full image bank. |
| Keep raw BGR bytes | Resizing below 32×32 or grayscale changes model inputs. Compression adds a decoder and variable admission timing without measured benefit here. |
| Use the original ROI rules and OpenCV DNN | Minimal camera workflow changes and a native batched CPU comparison. A separate exact integer reference verifies board arithmetic. |
| Use capture-time ocular observables | Late and dropped frames can otherwise appear to be fresh closures. Policy and unknown margin are configurable engineering heuristics. |
| Keep old OMZ and TinyEye research workflows | Existing archived evidence can be reproduced independently. The new fixed-UART production stream does not depend on TinyEye assets or old Git history. |
