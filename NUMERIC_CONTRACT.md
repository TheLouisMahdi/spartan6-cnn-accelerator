# Numeric contract

The bundled Intel Open Model Zoo graph uses planar 3×32×32 uint8 BGR after OpenCV bilinear resize of the shared eye crop. The original float preprocessing is `(pixel - 127) / 255`. The fixed input is `floor((pixel-127)*65536/255 + 1/2)`. For all possible bytes this equals `(pixel-127)*257 + (pixel==255)`; values range from -32,639 to 32,897.

| Stage | Output shape | Weights | Shift | Output fractional bits |
|---|---:|---:|---:|---:|
| Input | 3×32×32 | — | — | 16 |
| Valid 3×3 convolution, 2×2 max pooling and ReLU | 10×15×15 | Q14 | 14 | 16 |
| Valid 3×3 convolution, 2×2 max pooling and ReLU | 20×6×6 | Q14 | 14 | 16 |
| Valid 3×3 convolution | 50×4×4 | Q15 | 15 | 16 |
| Valid 1×1 classifier, signed global max | 2 | Q13 | 15 | 14 |

The second convolution yields 13×13 before pooling. Its trailing row and column are ignored under floor-mode pooling. RTL only computes the included sites. Max and ReLU commute, so the first two layers reduce then clamp to zero. The last two layers keep signed values. Global max starts at the signed minimum for each classifier channel.

- Weights are signed 16-bit using the original independent power-of-two layer scales. Bias words are signed 48-bit and already fused into accumulator units. Each dot begins from its bias; no extra bias or output normalization is applied.
- Activations are signed 32-bit two's complement. Split as signed high 15 bits times `2^17`, plus unsigned low 17 bits. The low operand is zero-prefixed to a signed 18-bit positive value. The DSP partial products are full precision.
- Add half an output step before arithmetic right shift (nearest, ties toward +infinity for both signs). The RTL retains the low 32 bits of the shifted signed value. For the pinned model this never wraps or saturates. The exact host reference checks the 32-bit range.
- **STATIC_CHECK** exporter bounds in `deployment.json` are less than (2^{47}), including every prefix dot with signs ignored. Largest bound 21,668,387,227,548 plus shift rounding remains below (2^{47}). Output absolute bounds after shift are below (2^{31}).
- The ONNX/ROM native order is CLOSED then OPEN, as interpreted by the original pinned gaze-demo semantics. The host reorders to OPEN then CLOSED. CLOSED requires a strictly greater CLOSED logit; ties are OPEN. FPGA returns logits in native order and an independently checked class. The optional demo margin uses logit units after fixed dequantization.

**STATIC_CHECK** ONNX SHA-256 `4daa100034482525a26c9afb9297c16580a531189e66e3d2b2ac7d32becfd593`. The original integer asset digests are in `deployment.json`; new packed assets in `FPGA/generated/stream_assets.json`.

The native CPU path keeps the original float precision, which differs from board quantization. The benchmark reports float-vs-fixed error and class disagreement, with default screening tolerance `abs_error <= 0.02 + 0.002*abs(fixed_real)`. This screening tolerance is a predeclared reporting choice. Exact FPGA acceptance requires equality of both native fixed logits after class reordering.
