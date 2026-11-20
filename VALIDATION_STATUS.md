# Validation status

| Check | Status | Scope |
|---|---|---|
| Baseline archive inventory and SHA-256 | STATIC_CHECK | Input archive and ZIP comment recorded. Baseline historical evidence preserved. |
| Model and fixture preparation | STATIC_CHECK | Weight-page repack and hand-loop integer fixture generation from shipped ROM. No training. |
| Python source parsing and Tcl completeness | STATIC_CHECK | Source grammar/completeness checks only. |
| RTL/host review | STATIC_CHECK | Mailbox/fragment bounds, result byte offsets, clocks, pipeline drain, tail lane counts and register widths traced from source. |
| Asset/manifest closure | STATIC_CHECK | Archive path inventory, per-file hashing, ZIP CRC integrity, reference assets and entry points checked. |
| CPU / software tests | NOT_RUN | Execute `Test-All.ps1 -SoftwareOnly`. |
| Original and new RTL tests | NOT_RUN | Execute `Test-All.ps1 -Icarus …`. |
| ISE synthesis, bitstream/DSP/BRAM utilization and routing | NOT_RUN | Run each desired build. Require timing evidence before programming. |
| Hardware replay, latency, throughput and labeled accuracy | NOT_RUN | Program the build, then run `Benchmark.ps1 --acceptance` and optionally supply real held-out labels. |
| Original baseline performance and accuracy | HISTORICAL | Data in `RESULTS/PROJECT_RESULTS.md` and `RESULTS/results.json`. |

Only source/data inspection and deterministic asset generation were performed for this delivery. No project software tests, RTL simulation, synthesis/implementation, benchmark, training or device commands were executed. A successful benchmark run reports exact FPGA logits for the rows actually exercised. It does not establish generalization or a clinical endpoint.
