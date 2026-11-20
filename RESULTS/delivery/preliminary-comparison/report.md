# Measurements from supplied run records

| Run | Backend | Batch unit | Batch | Credit | Median request (ms) | p95 request (ms) | Eyes/s | Paired frames/s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | CPU FP32 | eyes | 1 | 1 | 0.454 | 0.611 | 2272.46 | - |
| 1 | FPGA stream P4 | eyes | 1 | 1 | 41.799 | 43.632 | 23.72 | - |
| 1 | CPU FP32 | eyes | 1 | 2 | 0.404 | 0.636 | 2332.48 | - |
| 1 | FPGA stream P4 | eyes | 1 | 2 | 41.630 | 43.815 | 23.74 | - |
| 1 | CPU FP32 | frames | 1 | 1 | 0.499 | 0.798 | 3156.65 | 1262.66 |
| 1 | FPGA stream P4 | frames | 1 | 1 | 82.605 | 86.428 | 23.77 | 9.51 |
| 1 | CPU FP32 | frames | 1 | 2 | 0.503 | 0.763 | 3247.65 | 1299.06 |
| 1 | FPGA stream P4 | frames | 1 | 2 | 72.096 | 75.072 | 26.57 | 10.63 |
| 1 | CPU FP32 | frames | 2 | 1 | 0.593 | 0.967 | 4229.19 | 1691.68 |
| 1 | FPGA stream P4 | frames | 2 | 1 | 84.288 | 170.831 | 23.79 | 9.52 |
| 1 | CPU FP32 | frames | 2 | 2 | 0.534 | 0.835 | 4419.77 | 1767.91 |
| 1 | FPGA stream P4 | frames | 2 | 2 | 73.916 | 136.571 | 28.17 | 11.27 |
| 1 | CPU FP32 | frames | 4 | 1 | 0.716 | 0.966 | 6948.59 | 2779.44 |
| 1 | FPGA stream P4 | frames | 4 | 1 | 206.765 | 254.178 | 24.05 | 9.62 |
| 1 | CPU FP32 | frames | 4 | 2 | 0.738 | 1.116 | 6533.68 | 2613.47 |
| 1 | FPGA stream P4 | frames | 4 | 2 | 166.581 | 198.156 | 30.01 | 12.00 |

Prepared-input timings include backend input handling. CPU model and FPGA CNN cycles are reported separately in timing.csv.
A speedup below 1 means the candidate took longer for that scope. Compare rows with the same workload.

| Baseline | Candidate | Scope | Batch unit | Batch | Credit | Speedup |
|---|---|---|---|---:|---:|---:|
| CPU FP32 | FPGA stream P4 | kernel | eyes | 1 | 1 | 0.092 |
| CPU FP32 | FPGA stream P4 | prepared-input request | eyes | 1 | 1 | 0.011 |
| CPU FP32 | FPGA stream P4 | kernel | eyes | 1 | 2 | 0.082 |
| CPU FP32 | FPGA stream P4 | prepared-input request | eyes | 1 | 2 | 0.010 |
| CPU FP32 | FPGA stream P4 | kernel | frames | 1 | 1 | 0.050 |
| CPU FP32 | FPGA stream P4 | prepared-input request | frames | 1 | 1 | 0.006 |
| CPU FP32 | FPGA stream P4 | kernel | frames | 1 | 2 | 0.052 |
| CPU FP32 | FPGA stream P4 | prepared-input request | frames | 1 | 2 | 0.007 |
| CPU FP32 | FPGA stream P4 | kernel | frames | 2 | 1 | 0.063 |
| CPU FP32 | FPGA stream P4 | prepared-input request | frames | 2 | 1 | 0.007 |
| CPU FP32 | FPGA stream P4 | kernel | frames | 2 | 2 | 0.056 |
| CPU FP32 | FPGA stream P4 | prepared-input request | frames | 2 | 2 | 0.007 |
| CPU FP32 | FPGA stream P4 | kernel | frames | 4 | 1 | 0.031 |
| CPU FP32 | FPGA stream P4 | prepared-input request | frames | 4 | 1 | 0.003 |
| CPU FP32 | FPGA stream P4 | kernel | frames | 4 | 2 | 0.031 |
| CPU FP32 | FPGA stream P4 | prepared-input request | frames | 4 | 2 | 0.004 |
