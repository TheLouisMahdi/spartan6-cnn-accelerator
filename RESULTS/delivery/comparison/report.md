# Measurements from supplied run records

| Run | Backend | Batch unit | Batch | Credit | Median request (ms) | p95 request (ms) | Eyes/s | Paired frames/s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | CPU FP32 | eyes | 1 | 1 | 0.368 | 0.473 | 2710.10 | - |
| 1 | FPGA stream P4 | eyes | 1 | 1 | 41.194 | 45.766 | 23.97 | - |
| 1 | CPU FP32 | eyes | 1 | 2 | 0.370 | 0.472 | 2729.47 | - |
| 1 | FPGA stream P4 | eyes | 1 | 2 | 40.719 | 43.556 | 24.13 | - |
| 1 | CPU FP32 | frames | 1 | 1 | 0.459 | 0.697 | 3440.23 | 1376.09 |
| 1 | FPGA stream P4 | frames | 1 | 1 | 82.128 | 87.271 | 23.97 | 9.59 |
| 1 | CPU FP32 | frames | 1 | 2 | 0.457 | 0.643 | 3548.74 | 1419.50 |
| 1 | FPGA stream P4 | frames | 1 | 2 | 72.103 | 74.464 | 26.65 | 10.66 |
| 1 | CPU FP32 | frames | 2 | 1 | 0.473 | 0.817 | 4819.07 | 1927.63 |
| 1 | FPGA stream P4 | frames | 2 | 1 | 83.848 | 169.921 | 23.91 | 9.56 |
| 1 | CPU FP32 | frames | 2 | 2 | 0.490 | 0.798 | 4741.00 | 1896.40 |
| 1 | FPGA stream P4 | frames | 2 | 2 | 72.626 | 136.151 | 28.36 | 11.34 |
| 1 | CPU FP32 | frames | 4 | 1 | 0.852 | 1.112 | 5982.97 | 2393.19 |
| 1 | FPGA stream P4 | frames | 4 | 1 | 209.328 | 254.561 | 23.91 | 9.56 |
| 1 | CPU FP32 | frames | 4 | 2 | 0.763 | 0.981 | 6575.57 | 2630.23 |
| 1 | FPGA stream P4 | frames | 4 | 2 | 166.446 | 198.090 | 30.09 | 12.04 |

Prepared-input timings include backend input handling. CPU model and FPGA CNN cycles are reported separately in timing.csv.
A speedup below 1 means the candidate took longer for that scope. Compare rows with the same workload.

| Baseline | Candidate | Scope | Batch unit | Batch | Credit | Speedup |
|---|---|---|---|---:|---:|---:|
| CPU FP32 | FPGA stream P4 | kernel | eyes | 1 | 1 | 0.075 |
| CPU FP32 | FPGA stream P4 | prepared-input request | eyes | 1 | 1 | 0.009 |
| CPU FP32 | FPGA stream P4 | kernel | eyes | 1 | 2 | 0.074 |
| CPU FP32 | FPGA stream P4 | prepared-input request | eyes | 1 | 2 | 0.009 |
| CPU FP32 | FPGA stream P4 | kernel | frames | 1 | 1 | 0.049 |
| CPU FP32 | FPGA stream P4 | prepared-input request | frames | 1 | 1 | 0.006 |
| CPU FP32 | FPGA stream P4 | kernel | frames | 1 | 2 | 0.047 |
| CPU FP32 | FPGA stream P4 | prepared-input request | frames | 1 | 2 | 0.006 |
| CPU FP32 | FPGA stream P4 | kernel | frames | 2 | 1 | 0.049 |
| CPU FP32 | FPGA stream P4 | prepared-input request | frames | 2 | 1 | 0.006 |
| CPU FP32 | FPGA stream P4 | kernel | frames | 2 | 2 | 0.053 |
| CPU FP32 | FPGA stream P4 | prepared-input request | frames | 2 | 2 | 0.007 |
| CPU FP32 | FPGA stream P4 | kernel | frames | 4 | 1 | 0.038 |
| CPU FP32 | FPGA stream P4 | prepared-input request | frames | 4 | 1 | 0.004 |
| CPU FP32 | FPGA stream P4 | kernel | frames | 4 | 2 | 0.034 |
| CPU FP32 | FPGA stream P4 | prepared-input request | frames | 4 | 2 | 0.005 |
