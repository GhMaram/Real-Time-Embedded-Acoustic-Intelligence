# AcousticSense RT — Benchmark analysis

**OPERATOR-LABELLED HARDWARE CAPTURE — PROVENANCE REVIEW REQUIRED**

Campaign coverage: 24/24 runs.

| Run | Valid / received | Inference mean (ms) | Response P95 (ms) | Response max observed (ms) | Misses | CPU mean (%) |
|---|---:|---:|---:|---:|---:|---:|
| RTOS-FP32-L00-R01 | 50/50 | 73.351 | 73.475 | 73.505 | 0 | 7.735 |
| RTOS-FP32-L00-R02 | 50/50 | 73.351 | 73.475 | 73.505 | 0 | 7.857 |
| RTOS-FP32-L00-R03 | 50/50 | 73.350 | 73.476 | 73.505 | 0 | 7.735 |
| RTOS-FP32-L25-R01 | 50/50 | 96.086 | 96.218 | 96.235 | 0 | 33.531 |
| RTOS-FP32-L25-R02 | 50/50 | 96.093 | 96.216 | 96.235 | 0 | 32.449 |
| RTOS-FP32-L25-R03 | 50/50 | 96.086 | 96.215 | 96.235 | 0 | 33.939 |
| RTOS-FP32-L50-R01 | 50/50 | 143.928 | 144.170 | 144.171 | 50 | 56.959 |
| RTOS-FP32-L50-R02 | 50/50 | 143.926 | 144.161 | 144.161 | 50 | 58.592 |
| RTOS-FP32-L50-R03 | 50/50 | 143.930 | 144.167 | 144.172 | 50 | 59.327 |
| RTOS-FP32-L75-R01 | 50/50 | 300.239 | 300.824 | 300.824 | 50 | 81.531 |
| RTOS-FP32-L75-R02 | 50/50 | 300.235 | 300.820 | 300.822 | 50 | 83.469 |
| RTOS-FP32-L75-R03 | 50/50 | 300.238 | 300.820 | 300.821 | 50 | 83.265 |
| RTOS-INT8-L00-R01 | 50/50 | 21.801 | 21.925 | 21.965 | 0 | 2.959 |
| RTOS-INT8-L00-R02 | 50/50 | 21.801 | 21.925 | 21.965 | 0 | 2.939 |
| RTOS-INT8-L00-R03 | 50/50 | 21.801 | 21.925 | 21.965 | 0 | 2.939 |
| RTOS-INT8-L25-R01 | 50/50 | 26.812 | 26.936 | 26.967 | 0 | 28.000 |
| RTOS-INT8-L25-R02 | 50/50 | 26.812 | 26.936 | 26.967 | 0 | 29.041 |
| RTOS-INT8-L25-R03 | 50/50 | 26.814 | 26.945 | 26.967 | 0 | 27.204 |
| RTOS-INT8-L50-R01 | 50/50 | 41.891 | 42.116 | 42.116 | 0 | 53.755 |
| RTOS-INT8-L50-R02 | 50/50 | 41.893 | 42.126 | 42.126 | 0 | 54.286 |
| RTOS-INT8-L50-R03 | 50/50 | 41.893 | 42.125 | 42.125 | 0 | 52.122 |
| RTOS-INT8-L75-R01 | 50/50 | 89.405 | 90.139 | 90.146 | 0 | 78.306 |
| RTOS-INT8-L75-R02 | 50/50 | 89.404 | 90.139 | 90.148 | 0 | 78.265 |
| RTOS-INT8-L75-R03 | 50/50 | 89.403 | 90.138 | 90.139 | 0 | 78.633 |

## Matched model comparisons

| Condition | Metric | FP32 (ms) | INT8 (ms) | INT8 reduction (%) |
|---|---|---:|---:|---:|
| RTOS 0% / 25 MHz / 100 ms D / 1000 ms T / H3 / n=50 | infer_ms_mean | 73.351 | 21.801 | 70.278 |
| RTOS 0% / 25 MHz / 100 ms D / 1000 ms T / H3 / n=50 | response_ms_mean | 73.471 | 21.922 | 70.162 |
| RTOS 25% / 25 MHz / 100 ms D / 1000 ms T / H3 / n=50 | infer_ms_mean | 96.088 | 26.813 | 72.096 |
| RTOS 25% / 25 MHz / 100 ms D / 1000 ms T / H3 / n=50 | response_ms_mean | 96.210 | 26.934 | 72.005 |
| RTOS 50% / 25 MHz / 100 ms D / 1000 ms T / H3 / n=50 | infer_ms_mean | 143.928 | 41.892 | 70.894 |
| RTOS 50% / 25 MHz / 100 ms D / 1000 ms T / H3 / n=50 | response_ms_mean | 144.050 | 42.014 | 70.834 |
| RTOS 75% / 25 MHz / 100 ms D / 1000 ms T / H3 / n=50 | infer_ms_mean | 300.238 | 89.404 | 70.222 |
| RTOS 75% / 25 MHz / 100 ms D / 1000 ms T / H3 / n=50 | response_ms_mean | 300.359 | 89.528 | 70.193 |

## Interpretation limits

- Inference elapsed time includes blocking and preemption; it is not isolated CPU execution time.
- Response time covers accepted jobs from release to inference completion, not UART delivery.
- Maximum observed is not a proven WCET. Percentiles are descriptive, not confidence bounds.
- CPU samples exclude nulls; the mean is an unweighted sample mean, not an independently calibrated utilization measurement.
- The telemetry schema has no reference labels; classification accuracy is not calculated.
- An incomplete or failed collection is rejected rather than silently treated as a complete experiment.
- Plan metadata is operator-selected; clock, workload and sample-index-to-feature mapping still require target evidence.
