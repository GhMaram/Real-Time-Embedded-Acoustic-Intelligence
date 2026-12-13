# AcousticSense RT — Benchmark analysis

**MOCK / SYNTHETIC DATA — NOT HARDWARE RESULTS**

Campaign coverage: 1/30 runs.

| Run | Valid / received | Inference mean (ms) | Response P95 (ms) | Response max observed (ms) | Misses | CPU mean (%) |
|---|---:|---:|---:|---:|---:|---:|
| RTOS-INT8-L25-R01 | 50/50 | 5.296 | 5.900 | 6.000 | 0 | 25.000 |

## Matched model comparisons

No complete matched FP32/INT8 groups available. No speedup or reduction is claimed.

## Interpretation limits

- Inference elapsed time includes blocking and preemption; it is not isolated CPU execution time.
- Response time covers accepted jobs from release to inference completion, not UART delivery.
- Maximum observed is not a proven WCET. Percentiles are descriptive, not confidence bounds.
- CPU samples exclude nulls; the mean is an unweighted sample mean, not an independently calibrated utilization measurement.
- The telemetry schema has no reference labels; classification accuracy is not calculated.
- An incomplete or failed collection is rejected rather than silently treated as a complete experiment.
- Plan metadata is operator-selected; clock, workload and sample-index-to-feature mapping still require target evidence.
