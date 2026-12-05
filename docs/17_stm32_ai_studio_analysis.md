# AcousticSense RT - STM32 AI Studio Analysis

## Target Platform

- MCU: STM32F407VGT6
- Board: STM32F407G-DISC1
- Architecture: ARM Cortex-M4F
- Flash: 1024 KB
- RAM: 192 KB
- AI runtime: v12.1.0

## Experimental Configuration

- Optimization: Balanced
- Validation mode: On Desktop
- Validation dataset: Acoustic Log-Mel features
- Available validation windows: 100
- Configured validation samples: 10

## Actual AI Studio Results

| Metric | FP32 | INT8 |
|---|---:|---:|
| Operations (MACC) | 229784 | 227608 |
| Estimated AI Flash | 32 KB | 25 KB |
| Estimated AI RAM | 13 KB | 11 KB |
| Weights | 24 KB | 6 KB |
| Activations | 12 KB | 9 KB |
| Library Flash | 8 KB | 19 KB |
| Library RAM | 864 B | 2 KB |
| Cosine similarity | 1.00 | 1.00 |
| Validation agreement | 100% | 100% |

## Quantization Benefits

Approximate reductions based on rounded report values:

- Weights storage: 75%
- Total AI Flash: 21.88%
- Total AI RAM: 15.38%
- Activation memory: 25%

The INT8 inference library requires more Flash,
partially offsetting the weight storage savings.

## Code Generation

Separate application C code exports:

- ai_studio/FP32/
- ai_studio/INT8/

## Validation Status

- FP32 desktop validation: PASSED
- INT8 desktop validation: PASSED
- INT8 code generation: PASSED
- FP32 code export: Pending file verification
- Physical hardware validation: PENDING

## Limitations

Memory usage values are AI Studio estimates.

Validation agreement compares each original
model with its optimized implementation.

Actual classification accuracy, inference latency,
integrated firmware memory usage and real-time
performance require separate evaluation.
