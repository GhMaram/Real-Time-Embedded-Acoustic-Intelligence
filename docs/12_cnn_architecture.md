# AcousticSense RT - CNN Architecture V1

## Objective

Design a lightweight neural network for industrial
acoustic anomaly classification on STM32F407.

## Model Input

- Features: Normalized Log-Mel spectrogram.
- Input shape: 61 x 32.
- Input data type: Float32.
- Output classes: Normal and Anomaly.

## Architecture

| Layer | Output | Parameters |
|---|---|---:|
| Input | 61 x 32 | 0 |
| Conv1D, 16 filters, kernel 5 | 61 x 16 | 2576 |
| MaxPooling1D | 30 x 16 | 0 |
| Conv1D, 24 filters, kernel 3 | 30 x 24 | 1176 |
| MaxPooling1D | 15 x 24 | 0 |
| Conv1D, 32 filters, kernel 3 | 15 x 32 | 2336 |
| GlobalAveragePooling1D | 32 | 0 |
| Dense, Softmax | 2 | 66 |

## Design Decisions

- Compact temporal convolution architecture.
- ReLU activation functions.
- Progressive feature extraction.
- Pooling for intermediate tensor reduction.
- Global average pooling instead of a large
  fully connected classifier.

## Theoretical Resource Estimates

- Total parameters: 6154.
- Weight parameters: 6080.
- Bias parameters: 74.
- FP32 parameter storage: 24616 bytes.
- Estimated INT8 parameter storage: 6376 bytes.
- Estimated storage reduction: 74.10%.
- Estimated convolution/dense MACs: 225344.

INT8 estimates assume INT8 weights and INT32
biases, excluding quantization metadata.

These values are not measured firmware Flash,
runtime RAM consumption or execution latency.

## Implementation

ml/acoustics/03_cnn_architecture.py

## Generated Files

- models/acoustic/cnn_v1_architecture.json
- results/acoustic/cnn_architecture_summary.json

## Validation

The architecture is checked using a forward pass
with training features.

Independent test data is not used for model design.

## Status

Architecture designed.
Training and embedded deployment pending.
