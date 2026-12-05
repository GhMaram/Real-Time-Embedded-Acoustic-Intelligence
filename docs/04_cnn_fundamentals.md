# Learning Experiment 04 - CNN Fundamentals

## Objective

Understand convolutional neural networks and
their relationship with embedded resource usage.

## Concepts

- 1D, 2D and 3D CNN
- Convolution
- Kernels and filters
- Stride and padding
- Feature maps
- ReLU activation
- Max pooling
- Global average pooling
- Dense and Softmax layers

## Educational Experiment

Manual convolution using NumPy, followed
by construction of a lightweight 1D CNN
using TensorFlow and Keras.

## CNN Architecture

| Layer | Output | Parameters |
|---|---|---:|
| Input | 128 x 6 | 0 |
| Conv1D | 128 x 8 | 152 |
| MaxPooling1D | 64 x 8 | 0 |
| Conv1D | 64 x 16 | 400 |
| GlobalAveragePooling1D | 16 | 0 |
| Dense | 3 | 51 |

## Theoretical Resource Analysis

- Total parameters: 603
- Weights: 576
- Biases: 27
- FP32 parameter storage: 2412 bytes
- Estimated quantized storage: 684 bytes
- Estimated reduction: 71.64%

Assumption: INT8 weights and INT32 biases.

These estimates exclude metadata, activation
buffers and inference-library overhead.

## Embedded Systems Relevance

Increasing the number of filters, kernel size
and input dimensions can increase memory
and computational requirements.

Pooling can reduce feature map dimensions.

Global average pooling can reduce the number
of parameters required by subsequent layers.

## Generated Files

- ml/experiments/04_cnn_fundamentals.py
- media/cnn_fundamentals.png

## Limitations

The model has not been trained or deployed.

Resource estimates are theoretical and have
not been validated on STM32 hardware.

This is an educational experiment, not the
final industrial application.

## Status

Pending execution and verification.
