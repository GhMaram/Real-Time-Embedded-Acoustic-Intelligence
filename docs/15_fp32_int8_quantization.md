# AcousticSense RT - FP32 and INT8 Quantization

## Objective

Convert the trained acoustic CNN into FP32
and full integer INT8 inference models for
resource-constrained embedded deployment.

## Source Model

- Architecture: AcousticSense RT CNN V1.
- Parameters: 6154.
- Input shape: 61 x 32.
- Source: fp32_cnn_v1.keras.
- Export format: TensorFlow Lite.
- Inference batch size: 1.

## Quantization Strategy

Full integer post-training quantization (PTQ).

The quantized model uses INT8 weights,
INT8 activations and INT8 input/output tensors.

Biases and some auxiliary tensors may use INT32.

No model retraining is required.

## Representative Dataset

- Source: Training partition only.
- Normal windows: 200.
- Anomaly windows: 200.
- Total calibration windows: 400.
- Random seed: 42.

Validation and test samples are excluded
from calibration.

## Numerical Representation

Quantization:

q = clip(round(x / scale) + zero_point,
         -128, 127)

Dequantization:

x = scale * (q - zero_point)

Actual scales and zero points are exported
in conversion_summary.json.

## Theoretical Storage

| Representation | FP32 | INT8 |
|---|---:|---:|
| Parameters | 24616 B | 6376 B |
| Input tensor | 7808 B | 1952 B |

INT8 parameter estimates include INT32 biases
but exclude quantization metadata.

## Validation

- Fixed input and output shape verification.
- FP32 numerical parity with the Keras model.
- INT8 input and output type verification.
- Integer tensor verification.
- Desktop inference smoke test.
- Quantization error measurement.
- Decision agreement measurement.
- Input clipping analysis.

The smoke test uses validation windows only.

## Generated Models

- models/acoustic/fp32_cnn_v1.tflite
- models/acoustic/int8_cnn_v1.tflite

## Results

results/quantization/conversion_summary.json

The JSON file records actual model file sizes,
quantization parameters and smoke-test results.

## Limitations

TFLite model size does not equal firmware
Flash consumption.

Desktop inference does not establish STM32
execution time, RAM use or real-time behavior.

## Status

Model conversion and quantization completed.

Full classification comparison pending.
STM32Cube AI Studio analysis pending.
Physical hardware validation pending.
