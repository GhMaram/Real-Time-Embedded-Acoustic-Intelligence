# AcousticSense RT - FP32 vs INT8 Comparison

## Objective

Quantify the effects of full integer post-training
quantization on classification performance,
numerical precision and model storage.

## Experimental Protocol

- Same trained neural network.
- Same independent test machine: Fan 06.
- Same normalized Log-Mel input tensors.
- Same frozen decision threshold.
- Same recording-level aggregation.
- No test data used for calibration.

## Evaluation Platform

Desktop TensorFlow Lite inference.

This experiment does not measure actual
STM32 execution performance.

## Classification Metrics

- Accuracy.
- Balanced accuracy.
- Macro F1-score.
- Normal and anomaly precision.
- Normal and anomaly recall.
- ROC-AUC.
- Confusion matrices.

Metrics are calculated at window level
and recording level.

## Quantization Metrics

- Actual TFLite file size reduction.
- Compression ratio.
- Macro F1 degradation in percentage points.
- Mean absolute anomaly-score error.
- Maximum absolute anomaly-score error.
- 95th percentile absolute score error.
- Classification decision agreement.
- Input saturation percentage.

## Experimental Targets

- FP32 recording macro F1 >= 85%.
- INT8 macro F1 degradation <= 3 percentage points.
- INT8 normal recall >= 80%.
- INT8 anomaly recall >= 80%.

## Generated Results

- results/quantization/fp32_int8_comparison.json
- media/fp32_int8_comparison.png
- media/fp32_int8_confusion_matrices.png
- media/fp32_int8_roc.png

## TouchGFX Integration

The comparison summary will provide measured
model statistics for the HMI model comparison
screen.

## Limitations

TFLite file size does not equal firmware Flash.

Desktop numerical results do not establish
STM32 latency, runtime RAM consumption,
CPU utilization or scheduling performance.

The test partition contains one unseen fan ID.

## Status

Desktop FP32 and INT8 comparison completed.

STM32Cube AI Studio resource analysis pending.
Embedded hardware validation pending.
