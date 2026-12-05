# AcousticSense RT - FP32 Model Evaluation

## Objective

Evaluate the trained FP32 CNN on an independent
industrial acoustic dataset.

## Evaluation Protocol

- Training machines: Fans 00 and 02.
- Validation machine: Fan 04.
- Independent test machine: Fan 06.
- Recording-level score: Mean window anomaly score.
- Decision threshold selected using validation data.
- Model and threshold frozen before test evaluation.

## Model Specifications

- Architecture: AcousticSense RT CNN V1.
- Input shape: 61 x 32.
- Trainable parameters: 6154.
- Precision: FP32.
- Output classes: Normal and Anomaly.

## Evaluation Metrics

- Accuracy.
- Balanced accuracy.
- Macro F1-score.
- Precision and recall for both classes.
- Confusion matrix.
- ROC-AUC.

Evaluation is performed at both window
and recording levels.

## Experimental Targets

- Recording-level macro F1-score >= 85%.
- Anomaly recall >= 80%.
- Normal recall >= 80%.

## Reproducibility

The decision threshold configuration includes
a SHA-256 fingerprint of the trained model.

Evaluation results are stored as JSON files.

## Results

See:

- results/acoustic/fp32_decision_threshold.json
- results/acoustic/fp32_test_summary.json

## Limitations

The independent test partition contains one
unseen fan machine ID.

Results do not establish generalization to
all industrial machines or unseen fault types.

PC evaluation does not establish actual
STM32 inference latency or memory consumption.

## Next Phase

FP32 conversion and INT8 quantization.