# AcousticSense RT - FP32 Model Training

## Objective

Train a resource-aware convolutional neural
network for industrial acoustic anomaly detection.

## Model

- Architecture: AcousticSense RT CNN V1.
- Input: 61 x 32 normalized Log-Mel features.
- Parameters: 6154.
- Precision: FP32.
- Output: Normal / Anomaly.

## Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Batch size | 64 |
| Maximum epochs | 40 |
| Early stopping patience | 6 |
| Random seed | 42 |
| Loss | Sparse categorical cross-entropy |
| Initial decision threshold | 0.5 |

## Class Imbalance Management

Class weights are calculated exclusively
from training window counts.

Validation and test distributions remain unchanged.

## Model Selection

The best model is selected using recording-level
validation macro F1-score.

Recording-level anomaly scores are calculated
by averaging the corresponding window scores.

Early stopping restores the selected model weights.

## Data Integrity

- Training machines: 00 and 02.
- Validation machine: 04.
- Independent test machine: 06.
- No test data is used during training.
- Normalization is based on training data only.

## Generated Artifacts

- models/acoustic/fp32_cnn_v1.keras
- results/acoustic/fp32_training_log.csv
- results/acoustic/fp32_training_history.json
- results/acoustic/fp32_training_summary.json
- media/fp32_training_curves.png

## Experimental Results

See fp32_training_summary.json for actual
validation metrics and training duration.

## Status

FP32 training completed.
Independent test evaluation pending.
INT8 quantization pending.
Embedded deployment pending.
