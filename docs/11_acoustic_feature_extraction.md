# AcousticSense RT - Acoustic Feature Extraction

## Objective

Transform industrial acoustic recordings into compact
Log-Mel feature tensors for embedded AI inference.

## Processing Pipeline

- PCM16 audio loading.
- One-second audio segmentation.
- Hann windowing.
- Fast Fourier Transform (FFT).
- Power spectrum calculation.
- Mel filter bank application.
- Logarithmic compression.
- Training-only feature normalization.

## Configuration

| Parameter | Value |
|---|---|
| Sampling frequency | 16000 Hz |
| Audio window | 1 second |
| FFT size | 512 |
| Hop length | 256 |
| Mel bands | 32 |
| Feature shape | 61 x 32 |
| Data type | Float32 |

## Memory Requirements

| Input representation | Storage |
|---|---:|
| Raw PCM16 audio | 32000 bytes |
| Raw FP32 audio | 64000 bytes |
| FP32 Log-Mel tensor | 7808 bytes |
| INT8 Log-Mel tensor | 1952 bytes |

These estimates exclude neural network runtime memory.

## Data Integrity

Machine-independent dataset partitions are preserved.

Normalization statistics are calculated exclusively
from training data and applied to all partitions.

Recording identifiers are preserved for recording-level
performance evaluation.

## Implementation

ml/acoustics/02_extract_features.py

## Results

See results/acoustic/feature_summary.json for
generated feature dimensions and dataset statistics.

## Status

Feature extraction implemented.
CNN training pending.
