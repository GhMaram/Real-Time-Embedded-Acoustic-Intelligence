# AcousticSense RT

## Project Title

Real-Time and Resource-Aware TinyML for Industrial
Acoustic Anomaly Detection on STM32F4.

FP32 versus INT8 Quantization and Real-Time
Performance Evaluation under FreeRTOS.

## Project Information

- Project name: AcousticSense RT
- Domain: Embedded AI and Industry 4.0
- Target MCU: STM32F407VGT6
- Operating system: FreeRTOS
- Deadline: December 31, 2026

## Problem Statement

Industrial machinery produces characteristic
acoustic signatures during operation.

Mechanical faults and degradation may introduce
changes in these acoustic signatures.

The project investigates whether a constrained
microcontroller can detect industrial acoustic
anomalies while satisfying resource and real-time
requirements.

## Proposed Solution

Develop a lightweight neural network for industrial
acoustic anomaly classification.

Compare FP32 and INT8 implementations on STM32F407
under equivalent operating and scheduling conditions.

Recorded acoustic measurements will replace live
microphone acquisition in the initial prototype.

## Application Scope

- Initial machine type: Industrial fan
- Classification: Normal / Anomaly
- Input: Recorded acoustic signals
- Processing: Log-Mel feature extraction
- AI architecture: Lightweight 1D CNN
- Methodology: Supervised classification

## Candidate Dataset

DCASE 2020 Task 2 Development Dataset.

Source:
https://zenodo.org/records/3678171

Archive: dev_data_fan.zip

License: CC BY-NC-SA 4.0

The project will use independent custom data splits
and will not claim equivalence to the official
unsupervised DCASE evaluation protocol.

## Preliminary Signal Specifications

- Audio sampling frequency: 16000 Hz
- Audio channels: 1
- Analysis window: 1 second
- FFT size: 512
- FFT hop length: 256
- Window function: Hann
- Mel frequency bands: 32
- Candidate input shape: 61 x 32
- Output classes: 2

These parameters are subject to validation.

## Research Objectives

1. Develop an acoustic preprocessing pipeline.
2. Design and train a lightweight CNN.
3. Evaluate independent classification performance.
4. Perform INT8 post-training quantization.
5. Deploy FP32 and INT8 models on STM32F407.
6. Integrate inference within FreeRTOS.
7. Evaluate performance under concurrent workloads.
8. Analyze accuracy-resource-timing trade-offs.

## Performance Metrics

### Classification

- Accuracy
- Precision
- Anomaly recall
- Macro F1-score
- ROC-AUC
- Confusion matrix

### Resource Consumption

- Model parameter storage
- Model file size
- Firmware Flash consumption
- Static RAM consumption
- Activation and working buffers
- FreeRTOS stack and heap requirements

### Real-Time Performance

- CPU cycles
- Inference execution time
- End-to-end embedded response time
- Mean latency
- Maximum observed latency
- Latency variability and jitter
- CPU utilization
- Deadline miss rate

Maximum observed latency will not be presented
as a proven worst-case execution time.

## Preliminary Performance Targets

- FP32 macro F1-score: >= 85%
- INT8 F1-score degradation: <= 3 percentage points
- Anomaly recall: >= 80%
- Parameter storage reduction: >= 60%
- Firmware Flash budget: 768 KiB
- Conventional SRAM budget: 96 KiB
- Monitoring period: 1000 ms
- Initial response-time deadline: 100 ms

These are engineering targets, not measured results.

## Experimental Configurations

- Bare-metal FP32
- Bare-metal INT8
- FreeRTOS FP32
- FreeRTOS INT8

Each FreeRTOS implementation will be evaluated
under controlled background CPU workloads.

## Deliverables

1. Dataset preprocessing pipeline.
2. Trained FP32 neural network.
3. Quantized INT8 neural network.
4. STM32 embedded inference firmware.
5. FreeRTOS application.
6. Benchmarking framework.
7. Performance visualization dashboard.
8. Technical research report.
9. Reproducible GitHub repository.

## Constraints and Limitations

Physical STM32 access is required for genuine
embedded execution and timing measurements.

The initial prototype uses recorded acoustic
measurements rather than live microphone acquisition.

Audio preprocessing initially runs on the PC.
Embedded DSP integration is an optional extension.

Classification of recorded anomalies does not
establish reliable detection of all unseen faults
or future machine failures.

All hardware-dependent metrics must remain
unverified until measured on the target device.

## Status

Project application selected.
Specifications provisionally defined.
Dataset preparation pending.
