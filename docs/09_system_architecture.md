# AcousticSense RT - System Architecture

## Project

Real-Time and Resource-Aware TinyML for
Industrial Acoustic Anomaly Detection on STM32F4.

Sprint target: December 13, 2026.
Fallback deadline: December 31, 2026.

## System Partition

### PC - AI and DSP

- Industrial audio dataset preparation.
- One-second audio segmentation.
- FFT and Log-Mel feature extraction.
- TensorFlow/Keras CNN training.
- FP32 and INT8 model generation.
- Independent test evaluation.
- Performance analysis.

### STM32F407VGT6

- Recorded feature replay.
- Embedded CNN inference.
- FreeRTOS task scheduling.
- Controlled competing workloads.
- DWT cycle measurements.
- Deadline monitoring.
- Serial telemetry.

### PC - TouchGFX

- Model-View-Presenter architecture.
- Overview and Control screens.
- Optional AI Model and Benchmark screens.
- Custom C++ serial worker.
- Thread-safe telemetry snapshots.
- Benchmark command acknowledgments.
- CSV logging.

## Input and Output

- Sampling frequency: 16000 Hz.
- Audio window: 1 second.
- FFT size: 512.
- FFT hop length: 256.
- Mel bands: 32.
- Input tensor: 61 x 32.
- Classes: Normal (0), Anomaly (1).

## Dataset Partitions

| Split | Machines | Normal | Anomaly |
|---|---|---:|---:|
| Train | 00, 02 | 200 | 766 |
| Validation | 04 | 100 | 348 |
| Test | 06 | 100 | 361 |

Training-only normalization and INT8 calibration.

Validation-only architecture and threshold
selection.

Identical independent test inputs for FP32
and INT8 evaluation.

## FreeRTOS Tasks

| Task | Priority | Activation |
|---|---:|---|
| WorkloadTask | 4 | Periodic, 10 ms |
| ReplayTask | 3 | Periodic, 1000 ms |
| InferenceTask | 2 | Event-driven |
| CommunicationTask | 1 | Event-driven / periodic |

Input queues transfer tensor indices and job
metadata instead of complete feature tensors.

Benchmark records are stored independently
of the bounded telemetry queue.

Queue overflow and lost jobs must be counted.

## Real-Time Configuration

- Monitoring period: 1000 ms.
- Initial deadline: 100 ms.
- Target clock: 168 MHz.
- Workload levels: 0, 25, 50 and 75 percent.
- Jobs per run: 50.
- Repeated runs: 3.

The actual CPU frequency and delivered workload
must be verified experimentally.

## Experimental Configurations

### Core

FP32 and INT8, each tested with:

- Bare-metal inference.
- FreeRTOS without artificial workload.
- FreeRTOS with 25 percent workload.
- FreeRTOS with 50 percent workload.
- FreeRTOS with 75 percent workload.

### HMI Extension

- H0: Telemetry disabled during measurement.
- H1: Telemetry enabled with serial logger.
- H2: Telemetry enabled with TouchGFX.

Initial HMI tests use 0 and 50 percent workload.

## Metrics

Classification:

- Accuracy.
- Balanced accuracy.
- Precision and recall.
- Macro F1-score.
- ROC-AUC.
- Confusion matrix.
- Window-level and recording-level evaluation.

Embedded:

- Model storage.
- Firmware Flash and RAM.
- Activation buffers.
- RTOS stack and heap.
- Inference cycles.
- Inference elapsed time.
- Job response time.
- Mean and maximum observed latency.
- Response-time jitter.
- CPU utilization.
- Deadline miss rate.
- Telemetry overhead.

## Communication

- UART or USB CDC.
- NDJSON messages.
- Protocol version: 1.
- Run identifiers and sequence numbers.
- Command acknowledgments.
- GUI refresh target: 5 Hz.
- Nonblocking telemetry.
- Visible disconnect and stale-data states.

Transport availability must be verified
on the actual development board.

## Measurement Integrity

FP32 and INT8 use equivalent test inputs,
clock settings, compiler optimization and
workload configurations.

UART printing is excluded from timed inference.

DWT elapsed-cycle calculations handle rollover.

Missed, dropped and unfinished jobs are counted.

Maximum observed latency is not proven WCET.

## Scope Limitations

No physical microphone or industrial machine
is required for the recorded-data prototype.

DSP preprocessing initially executes on the PC.

TouchGFX executes on the PC simulator.

The GUI does not measure MCU graphics performance.

Physical STM32 access is required for actual
embedded timing and scheduling validation.

## Status

Architecture defined.
Dataset validated.
Feature extraction and model development pending.