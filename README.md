# AcousticSense RT

### Real-Time and Resource-Aware Embedded Acoustic Intelligence

![Status](https://img.shields.io/badge/Status-In_Development-orange)
![Platform](https://img.shields.io/badge/Platform-STM32F407-blue)
![RTOS](https://img.shields.io/badge/RTOS-FreeRTOS-pink)
![AI](https://img.shields.io/badge/AI-TinyML-purple)
![HMI](https://img.shields.io/badge/HMI-TouchGFX-green)
![Python](https://img.shields.io/badge/Python-3.13-red)
![Languages](https://img.shields.io/badge/Languages-C%20%7C%20C%2B%2B%20%7C%20Python-yellow)

## Overview

AcousticSense RT is an embedded artificial intelligence
research project focused on real-time industrial acoustic
anomaly detection using resource-constrained microcontrollers.

The project investigates the trade-offs between classification
performance, memory consumption, computational efficiency,
and real-time predictability through a comparative evaluation
of FP32 and INT8 neural networks on STM32F407 under FreeRTOS.

An interactive TouchGFX human-machine interface is planned
to visualize inference results, monitor system performance,
and control repeatable benchmark experiments.

## Research Objectives

- Detect abnormal industrial acoustic signatures.
- Develop a compact digital signal processing pipeline.
- Design a lightweight convolutional neural network.
- Evaluate FP32 and INT8 model representations.
- Analyze embedded Flash and RAM consumption.
- Measure inference latency and CPU utilization.
- Investigate FreeRTOS scheduling interference.
- Evaluate response-time variability and deadline misses.
- Develop an interactive TouchGFX monitoring interface.
- Establish a reproducible benchmarking methodology.

## System Architecture

```mermaid
flowchart TD
    A[Industrial Acoustic Dataset]
    B[Audio Preprocessing]
    C[FFT and Log-Mel Features]
    D[Lightweight 1D CNN]
    E[FP32 Model]
    F[INT8 Model]
    G[STM32F407 Inference]
    H[FreeRTOS Scheduling]
    I[Controlled CPU Workloads]
    J[DWT Performance Monitoring]
    K[Serial Communication]
    L[TouchGFX HMI]
    M[Benchmark Analysis]

    A --> B --> C --> D
    D --> E
    D --> F
    E --> G
    F --> G
    H --> G
    I --> H
    G --> J --> K
    K <--> L
    K --> M
```

## Industrial Application

Industrial fan acoustic condition monitoring.

The system analyzes recorded machine sounds to classify
operating conditions into two categories:

- Normal operation
- Anomalous operation

The initial prototype uses recorded industrial measurements
rather than live microphone acquisition.

## Dataset

**DCASE 2020 Task 2 Development Dataset — Fan**

Source: https://doi.org/10.5281/zenodo.3678171

| Dataset characteristic | Value |
|---|---:|
| Total extracted recordings | 5,550 |
| Selected labeled recordings | 1,875 |
| Normal recordings | 400 |
| Anomalous recordings | 1,475 |
| Sampling frequency | 16 kHz |
| Audio channels | 1 |
| Machine IDs | 4 |

### Experimental Partitions

| Partition | Machine IDs | Normal | Anomaly | Total |
|---|---|---:|---:|---:|
| Training | 00, 02 | 200 | 766 | 966 |
| Validation | 04 | 100 | 348 | 448 |
| Testing | 06 | 100 | 361 | 461 |

Machine-independent partitions reduce the risk of
information leakage between dataset subsets.

Dataset validation completed successfully:

- Audio format verification
- Sampling frequency verification
- Machine ID separation
- Cross-split exact duplicate verification
- Dataset manifest generation

The supervised experimental protocol differs from the
official unsupervised DCASE evaluation methodology.

## Acoustic Signal Processing

Planned preprocessing configuration:

| Parameter | Value |
|---|---|
| Sampling rate | 16,000 Hz |
| Audio window | 1 second |
| FFT size | 512 |
| Hop length | 256 samples |
| Window function | Hann |
| Mel frequency bands | 32 |
| Feature tensor | 61 × 32 |
| Output classes | 2 |

## Embedded Platform

| Component | Specification |
|---|---|
| Microcontroller | STM32F407VGT6 |
| Architecture | ARM Cortex-M4 |
| Maximum CPU frequency | 168 MHz |
| Flash | 1 MiB |
| Conventional SRAM | 128 KiB |
| CCM RAM | 64 KiB |
| RTOS | FreeRTOS |
| Timing instrumentation | DWT cycle counter |
| Firmware language | C |

## FreeRTOS Software Architecture

The proposed embedded application consists of four tasks:

| Task | Priority | Responsibility |
|---|---:|---|
| WorkloadTask | 4 | Controlled competing CPU workload |
| ReplayTask | 3 | Periodic acoustic feature replay |
| InferenceTask | 2 | Neural network inference |
| CommunicationTask | 1 | Telemetry and benchmark commands |

FreeRTOS queues will exchange job metadata, tensor indices,
prediction results and performance records.

## TouchGFX Human-Machine Interface

AcousticSense RT includes a planned interactive monitoring
interface developed using TouchGFX and C++.

The interface will execute on the TouchGFX PC simulator,
communicating with the embedded system through a custom
serial backend.

### Overview Screen

- Connection status
- Machine operating condition
- Anomaly score
- Active AI model
- Inference response time
- CPU utilization
- Deadline status

### AI Model Screen

- FP32 versus INT8 comparison
- Classification performance
- Model storage
- Flash consumption
- RAM consumption

### Benchmark Screen

- Inference latency history
- Mean response time
- Maximum observed response time
- Timing variability
- Deadline miss ratio

### Control Screen

- Start and stop benchmark campaigns
- Configure workload intensity
- Configure inference repetitions
- Configure response-time deadlines
- Display acknowledged run settings

### HMI Technical Architecture

- Model-View-Presenter design pattern
- Custom C++ serial worker
- Thread-safe telemetry snapshots
- NDJSON communication protocol
- Benchmark run identifiers
- Command acknowledgments
- CSV logging
- Connection and stale-data management

TouchGFX graphics execute on the PC, not on the STM32.
No physical touchscreen is required for this prototype.

## Experimental Methodology

FP32 and INT8 implementations will be evaluated under
equivalent test and operating conditions.

| Configuration | FP32 | INT8 |
|---|---|---|
| Bare-metal baseline | Planned | Planned |
| FreeRTOS - 0% workload | Planned | Planned |
| FreeRTOS - 25% workload | Planned | Planned |
| FreeRTOS - 50% workload | Planned | Planned |
| FreeRTOS - 75% workload | Planned | Planned |

Additional experiments will investigate telemetry overhead:

- H0: Telemetry disabled during measurement.
- H1: Telemetry enabled with serial logger.
- H2: Telemetry enabled with TouchGFX interface.

## Performance Metrics

### Artificial Intelligence

- Accuracy
- Balanced accuracy
- Precision
- Recall
- Macro F1-score
- ROC-AUC
- Confusion matrix

### Embedded Resources

- Model parameter storage
- Model file size
- Firmware Flash consumption
- Static and runtime RAM requirements
- Activation buffers
- FreeRTOS stack and heap requirements

### Real-Time Performance

- CPU cycles
- Inference latency
- Job response time
- Mean latency
- Maximum observed latency
- Timing variability and jitter
- CPU utilization
- Deadline miss rate
- Telemetry overhead

Maximum observed latency will not be presented
as a proven worst-case execution time.

## Technologies

| Domain | Technologies |
|---|---|
| Embedded systems | STM32, ARM Cortex-M4 |
| Real-time systems | FreeRTOS |
| Programming | C, C++, Python |
| Artificial intelligence | TensorFlow, Keras, TinyML |
| Signal processing | NumPy, SciPy, FFT, Log-Mel |
| AI optimization | STM32Cube AI Studio, INT8 |
| Human-machine interface | TouchGFX |
| Communication | UART / USB CDC, NDJSON |
| Development | STM32CubeIDE, VS Code |
| Version control | Git, GitHub |

## Repository Structure

```text
TinyML-STM32F4/
|
+-- ai_studio/
+-- config/
+-- dataset/
|   +-- raw/             # Local only
|   +-- processed/       # Local only
+-- docs/
+-- firmware/
|   +-- FP32/
|   +-- INT8/
|   +-- common/
+-- hmi/
|   +-- TouchGFX/
|   +-- protocol/
+-- media/
+-- ml/
|   +-- experiments/
|   +-- acoustics/
+-- models/
|   +-- educational/
|   +-- acoustic/
+-- results/
|   +-- acoustic/
|   +-- quantization/
|   +-- benchmarks/
+-- tools/
+-- README.md
+-- requirements.txt
+-- .gitignore
```

Empty directories may not appear on GitHub until
implementation files are added.

## Development Roadmap

- [x] Step 01 — Microcontroller identification
  - [ ] Physical hardware verification
- [x] Step 02 — Development environment preparation
- [x] Step 03 — Machine Learning and TinyML fundamentals
- [x] Step 04 — Industrial application and system architecture
  - [x] Industrial application selection
  - [x] Project specifications
  - [x] Dataset exploration and validation
  - [x] Machine-independent dataset partitions
  - [x] FreeRTOS architecture definition
  - [x] TouchGFX architecture definition
  - [x] Communication protocol definition
- [ ] Step 05 — Acoustic DSP and CNN training
- [ ] Step 06 — FP32 and INT8 optimization
- [ ] Step 07 — STM32 embedded AI deployment
- [ ] Step 08 — FreeRTOS integration
- [ ] Step 09 — Memory profiling and real-time benchmarking
- [ ] Step 10 — TouchGFX interactive HMI
  - [ ] TouchGFX Designer and PC simulator
  - [ ] Overview and Control screens
  - [ ] C++ serial backend
  - [ ] Live telemetry and benchmark controls
  - [ ] AI model comparison screen
  - [ ] Benchmark visualization screen
- [ ] Step 11 — System integration and experimental validation
- [ ] Step 12 — Technical report and final demonstration

**Roadmap progress: 4/12 phases covered (33.3%)**

## Current Results

Dataset preparation and validation have been completed.

| Result | Status |
|---|---|
| Industrial dataset preparation | Completed |
| Dataset validation | Passed |
| Experimental partitions | Completed |
| System architecture | Defined |
| TouchGFX architecture | Defined |
| Communication protocol | Defined |
| Acoustic feature extraction | Pending |
| FP32 model evaluation | Pending |
| INT8 model evaluation | Pending |
| Embedded deployment | Pending |
| Real-time measurements | Pending |
| TouchGFX implementation | Pending |

No hardware performance measurements are claimed
before experimental validation on the target device.

## Documentation

- [Hardware specifications](docs/hardware.md)
- [Project definition](docs/07_project_definition.md)
- [Dataset specification](docs/08_acoustic_dataset.md)
- [System architecture](docs/09_system_architecture.md)
- [Communication protocol](hmi/protocol/protocol_v1.md)
- [TouchGFX HMI extension](docs/10_touchgfx_extension.md)

## Educational Experiments

Six preliminary learning experiments cover Machine Learning,
neural networks, CNN architectures, datasets and model
evaluation.

These exercises are kept separate from the final industrial
acoustic monitoring implementation.

## Project Limitations

- Initial acoustic preprocessing executes on the PC.
- Recorded features replace physical sensor acquisition.
- Actual STM32 access is required for embedded measurements.
- TouchGFX executes on a PC simulator.
- Unseen anomaly types are not guaranteed to be detected.
- No on-target graphical performance is claimed.

## Dataset License

DCASE 2020 Task 2 Development Dataset:

Creative Commons Attribution-NonCommercial-ShareAlike 4.0.

Raw recordings are not redistributed in this repository.

## Project Schedule

Accelerated development target: December 13, 2026.

Fallback completion target: December 31, 2026.

## Author

Maram Gheribi

Electrical Engineering | Embedded Systems | Edge AI

---

AcousticSense RT — Embedded Intelligence.
Real-Time Performance. Industrial Reliability.