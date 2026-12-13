# AcousticSense RT

### Real-Time and Resource-Aware Embedded Acoustic Intelligence

!\[Status](https://img.shields.io/badge/Status-Offline%20RTOS%20validated-267A62?style=flat-square)
!\[Platform](https://img.shields.io/badge/Platform-STM32F407-493F78?style=flat-square)
!\[RTOS](https://img.shields.io/badge/RTOS-FreeRTOS-405F87?style=flat-square)
!\[AI](https://img.shields.io/badge/TinyML-FP32%20%7C%20INT8-B86A43?style=flat-square)
!\[HMI](https://img.shields.io/badge/HMI-TouchGFX-A6587B?style=flat-square)
!\[Languages](https://img.shields.io/badge/Languages-C%20%7C%20C%2B%2B%20%7C%20Python-625F72?style=flat-square)
!\[RTOS checks](https://img.shields.io/badge/RTOS%20offline%20checks-21%2F21-267A62?style=flat-square)
!\[HMI tests](https://img.shields.io/badge/HMI%20simulator%20tests-42%2F42-267A62?style=flat-square)

## Overview

AcousticSense RT investigates real-time industrial acoustic anomaly detection on resource-constrained microcontrollers. The project combines acoustic digital signal processing, a lightweight 1D convolutional neural network, FP32/INT8 model optimization, FreeRTOS scheduling and an interactive TouchGFX monitoring interface.

The central research question is how numerical precision and competing processor workloads affect classification performance, memory consumption, inference latency and deadline compliance on an STM32F407.

The offline FreeRTOS implementation is compiled and statically validated, and the PC-based TouchGFX simulator has completed its functional test campaign. Physical-board deployment, real-time measurements and live serial integration remain pending.

## Current results at a glance

|Component|Evidence|Status|
|-|-|-|
|Dataset preparation|1,875 labeled recordings; machine-independent split|Completed|
|Dataset integrity|Machine separation and cross-split exact duplicate checks|Passed|
|Acoustic DSP|61 × 32 Log-Mel feature representation|Implemented|
|Lightweight CNN|6,154 trainable parameters|Model developed|
|FP32 / INT8|Model artifacts and STM32Cube AI Studio resource analysis|Available; final accuracy review pending|
|FreeRTOS firmware|Four tasks, queues, experiment state and timing instrumentation|Compiled|
|STM32CubeIDE build|0 errors, 0 warnings (reported build)|Passed|
|FreeRTOS offline validation|21/21 source and ELF checks|Passed|
|TouchGFX PC simulator|Four screens; 42/42 manual functional cases after retests|Passed; final visual regression pending|
|On-target CNN inference|Physical STM32 measurements|Pending|
|Hardware benchmarking and UART integration|Measured latency, load, deadline behavior|Pending|

> \*\*Evidence policy:\*\* Compiled memory sections, AI Studio estimates, simulator behavior and physical hardware measurements are distinct evidence categories. No simulated timing or classification result is presented as an STM32 measurement.

## Research objectives

* Develop a compact acoustic feature extraction and classification pipeline.
* Compare FP32 and INT8 models under equivalent experimental conditions.
* Quantify model storage, Flash and RAM requirements.
* Characterize inference latency, response-time variability and deadline misses under controlled CPU interference.
* Investigate the effect of real-time scheduling and telemetry overhead.
* Build an interactive monitoring interface and reproducible benchmarking workflow.

## System architecture

```mermaid
flowchart TD
    A\[Recorded industrial fan audio] --> B\[PC DSP: Log-Mel features]
    B --> C\[Lightweight 1D CNN]
    C --> F\[FP32 model]
    C --> Q\[INT8 model]
    F --> S\[STM32Cube AI Studio]
    Q --> S
    S -. Future real model deployment .-> I
    subgraph MCU\[STM32F407 - FreeRTOS firmware]
        R\[ReplayTask] --> J\[Job queue]
        J --> I\[InferenceTask - mock backend currently]
        W\[WorkloadTask] -. CPU interference .-> I
        I --> T\[Telemetry queue]
        T --> K\[CommTask - NDJSON]
        R -.-> E\[Experiment manager]
        I -.-> E
        K -.-> E
        K --> D\[Debugger JSON buffer]
    end
    K -. Future UART connection .-> H\[TouchGFX PC HMI]
    X\[Synthetic telemetry engine] --> H
    K -. Future serial capture .-> P\[Benchmark analysis]
```

Solid connections show the implemented offline design; the target runtime and dashed deployment/transport paths still require integration or physical validation. The initial prototype uses recorded audio and precomputed features instead of live microphone acquisition.

## Industrial application and dataset

**Industrial fan acoustic condition monitoring:** binary classification of normal and anomalous machine operation.

**Dataset:** DCASE 2020 Task 2 Development Dataset — Fan  
**Source:** [Zenodo — DOI 10.5281/zenodo.3678171](https://doi.org/10.5281/zenodo.3678171)

|Dataset characteristic|Value|
|-|-:|
|Total extracted recordings|5,550|
|Selected labeled recordings|1,875|
|Normal recordings|400|
|Anomalous recordings|1,475|
|Sampling frequency|16 kHz|
|Audio channels|1|
|Machine IDs|4|

### Machine-independent experimental partitions

|Partition|Machine IDs|Normal|Anomaly|Total|
|-|-|-:|-:|-:|
|Training|00, 02|200|766|966|
|Validation|04|100|348|448|
|Testing|06|100|361|461|
|**Total**|**4 IDs**|**400**|**1,475**|**1,875**|

Validation covers audio format, sample rate, machine ID separation, cross-split exact duplicate detection and manifest generation. The supervised protocol differs from the official unsupervised DCASE evaluation methodology. Class imbalance and machine-to-machine generalization must be considered when interpreting results.

## Acoustic DSP and neural network

|Preprocessing parameter|Configuration|
|-|-|
|Sample rate|16,000 Hz|
|Audio window|1 second|
|FFT size|512|
|Hop length|256 samples|
|Window|Hann|
|Mel frequency bands|32|
|Feature representation|Log-Mel; 61 × 32|
|Normalization|Per-band, fitted on training data only|
|Output classes|Normal / Anomaly|

```mermaid
flowchart LR
    A\[61 x 32 input] --> B\[Conv1D: 16, k5]
    B --> C\[MaxPool 2]
    C --> D\[Conv1D: 24, k3]
    D --> E\[MaxPool 2]
    E --> F\[Conv1D: 32, k3]
    F --> G\[Global average pooling]
    G --> H\[Dense 2 / Softmax]
```

The lightweight CNN contains **6,154 trainable parameters**. FP32 and full-integer INT8 representations support a comparative evaluation of resource requirements and classification performance. Final independently evaluated classification metrics are not yet reported in this README.

## FP32 vs. INT8 — AI resource analysis

Pre-deployment estimates from STM32Cube AI Studio for the STM32F407 target:

|Metric|FP32|INT8|Approx. reduction|
|-|-:|-:|-:|
|Weight storage|24 KB|6 KB|**75.0%**|
|AI Flash|32 KB|25 KB|**21.9%**|
|AI RAM|13 KB|11 KB|**15.4%**|
|Activation buffers|12 KB|9 KB|25.0%|
|MACC|229,784|227,608|0.95%|

Reductions are calculated from the displayed, rounded AI Studio values. These are model-specific tool estimates, not the total linked firmware footprint or on-device performance measurements. Desktop conversion agreement is not a substitute for classification accuracy on held-out recordings.

## Embedded platform

|Component|Specification|
|-|-|
|Target microcontroller|STM32F407VGT6|
|Architecture|ARM Cortex-M4F|
|Maximum CPU frequency|168 MHz|
|Current firmware clock|25 MHz|
|Flash|1 MiB|
|Main SRAM|128 KiB|
|CCM RAM|64 KiB|
|Real-time kernel|FreeRTOS V10.3.1 / CMSIS-RTOS2|
|RTOS tick|1 kHz|
|Firmware language|C|
|Timing instrumentation|DWT cycle counter|
|Runtime statistics|TIM2, configured for 100 kHz|
|HAL timebase|TIM6|

## FreeRTOS software architecture 

|Task|CMSIS-RTOS2 priority|Stack allocation|Responsibility|
|-|-:|-:|-|
|WorkloadTask|40|1 KiB|Controlled competing CPU workload|
|ReplayTask|32|1 KiB|Periodic inference job release|
|InferenceTask|24|4 KiB|Backend execution, timing, deadline checks|
|CommTask|16|3 KiB|NDJSON serialization and debugger output|

The implementation includes two bounded message queues (4 inference jobs and 8 telemetry records), critical sections protecting experiment snapshots, centralized statistics and a one-shot experiment state machine (READY, RUNNING, STOPPED, COMPLETED, ERROR). The application stack allocation totals 9 KiB within the configured 32 KiB FreeRTOS heap for dynamically allocated tasks; actual peak stack use is not yet measured.

|Experiment parameter|Default / range|
|-|-|
|Job period|1,000 ms|
|Workload period|10 ms|
|Target workload|25%; selectable 0 / 25 / 50 / 75%|
|Response deadline|100 ms; 10–1,000 ms|
|Samples|50; 10–500|
|Telemetry|NDJSON, 512-byte formatting buffer|

Inference elapsed time is measured from backend start to completion; response time is measured from actual job release to completion. Both may include preemption and interrupt time. A deadline miss occurs when response time exceeds the configured deadline. CPU utilization is estimated from FreeRTOS non-idle runtime, independently of the configured workload target. Timing accuracy and workload duty require target verification.

The current backend produces deterministic mock predictions and uses a simulated delay. External START/STOP/RESET commands and UART delivery are not connected yet.

### Offline validation and compiled memory footprint

**21/21 source and ARM ELF checks passed**, with a reported successful STM32CubeIDE build (0 errors, 0 warnings).

|Selected ELF section|Bytes|
|-|-:|
|`.text`|26,200|
|`.rodata`|688|
|`.data`|160|
|`.bss`|37,292|
|`.\_user\_heap\_stack`|1,540|
|Selected Flash contribution (`text + rodata + data`)|**27,048 (26.41 KiB)**|
|Selected RAM contribution (`data + bss + reservation`)|**38,992 (38.08 KiB)**|

These are selected sections from the Debug mock-backend firmware. The Flash and RAM sums are partial footprint estimates; the full linker map is needed for complete occupancy. They do not include an integrated CNN and are not peak runtime RAM measurements. Do not add the FreeRTOS heap again to `.bss` if already included there.

**Evidence:** [Offline validation JSON](results/rtos/offline_validation.json) · [FreeRTOS technical documentation](docs/19_freertos_offline_validation.md).

## TouchGFX human-machine interface — Step 10A

The C++ PC simulator uses a shared Model-View-Presenter architecture and deterministic synthetic telemetry. It is designed at 800 × 480 pixels and operates independently of the physical STM32 board.

|Screen|Functionality|
|-|-|
|**Overview**|Machine condition, anomaly score, active model and anomaly history|
|**AI Models**|FP32 vs. INT8 resource comparison using AI Studio estimates|
|**Real-Time**|Inference and response time, CPU utilization, deadline status and graphs|
|**Control**|Model selection, workload, deadline, sample count, START/STOP/RESET and progress|

The simulator includes shared experiment state, a 60-sample circular history, three dynamic graphs and configuration protection during a run. The manual functional campaign achieved **42/42 passed cases**, including corrective retests. Final cosmetic regression remains pending.

Live serial transport, command acknowledgments and CSV logging are future integration work. TouchGFX graphics run on the PC, not the STM32; no physical touchscreen is required.

See [TouchGFX offline validation documentation](docs/18_touchgfx_offline_validation.md) if included in the repository.

## Experimental methodology — planned hardware campaign

|Configuration|FP32|INT8|
|-|-|-|
|Bare-metal baseline|Pending|Pending|
|FreeRTOS — 0% workload|Pending|Pending|
|FreeRTOS — 25% workload|Pending|Pending|
|FreeRTOS — 50% workload|Pending|Pending|
|FreeRTOS — 75% workload|Pending|Pending|

Both model variants will use equivalent inputs, clock settings, compiler optimization and experiment conditions. The proposed RTOS campaign uses 50 release attempts per run and three repetitions per model/load combination (1,200 attempted jobs). Baseline and communication-overhead experiments are separate.

Telemetry overhead scenarios:

* **H0:** Telemetry disabled during measurement.
* **H1:** Telemetry enabled with serial logging.
* **H2:** Telemetry enabled with the TouchGFX interface.

|Evaluation domain|Metrics|
|-|-|
|AI performance|Accuracy, balanced accuracy, precision, recall, macro F1, ROC-AUC, confusion matrix|
|Embedded resources|Model storage, Flash, RAM, activation buffers, heap and stack usage|
|Real-time behavior|CPU cycles, inference elapsed time, response time, mean, percentiles, maximum observed time, jitter, CPU utilization, deadline miss rate|
|Reliability|Dropped jobs, dropped telemetry, inference errors, experiment completion|

Maximum observed execution time will not be presented as a proven WCET. Failed inference attempts and lost records must be accounted for when reporting experimental results.

## Technologies

|Domain|Technologies|
|-|-|
|Embedded systems|STM32, ARM Cortex-M4F, STM32CubeIDE, CMSIS, HAL|
|Real-time systems|FreeRTOS, CMSIS-RTOS2, DWT, hardware timers|
|Programming|C, C++, Python|
|AI and optimization|TensorFlow, Keras, TinyML, STM32Cube AI Studio, INT8|
|Signal processing|NumPy, SciPy, FFT, Log-Mel|
|Human-machine interface|TouchGFX Designer, Windows PC simulator|
|Communication|NDJSON; UART planned|
|Version control|Git, GitHub|

## Repository structure

```text
TinyML-STM32F4/
├── ai\_studio/                         # AI Studio artifacts (local as applicable)
├── analysis/                          # Analysis development
├── benchmarks/                        # Benchmark development
├── config/                            # Experiment configuration
├── dataset/                           # Raw and processed data kept locally
├── docs/                              # Technical documentation
├── firmware/                          # Bare-metal baseline project
├── firmware\_rtos/
│   └── TinyML\_F407\_RTOS/              # FreeRTOS STM32CubeIDE project
│       ├── Core/Inc/
│       ├── Core/Src/
│       ├── Drivers/
│       └── Middlewares/
├── hmi/
│   └── AcousticSense\_RT\_HMI/           # TouchGFX PC simulator project
├── media/                             # Project figures
├── ml/acoustics/                      # Dataset, DSP and model pipeline
├── models/acoustic/                   # Model artifacts (local as applicable)
├── results/
│   └── rtos/offline\_validation.json   # Offline validation evidence
├── tools/validate\_rtos\_offline.py      # Source and ELF checks
├── requirements.txt
└── README.md
```

This tree describes the working project organization. Local artifacts, ignored directories and empty folders may not appear in the public repository.

## Development roadmap

|Step|Milestone|Current status|
|-|-|-|
|01|Microcontroller identification|Specifications reviewed; physical verification pending|
|02|Development environment|Completed|
|03|ML and TinyML fundamentals|Completed|
|04|Application, dataset and system architecture|Completed|
|05|Acoustic DSP and CNN|Implemented; final evaluation review pending|
|06|FP32 and INT8 optimization|Resource analysis completed; deployment pending|
|07|Embedded AI deployment|Pending physical-board validation|
|08A|FreeRTOS offline implementation|**Completed — 21/21 checks**|
|08B|FreeRTOS on-target validation|Pending|
|09A|Automated benchmarking framework|**Next milestone**|
|09B|Hardware memory and timing experiments|Pending|
|10A|TouchGFX PC simulator|Functional campaign passed; final visual regression pending|
|10B|Live STM32/HMI communication|Pending|
|11|System integration and experimental validation|Pending|
|12|Research-style paper and final demonstration|Pending|

**Accelerated project target:** December 16, 2026, conditional on board availability and successful deployment. Hardware-dependent work will remain explicitly marked as pending if the board is unavailable.

## Documentation and research deliverables

* Hardware and system specifications, dataset preparation and communication protocol.
* [FreeRTOS architecture and offline validation](docs/19_freertos_offline_validation.md).
* [Machine-readable RTOS evidence](results/rtos/offline_validation.json).
* TouchGFX simulator validation and AI resource analysis.
* Planned final deliverables: reproducible benchmark results, scientific figures, demonstration and research-style technical paper.

Six preliminary educational ML experiments remain separate from the industrial acoustic implementation.

## Dataset license and third-party components

Dataset: [DCASE 2020 Task 2 development data](https://doi.org/10.5281/zenodo.3678171). The dataset license is Creative Commons Attribution-NonCommercial-ShareAlike 4.0 as specified in the project dataset documentation. Raw recordings are not redistributed. Consult the original dataset record before redistributing data or derived artifacts.

STM32 HAL, CMSIS, FreeRTOS, TouchGFX and AI runtime components are subject to their respective license terms. Preserve third-party notices and verify redistribution permissions for generated AI artifacts and model files.

## Author

**Maram Gheribi**  
Electrical Engineer | Embedded Systems | Edge AI  
[GitHub](https://github.com/GhMaram)

\---

*AcousticSense RT — Embedded Intelligence. Real-Time Performance. Industrial Reliability.*

