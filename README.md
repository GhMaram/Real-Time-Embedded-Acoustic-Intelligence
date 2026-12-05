# Timing- and Resource-Aware TinyML on STM32F4

![Status](https://img.shields.io/badge/Status-In_Development-orange)
![Platform](https://img.shields.io/badge/Platform-STM32F4-blue)
![Language](https://img.shields.io/badge/Language-C%20%7C%20Python-purple)
![RTOS](https://img.shields.io/badge/RTOS-FreeRTOS-green)
![AI](https://img.shields.io/badge/AI-TinyML-red)

## 1. Project Overview

A research-oriented embedded AI project investigating
the impact of neural network quantization and concurrent
real-time workloads on resource-constrained microcontrollers.

The project compares FP32 and INT8 neural network
representations on STM32F407, focusing on accuracy,
memory efficiency and real-time predictability.

## 2. Research Question

How can embedded artificial intelligence be optimized
to operate efficiently under limited memory, processing
resources and real-time constraints?

## 3. Objectives

- Train a lightweight neural network for a selected industrial time-series classification problem.
- Deploy FP32 and INT8 models on STM32F407.
- Evaluate the impact of quantization on accuracy.
- Analyze Flash and RAM consumption.
- Measure inference latency and CPU cycles.
- Integrate AI inference within FreeRTOS.
- Investigate jitter and deadline misses under CPU load.
- Establish reproducible performance benchmarks.

## 4. Hardware Specifications

| Parameter | Specification |
|---|---|
| Microcontroller | STM32F407VGT6 |
| Processor | ARM Cortex-M4 |
| Architecture | 32-bit |
| Maximum frequency | 168 MHz |
| Flash | 1 MB |
| SRAM | 128 KB |
| CCM RAM | 64 KB |
| Total main RAM | 192 KB |
| FPU | Single precision |
| DSP | Supported |

## 5. Technology Stack

### Embedded Systems

- STM32F407
- Embedded C
- STM32CubeIDE
- STM32CubeMX
- FreeRTOS
- DWT Cycle Counter

### Artificial Intelligence

- Python 3.13
- TensorFlow / Keras
- TinyML
- 1D Convolutional Neural Networks
- Post-Training Quantization
- STM32Cube AI Studio

### Data Analysis and Validation

- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy

### Development Tools

- Visual Studio Code
- Git
- GitHub

## 6. System Architecture

```mermaid
flowchart TD
    A[Sensor Dataset] --> B[Data Preprocessing]
    B --> C[Neural Network Training]
    C --> D[FP32 Model]
    D --> E[INT8 Quantization]
    D --> F[STM32 AI Deployment]
    E --> F
    F --> G[FreeRTOS Integration]
    G --> H[Performance Benchmarking]
    H --> I[Results and Analysis]
```

## 7. Performance Metrics

| Metric | FP32 | INT8 |
|---|---|---|
| Accuracy | Pending | Pending |
| Model size | Pending | Pending |
| Flash consumption | Pending | Pending |
| RAM consumption | Pending | Pending |
| Mean inference latency | Pending | Pending |
| Maximum observed latency | Pending | Pending |
| CPU cycles | Pending | Pending |
| Jitter | Pending | Pending |
| Deadline-miss ratio | Pending | Pending |

## 8. Repository Structure

| Directory | Description |
|---|---|
| firmware/ | Embedded firmware |
| ml/ | Training and quantization scripts |
| dataset/ | Dataset preparation |
| models/ | Trained neural networks |
| ai_studio/ | Generated AI code and reports |
| benchmarks/ | Experimental measurements |
| analysis/ | Performance analysis and graphs |
| docs/ | Technical documentation |
| tools/ | Testing and automation tools |
| media/ | Demonstration materials |

## 9. Development Roadmap

- [x] Microcontroller identification
- [ ] Physical hardware verification
- [x] Development environment preparation
- [ ] Machine Learning fundamentals
- [ ] Dataset exploration and preprocessing
- [ ] FP32 model training
- [ ] INT8 quantization
- [ ] Embedded AI deployment
- [ ] Memory profiling
- [ ] FreeRTOS integration
- [ ] Real-time performance experiments
- [ ] Experimental analysis
- [ ] Technical report
- [ ] Final demonstration

## 10. Project Timeline

| Milestone | Target |
|---|---|
| Fundamentals and baseline | December 4–10, 2026 |
| Quantization and profiling | December 11–17, 2026 |
| Real-time experiments | December 18–24, 2026 |
| Analysis and documentation | December 25–30, 2026 |
| Final release | December 31, 2026 |

## 11. Expected Applications

- Embedded artificial intelligence
- Industrial predictive maintenance
- Automotive embedded systems
- Intelligent IoT devices
- Wearable technologies
- Real-time cyber-physical systems

## 12. Project Status

Currently under development.

All experimental results will be based on documented,
reproducible measurements. No performance improvements
are claimed before experimental validation.

## 13. Educational Experiments

Before implementing the final research application,
six educational experiments were conducted to develop
the required Machine Learning and TinyML fundamentals.

The final industrial application will be selected
separately based on professional relevance,
dataset availability and embedded resource constraints.

# AcousticSense RT

### Real-Time and Resource-Aware Embedded Acoustic AI

Industrial acoustic anomaly detection using
TinyML on STM32F407 and FreeRTOS.

## Overview

AcousticSense RT investigates the trade-offs between
classification performance, memory consumption
and real-time execution of embedded AI models.

The system analyzes recorded industrial machine
sounds using acoustic feature extraction and
a lightweight neural network.

FP32 and INT8 implementations will be evaluated
under controlled real-time operating conditions.

## Research Focus

- Industrial acoustic anomaly classification
- Digital signal processing
- Lightweight convolutional neural networks
- FP32 versus INT8 quantization
- STM32 embedded inference
- FreeRTOS scheduling
- Memory and execution-time benchmarking
- Deadline and workload analysis

## Technologies

- STM32F407VGT6
- FreeRTOS
- Embedded C
- Python
- TensorFlow and Keras
- STM32Cube AI Studio
- STM32CubeIDE
- CMSIS-DSP
- NumPy, SciPy and Matplotlib
- Git and GitHub

## Educational Experiments

The repository also contains preliminary learning
experiments covering machine learning, neural
networks, CNN architectures and model evaluation.

These experiments are independent of the final
industrial acoustic monitoring application.

## Project Status

Work in progress.

- [x] Development environment preparation
- [x] Machine Learning and TinyML learning phase
- [x] Industrial application selection
- [ ] Acoustic dataset preparation
- [ ] FP32 model development
- [ ] INT8 quantization
- [ ] STM32 deployment
- [ ] FreeRTOS integration
- [ ] Hardware benchmarking
- [ ] Final technical documentation

## Dataset

DCASE 2020 Task 2 Development Dataset.

https://zenodo.org/records/3678171

Dataset license: CC BY-NC-SA 4.0.

Raw datasets are not distributed in this repository.

## Results

Experimental results will be added after
implementation and validation.

No hardware performance results are claimed
before measurements are performed.

## Target Completion

December 31, 2026.
