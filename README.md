# AcousticSense RT

**Real-Time and Resource-Aware Embedded Acoustic Intelligence**

![Platform](https://img.shields.io/badge/Platform-STM32F407-3478CD?style=flat-square)
![RTOS](https://img.shields.io/badge/RTOS-FreeRTOS-21D86A?style=flat-square)
![TinyML](https://img.shields.io/badge/TinyML-FP32%20%7C%20INT8-F6D873?style=flat-square)
![HMI](https://img.shields.io/badge/HMI-TouchGFX-F0AFCA?style=flat-square)
![Languages](https://img.shields.io/badge/Languages-C%20%7C%20C%2B%2B%20%7C%20Python-CBB5F4?style=flat-square)

## 1. Project Overview

**How much competing CPU work can an acoustic classifier tolerate before it misses a 100 ms deadline?**

AcousticSense RT investigates this question using a compact industrial fan classifier on an STM32F407 running FreeRTOS at 25 MHz. Two versions of the same network, FP32 and INT8, process identical inputs while a higher-priority task competes for processor time.

> **Key finding** — At 50% and 75% configured workload, INT8 met the deadline on all 300 jobs across those two conditions. FP32 missed all 300. At 0% and 25%, both models met every observed deadline.

[Architecture](#3-system-architecture) · [Methodology](#5-research-methodology) · [Results](#9-results-and-discussion) · [Demonstration](#10-touchgfx-demonstration)

## 2. Research Objectives

- Determine whether integer quantization changes deadline compliance under controlled scheduling interference.
- Quantify the change in weight storage and estimated AI memory requirements.
- Distinguish time spent in the inference backend from the full response time a periodic application experiences.

## 3. System Architecture

The PC prepares acoustic features and exports the two model variants. The board executes one variant at a time. After each run, the host retrieves the telemetry buffer over ST-LINK for analysis.

```mermaid
flowchart TD
    A["Recorded fan audio"] --> B["PC · Log-Mel features"]
    B --> C["Train CNN and export FP32 and INT8"]
    B --> D["Fixed sequence of 50 inputs"]
    subgraph MCU["STM32F407 · FreeRTOS"]
        R["ReplayTask"] -->|Job queue| I["InferenceTask"]
        W["WorkloadTask"] -.->|Preemption| I
        I -->|Telemetry queue| T["CommTask"]
        T --> M["RAM capture"]
    end
    C -->|Model-specific firmware| I
    D --> R
    M -->|Post-run SWD transfer| P["PC · Capture validation"]
    P --> F["Benchmark analysis"]
    P --> H["TouchGFX replay of a separate capture"]
```

## 4. Hardware Platform

| Component | Experimental configuration |
| --- | --- |
| Board and MCU | STM32F4 Discovery family · STM32F407VGT6 |
| Processor | Arm Cortex-M4F with single-precision floating-point support |
| Clock | **25 MHz during measurements** · 168 MHz device maximum |
| On-chip memory | 1 MiB Flash · 128 KiB main SRAM · 64 KiB CCM RAM |
| Instrumentation | DWT cycle counter for elapsed time · TIM2 for runtime statistics |
| Capture interface | On-board ST-LINK over SWD |

## 5. Research Methodology

### Machine-independent evaluation

The supervised classification study uses 1,875 labeled fan recordings from the DCASE 2020 Task 2 development dataset. Each machine ID appears in only one partition to reduce data leakage. Machine 06 is reserved for testing.

| Partition | Machine IDs | Normal | Anomalous | Total |
| --- | --- | ---: | ---: | ---: |
| Training | 00, 02 | 200 | 766 | 966 |
| Validation | 04 | 100 | 348 | 448 |
| Test | 06 | 100 | 361 | 461 |
| **Total** | **4 machines** | **400** | **1,475** | **1,875** |

The project uses the available labels for supervised training. Its classification protocol differs from the official unsupervised DCASE challenge.

### Acoustic representation

Each one-second window of 16 kHz mono audio produces a **61 × 32 Log-Mel tensor**. The PC applies a Hann window, a 512-point FFT, a 256-sample hop and 32 Mel bands. Per-band normalization uses statistics fitted on the training partition only.

Holding the input sequence fixed isolates inference and scheduling from audio acquisition and feature extraction.

## 6. Neural Network and Quantization

The 1D CNN has **6,154 trainable parameters**. Three convolutional stages learn temporal patterns across the Mel bands. Global average pooling reduces the final feature sequence to a compact representation for the two-class output.

```text
61 × 32 input
  → Conv1D (16 filters, kernel 5) → MaxPool (2)
  → Conv1D (24 filters, kernel 3) → MaxPool (2)
  → Conv1D (32 filters, kernel 3)
  → Global average pooling → Dense (2) → Softmax
```

### STM32Cube AI Studio estimates

| Metric | FP32 | INT8 | Reduction |
| --- | ---: | ---: | ---: |
| Weight storage | 24 KB | 6 KB | 75.0% |
| AI Flash | 32 KB | 25 KB | 21.9% |
| AI RAM | 13 KB | 11 KB | 15.4% |
| Activation buffers | 12 KB | 9 KB | 25.0% |
| Multiply–accumulate operations | 229,784 | 227,608 | 0.95% |

The INT8 model uses one quarter of the estimated weight storage. The estimated AI Flash reduction is smaller because weights account for only part of that footprint. The figures describe the AI component and exclude the rest of the application. Percentages use the displayed values.

## 7. FreeRTOS Architecture

FreeRTOS V10.3.1 uses preemptive scheduling and a 1 kHz tick. The workload task runs at the highest application priority so it can interrupt inference. Higher CMSIS-RTOS2 priority values take precedence.

| Task | Priority | Configured stack | Responsibility |
| --- | ---: | ---: | --- |
| WorkloadTask | 40 | 1 KiB | Generate competing CPU demand every 10 ms |
| ReplayTask | 32 | 1 KiB | Release one feature index every 1,000 ms |
| InferenceTask | 24 | 4 KiB | Run inference, timestamp completion and check the deadline |
| CommTask | 16 | 3 KiB | Format NDJSON and store completed records in RAM |

- **InferenceJobQueue** holds four jobs. ReplayTask submits work without blocking.
- **TelemetryQueue** holds eight results. InferenceTask counts failed submissions so telemetry cannot indefinitely delay inference.
- Consumers block while waiting for work. Critical sections protect shared experiment state and statistics.
- The four configured task stacks total 9 KiB. FreeRTOS uses a 32 KiB heap with heap_4. Peak usage requires separate measurement.

## 8. Experimental Evaluation

The campaign crossed two model representations with four competing workload settings. Each repetition used the same ordered sequence of 50 feature tensors.

| Experimental factor | Value |
| --- | --- |
| Model representations | FP32 and INT8 |
| Configured competing workload | 0%, 25%, 50%, 75% |
| Repetitions | 3 per model and workload combination |
| Job release period | 1,000 ms |
| Response deadline | 100 ms |
| Campaign size | **24 runs · 1,200 timed jobs · 150 jobs per condition** |

### Timing and capture

- **Inference elapsed time** runs from backend entry to completion. It includes input copying, model execution, output handling and any preemption during that interval.
- **Response time** starts at actual job release and ends at completion. It also includes time waiting for the inference task to run.
- **Deadline miss** means response time exceeded 100 ms. A job completing at exactly 100 ms meets the deadline.
- **CPU utilization** is estimated from FreeRTOS non-idle runtime. The workload percentages specify the competing task's configured demand.

The firmware records each result after timing the job. A 25,648-byte RAM buffer holds 50 telemetry frames and their metadata. Post-run extraction avoids debugger reads during measurement. Telemetry processing still consumes processor time.

The campaign audit accepted **24/24 runs and 1,200/1,200 valid records**. It checked sample order, capture consistency, duplicate captures across runs and build fingerprints. These are repeated timing observations of 50 inputs.

## 9. Results and Discussion

![Deadline misses out of 150 per setting. FP32 missed every deadline at 50 and 75 percent load. INT8 recorded no misses.](media/readme/deadline-misses.png)

| Configured competing workload | FP32 misses | INT8 misses |
| ---: | ---: | ---: |
| 0% | 0 / 150 | 0 / 150 |
| 25% | 0 / 150 | 0 / 150 |
| 50% | 150 / 150 | 0 / 150 |
| 75% | 150 / 150 | 0 / 150 |
| **All tested conditions** | **300 / 600 (50%)** | **0 / 600 (0%)** |

**The timing difference emerged under contention.** At 25% configured workload, each model completed all 150 jobs within the deadline. At 50%, FP32 missed all 150 deadlines while INT8 still met every deadline. The same pattern held at 75%. More measurements between 25% and 50% would help locate where FP32 begins to miss deadlines.

**Precision affected storage far more than operation count.** The estimated weight footprint fell by 75%, while the reported multiply–accumulate count changed by less than 1%. An operation count alone cannot explain the observed deadline behavior. Profiling the kernels and time spent preempted would help separate those effects.

For the tested 25 MHz configuration, INT8 is the stronger candidate for meeting the timing requirement. A deployment decision also needs held-out accuracy and false-alarm measurements.

## 10. TouchGFX Demonstration

The PC interface replays a separate 50-job INT8 capture collected at 50% configured workload. Playback preserves the firmware's class decision, score and measured durations. Start, Stop and Reset affect the PC display only.

| Overview | AI Models |
| --- | --- |
| ![Final anomaly prediction and score history](media/readme/overview.webp) | ![AI Studio resource estimates by precision](media/readme/models.webp) |
| **Real-Time** | **Control** |
| ![Measured timing and estimated CPU utilization](media/readme/timing.webp) | ![Fixed INT8 settings and completed 50-job replay](media/readme/control.webp) |

The final job produced an **anomaly** prediction with a score of **0.941**. Its inference time was 41.991 ms, response time was 42.108 ms and estimated CPU utilization was 53%. The display rounds both times to two decimal places. The first job lacked a CPU reading, so the graph omits that point.

## 11. Limitations and Future Research

| Current evidence boundary | Next experiment |
| --- | --- |
| Timing covers inference on precomputed features | Add microphone capture and on-device DSP, then measure end-to-end latency |
| Three repetitions per condition at one clock frequency | Increase repetitions, vary clock speed and sample intermediate workloads |
| No observed INT8 misses in 600 jobs | Evaluate additional interference patterns and bound response time analytically |
| Diagnostic class decisions with uncalibrated scores | Compare held-out recall, macro F1 and false-alarm rates for each precision |
| Model memory estimates and configured stack sizes | Measure linked firmware footprint, peak stack and heap use, and energy per inference |
| Recorded HMI playback | Compare RAM logging with live serial telemetry and quantify monitoring overhead |

The observed deadline outcomes apply to this experiment. They do not establish a worst-case execution-time guarantee.

## 12. References

- [STM32F407VG datasheet](https://www.st.com/resource/en/datasheet/stm32f407vg.pdf) and [Discovery kit user manual UM1472](https://www.st.com/resource/en/user_manual/dm00039084-stm32f4discovery-kit-with-stm32f407vg-mcu-stmicroelectronics.pdf)
- [FreeRTOS kernel documentation](https://www.freertos.org/Documentation/00-Overview) and [CMSIS-RTOS2 API](https://arm-software.github.io/CMSIS_6/latest/RTOS2/index.html)
- [ST Edge AI Developer Cloud](https://stm32ai.st.com/) and [TouchGFX documentation](https://support.touchgfx.com/)
- [DCASE 2020 Task 2 protocol](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds) and [development dataset on Zenodo](https://doi.org/10.5281/zenodo.3678171)

**Dataset.** The development dataset is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Raw recordings are excluded from this repository.

**Software.** Refer to the repository's license file, where provided, for original project code. Third-party libraries, vendor runtimes and generated components retain their respective terms. The dataset license applies separately.

## 13. Scientific Research Report

The complete scientific report presents the research methodology, system implementation, FreeRTOS architecture, FP32 vs INT8 comparison, experimental evaluation, and real-time performance analysis.

📄 **[Read the Full AcousticSense RT Scientific Report](docs/AcousticSense_RT_Research_Report.pdf)**

---

## Author

**Maram Gheribi**  
Electrical Engineer | Embedded Systems | Edge AI  
[GitHub](https://github.com/GhMaram)

---

*AcousticSense RT — Embedded Intelligence. Real-Time Performance. Industrial Reliability.*
