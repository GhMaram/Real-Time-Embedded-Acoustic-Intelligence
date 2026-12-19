# AcousticSense RT

**Real-Time and Resource-Aware Embedded Acoustic Intelligence**

![Status](https://img.shields.io/badge/Status-Going%20on-A4E4AE?style=flat-square)
![Platform](https://img.shields.io/badge/Platform-STM32F407-3478CD?style=flat-square)
![RTOS](https://img.shields.io/badge/RTOS-FreeRTOS-9BD7FA?style=flat-square)
![TinyML](https://img.shields.io/badge/TinyML-FP32%20%7C%20INT8-F6D873?style=flat-square)
![HMI](https://img.shields.io/badge/HMI-TouchGFX-F0AFCA?style=flat-square)
![Languages](https://img.shields.io/badge/Languages-C%20%7C%20C%2B%2B%20%7C%20Python-CBB5F4?style=flat-square)

## 1. Project Overview

Can an STM32F407 classify fan sounds within **100 ms** while a higher-priority task competes for CPU time?

AcousticSense RT compares FP32 and INT8 versions of a compact acoustic classifier under FreeRTOS. The study measures how precision and competing work affect response time and deadline compliance. It also compares the memory requirements estimated for each model.

**Across 24 hardware runs, INT8 met the deadline in all 600 observations. FP32 met it in 300 of 600.** All observed FP32 misses occurred at the 50% and 75% configured workloads.

[Architecture](#5-system-architecture) · [Build instructions](#11-build--installation) · [Results](#15-results) · [Demonstration](#16-demonstration) · [Limitations](#18-limitations)

![AcousticSense RT overview showing the last recorded INT8 prediction, anomaly history and timing](media/readme/overview.webp)

*TouchGFX on Windows displays the final sample from a separate 50-record STM32 capture.*

## 2. Key Features

- Classify industrial fan recordings as normal or anomalous using a 6,154-parameter 1D CNN.
- Run FP32 and full-integer INT8 inference on the same microcontroller using a fixed sequence of inputs.
- Vary the competing workload while keeping the release period and response deadline constant.
- Record timing, processor utilization estimates, prediction scores and deadline misses for each job.
- Check capture integrity and firmware fingerprints before comparing runs.
- Replay recorded results in a four-screen TouchGFX simulator with no physical display.

## 3. Hardware Specifications

| Component | Role in the prototype |
| --- | --- |
| STM32F407VGT6 | Executes the CNN and schedules four FreeRTOS tasks |
| On-board ST-LINK | Programs the target and reads completed captures over SWD |
| USB data cable | Connects the host to the board's ST-LINK interface and supplies power in the test setup |
| Windows PC | Extracts features, builds firmware, audits results and runs TouchGFX |
| Acoustic input | Recorded industrial fan audio. The benchmark uses precomputed feature tensors |
| Sensors and actuators | No external microphone, physical fan, motor driver or actuator is required |
| Display | PC simulator. No LCD or touchscreen is connected |

## 4. Development Board

| Specification | Value |
| --- | --- |
| Board family | STM32F4DISCOVERY, STM32F407VG Discovery kit |
| Processor | Arm Cortex-M4F with single-precision FPU |
| Maximum CPU clock | 168 MHz |
| **CPU clock during the benchmark** | **25 MHz** |
| Internal Flash | 1 MiB |
| Main SRAM | 128 KiB |
| Core-coupled memory | 64 KiB CCM RAM |
| Timing sources | DWT cycle counter for elapsed time, TIM2 for runtime statistics, TIM6 for the HAL timebase |

The reported deadline results apply to the 25 MHz configuration. The campaign did not measure performance at 168 MHz.

## 5. System Architecture

```mermaid
flowchart TD
    A["Recorded fan audio"] --> B["PC · Log-Mel extraction"]
    B --> C["Train 1D CNN and export FP32 / INT8"]
    B --> D["Freeze 50 ordered feature tensors"]
    C --> E["STM32Cube AI Studio · model code and weights"]
    subgraph Target["STM32F407 · FreeRTOS"]
        R["ReplayTask"] --> J["Inference job queue"]
        J --> I["InferenceTask"]
        W["WorkloadTask"] -.->|Preemption| I
        I --> Q["Telemetry queue"]
        Q --> T["CommTask"]
        T --> M["RAM capture"]
    end
    D --> R
    E --> I
    M -->|ST-LINK after completion| P["PC · decode and verify"]
    P --> F["Benchmark analysis"]
    P --> H["TouchGFX hardware replay"]
```

**The two replay stages serve different purposes.** The board reuses recorded inputs to execute real inference. The PC later replays recorded outputs to visualize what happened during a run.

## 6. Hardware Design

```text
Windows PC             Discovery board
                       ┌─────────────────────────────────────┐
USB data cable ───────►│ ST-LINK ── SWDIO ── PA13   STM32F407 │
                       │         ├─ SWCLK ── PA14             │
                       │         └─ Reset ── NRST             │
                       └─────────────────────────────────────┘
```

| Signal | Target pin | Function |
| --- | --- | --- |
| SWDIO | PA13 | Bidirectional debug data |
| SWCLK | PA14 | Debug clock |
| NRST | NRST | Target reset |
| GND | GND | Shared electrical reference |

These connections are on the Discovery board. Use the ST-LINK USB connector with the on-board probe connected to the target. The benchmark transfers results after execution through the debugger. It requires no UART wiring.

## 7. Firmware Architecture

| Layer | Implementation | Responsibility |
| --- | --- | --- |
| Hardware support | STM32Cube HAL and CMSIS | Clock, timers, interrupts and processor registers |
| Middleware | FreeRTOS, CMSIS-RTOS2 and ST AI runtime | Scheduling, communication and neural network execution |
| Application | Acoustic application, experiment and workload modules | Job release, state transitions and controlled interference |
| Inference | Model-specific FP32 or INT8 backend | Prepare input, execute the network and decode predictions |
| Instrumentation | DWT, runtime counters and RAM logger | Measure timing and preserve telemetry for inspection |

The experiment manager tracks ready, running, stopped, completed and error states. Each firmware run uses one model backend. The application records the model identity with every prediction.

## 8. RTOS Architecture

FreeRTOS V10.3.1 uses preemptive scheduling with a 1 kHz tick. Higher CMSIS-RTOS2 priority values indicate higher scheduling priority.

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

## 9. Technologies & Tools

| Area | Tools |
| --- | --- |
| Firmware | C, STM32CubeIDE 1.18.1, STM32CubeMX, Arm GCC, GDB, ST-LINK |
| Scheduling | FreeRTOS, CMSIS-RTOS2 |
| Signal processing and ML | Python, NumPy, SciPy, TensorFlow, Keras, TensorFlow Lite |
| Embedded inference | STM32Cube AI Studio and ST AI runtime |
| Visualization | TouchGFX Designer, C++, Model–View–Presenter |
| Analysis and version control | Python, Matplotlib, NDJSON, SHA-256, Git and GitHub |

## 10. Project Structure

```text
TinyML-STM32F4/
├── config/                      Experiment plans and acoustic configuration
├── dataset/                     Local recordings and processed features
├── ml/acoustics/                Dataset preparation, DSP and CNN scripts
├── models/acoustic/             Model definitions and local model exports
├── ai_studio/                   Local AI Studio exports and reports
├── firmware/                    Earlier embedded development
├── firmware_rtos/
│   └── TinyML_F407_RTOS/        STM32CubeIDE FreeRTOS project
├── hmi/AcousticSense_RT_HMI/    Original TouchGFX simulator project
├── tools/                       Backend installation, capture, audit and replay
├── results/
│   ├── benchmarks_ram/          H3 run records, analysis and audit reports
│   └── hmi_replay/              Separate TouchGFX demonstration evidence
├── media/readme/                HMI screenshots and deadline chart
├── docs/                        Design notes and validation procedures
└── workspace/                   Local working copies, backups and replay project
```

This tree describes the working project. A public checkout may omit generated runtime files, model binaries, recordings, build archives and local captures. The full integrity audit requires the original evidence files.

## 11. Build & Installation

### Prepare the host

Use Windows PowerShell with Git, Python, STM32CubeIDE, TouchGFX Designer and the matching ST AI runtime available. Run the following from the directory where you want to create a new checkout.

```powershell
git clone https://github.com/GhMaram/TinyML-STM32F4.git
Set-Location TinyML-STM32F4
py -3 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
```

For an existing checkout, start at the repository root and reuse the existing virtual environment. Calling its interpreter directly avoids PowerShell activation-script restrictions.

### Build and flash the target

1. In STM32CubeIDE, select **File → Import → General → Existing Projects into Workspace**. Select `firmware_rtos/TinyML_F407_RTOS`.
2. Confirm the active project contains the intended AI runtime, matching network sources, model backend and 50 ordered replay inputs. If those local artifacts are absent, restore or generate them before building. See `tools/install_int8_backend.py` and `tools/install_fp32_backend.py`.
3. For the RAM benchmark, follow `docs/23_hardware_ram_benchmark.md` and `docs/24_final_ram_audit.md`. Confirm the model, 25 MHz clock, configured load, 1,000 ms period and 100 ms deadline.
4. Select **Project → Clean**, then **Build Project**. Connect the ST-LINK USB port and launch **Debug As → STM32 C/C++ Application** to flash the board.
5. Resume from `main()`. Disable automatic debugger polling and avoid breakpoints during measurement. After completion, suspend the target, inspect `ac_bench_capture.meta` and export the capture. Preserve the matching ELF and MAP files before rebuilding.

### Audit an existing campaign

Run these commands with the plan, 24 captures, provenance files and matching build archives available locally.

```powershell
& $py tools\finalize_ram_benchmark.py --audit
& $py tools\finalize_ram_benchmark.py --analyze
```

### Launch the recorded hardware demonstration

The replay installer requires the complete original TouchGFX project, including its framework tools, and the preserved demonstration capture.

```powershell
& $py tools\install_hmi_hardware_replay.py --self-test
& $py tools\install_hmi_hardware_replay.py --capture .\results\hmi_replay\capture.ram
Get-ChildItem .\workspace\hmi_replay\AcousticSense_RT_HMI -Filter *.touchgfx
```

Open the listed project in TouchGFX Designer, select **Run Simulator**, then **Control → Start Replay**. If a replay copy already exists, open it directly or use a fresh installer output directory. The simulator can play the captured results with the board disconnected.

## 12. System Workflow

1. **Prepare the data.** Select labeled fan recordings from the DCASE 2020 Task 2 development dataset. Split by machine ID before fitting normalization.
2. **Extract features.** Process one-second, 16 kHz mono windows with a Hann window, 512-point FFT, 256-sample hop and 32 Mel bands. Each input contains 61 time frames × 32 bands.
3. **Train and convert.** Train three Conv1D stages with 16, 24 and 32 filters, followed by global average pooling and a two-class output. Export FP32 and INT8 variants.
4. **Deploy and execute.** Build a model-specific target image and release the same ordered sequence of 50 feature tensors under each workload.
5. **Measure.** Timestamp job release, backend start and completion. Store the predicted class, score, timing, CPU estimate, validity and deadline flag.
6. **Analyze and display.** Read the completed RAM buffer via ST-LINK, validate the records, compare repeated runs and replay a separate capture in TouchGFX.

### Dataset split

| Partition | Machine IDs | Normal | Anomalous | Total |
| --- | --- | ---: | ---: | ---: |
| Training | 00, 02 | 200 | 766 | 966 |
| Validation | 04 | 100 | 348 | 448 |
| Test | 06 | 100 | 361 | 461 |
| **Total** | **4 machines** | **400** | **1,475** | **1,875** |

The project uses supervised binary classification. The official DCASE task uses an unsupervised evaluation protocol. Timing repetitions reuse 50 inputs and do not constitute 1,200 independent test recordings.

## 13. Testing & Validation

| Test scope | Reported outcome |
| --- | --- |
| Dataset validation | Audio format, sampling rate, machine separation and exact cross-split duplicate checks passed |
| Offline FreeRTOS checks | 21/21 source and ELF checks passed |
| Collector and statistical analysis | 8/8 collector tests and 15/15 analysis tests passed |
| Offline integration | 9/9 integration tests and 7/7 audit checks passed |
| Original HMI | 42 functional cases covering controls, navigation, graphs and boundaries |
| Hardware stress tests | 24/24 runs accepted, 1,200/1,200 valid records |
| Hardware replay | 15/15 parser self-tests and 5/5 capture integrity checks passed |

The campaign audit checks ordered records, metadata, captured bytes, duplicate captures and build fingerprints. A run can pass the integrity audit even if every job misses its deadline. The operator remains responsible for verifying fresh starts and the firmware actually flashed.

## 14. Performance Benchmarks

### Model resource estimates

STM32Cube AI Studio estimates apply to the AI component. Total linked firmware usage also includes the runtime, application, replay inputs and instrumentation.

| Metric | FP32 | INT8 | Reduction |
| --- | ---: | ---: | ---: |
| Weight storage | 24 KB | 6 KB | 75.0% |
| AI Flash | 32 KB | 25 KB | 21.9% |
| AI RAM | 13 KB | 11 KB | 15.4% |
| Activation buffers | 12 KB | 9 KB | 25.0% |
| Multiply–accumulate operations | 229,784 | 227,608 | 0.95% |

Percentages use the displayed estimates. Buffer and weight figures can overlap the reported AI totals.

### Hardware timing and instrumentation

| Metric | Definition or observation |
| --- | --- |
| Inference elapsed time | Backend start to completion, including input copying, output handling and preemption |
| Response time | Actual job release to completion, including queueing |
| Deadline miss | Response time strictly greater than 100 ms |
| CPU utilization | Estimated from FreeRTOS non-idle runtime, separately from the configured competing workload |
| RAM logger | 25,648 bytes for 12 metadata words and 50 frames of 512 bytes each |
| Power and energy | Unmeasured. No energy-saving claim is made |

In the **last sample of the INT8 demonstration** at 50% configured workload, inference took **41.991 ms**, response time was **42.108 ms**, and estimated CPU utilization was **53%**. These values describe one sample. The full campaign results below aggregate deadline outcomes.

## 15. Results

The H3 campaign used RAM logging with post-run ST-LINK extraction. Each configuration contains three runs of 50 jobs. The same 100 ms deadline applied throughout.

![Deadline misses out of 150 per setting. FP32 missed every deadline at 50 and 75 percent load. INT8 recorded no misses.](media/readme/deadline-misses.png)

| Configured competing workload | FP32 misses | INT8 misses |
| ---: | ---: | ---: |
| 0% | 0 / 150 | 0 / 150 |
| 25% | 0 / 150 | 0 / 150 |
| 50% | 150 / 150 | 0 / 150 |
| 75% | 150 / 150 | 0 / 150 |
| **All tested conditions** | **300 / 600 (50%)** | **0 / 600 (0%)** |

At 25 MHz, both variants met every observed deadline through 25% configured workload. At 50% and 75%, only INT8 met the deadline. The four tested settings leave the exact FP32 transition point between 25% and 50% unresolved.

For this timing requirement, the results favor INT8. Model selection also requires held-out classification metrics, particularly the cost of missed anomalies and false alarms.

## 16. Demonstration

Open **Control**, select **Start Replay** and switch between **Overview** and **Real-Time**. The HMI reads recorded predictions in order. Stop and Reset affect local playback. The captured configuration stays fixed.

| AI Models | Real-Time |
| --- | --- |
| ![FP32 and INT8 resource estimates](media/readme/models.webp) | ![Inference history, CPU estimates and deadline status](media/readme/timing.webp) |
| AI Studio estimates for both models | Recorded timing and CPU history |

![Completed replay showing INT8, 50 percent configured workload and 50 of 50 samples](media/readme/control.webp)

At sample 50, the Overview screen shows **ANOMALY**, score **0.941**, and **zero deadline misses**. Sample 1 has no CPU estimate. The HMI displays `--` for that reading and excludes it from CPU history.

## 17. Technical Challenges

| Challenge | Implemented solution |
| --- | --- |
| Comparing precision under scheduling interference | Reuse the same feature order, period and deadline across models and repeat each condition three times |
| Debugger-assisted streaming interrupted capture | Store the full run in RAM and read it after completion |
| Duplicate or mislabeled experiments | Check model identity, sequence, dump hashes and build provenance, then repeat suspect runs |
| TouchGFX graph clipped measured latency | Expand the inference axis to accommodate recorded values and use explicit integer grid intervals |
| Missing conversion tools in the replay copy | Restore the TouchGFX framework tools, including their nested build directories |
| Rounded scores can obscure a class decision | Preserve the firmware's class separately from its displayed score |

## 18. Limitations

- Audio comes from recordings. The benchmark excludes microphone acquisition and on-device Log-Mel extraction.
- The HMI demonstrates recorded telemetry. Continuous board-to-PC streaming and remote experiment control remain unverified.
- Observed timings apply to the tested firmware, clock and workloads. They provide no proven worst-case execution-time bound.
- No bare-metal baseline, live telemetry overhead comparison, physical power measurement or peak runtime RAM measurement is reported here.
- Predicted classes use diagnostic argmax. The score is uncalibrated, and deadline compliance alone says nothing about classification accuracy.

## 19. Future Improvements

1. Report precision, recall, macro F1 and confusion matrices on the held-out machine for both CNN variants.
2. Sweep intermediate workloads between 25% and 50% to locate the FP32 deadline transition more precisely.
3. Compare bare-metal and FreeRTOS builds, then quantify the overhead of serial logging and live HMI updates.
4. Measure peak heap use, task stack headroom and energy per inference on the board.
5. Integrate microphone acquisition and embedded feature extraction, then measure end-to-end response time.

## 20. References & License

- [STM32F407VG datasheet](https://www.st.com/resource/en/datasheet/stm32f407vg.pdf) and [Discovery kit user manual UM1472](https://www.st.com/resource/en/user_manual/dm00039084-stm32f4discovery-kit-with-stm32f407vg-mcu-stmicroelectronics.pdf)
- [FreeRTOS kernel documentation](https://www.freertos.org/Documentation/00-Overview) and [CMSIS-RTOS2 API](https://arm-software.github.io/CMSIS_6/latest/RTOS2/index.html)
- [ST Edge AI Developer Cloud](https://stm32ai.st.com/) and [TouchGFX documentation](https://support.touchgfx.com/)
- [DCASE 2020 Task 2 protocol](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds) and [development dataset on Zenodo](https://doi.org/10.5281/zenodo.3678171)

**Dataset.** The development dataset is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Raw recordings are excluded from this repository.

**Software.** Refer to the repository's license file, where provided, for original project code. Third-party libraries, vendor runtimes and generated components retain their respective terms. The dataset license applies separately.

---

## Author

**Maram Gheribi**  
Electrical Engineer | Embedded Systems | Edge AI  
[GitHub](https://github.com/GhMaram)

---

*AcousticSense RT — Embedded Intelligence. Real-Time Performance. Industrial Reliability.*
