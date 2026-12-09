# AcousticSense RT — TouchGFX offline validation

**Author:** Maram Gheribi  
**Project:** Real-Time and Resource-Aware TinyML for Industrial Acoustic Anomaly Detection on STM32F4  
**Phase:** Step 10A — PC simulator development  
**Status:** Functional campaign passed (42/42, user-reported, including retests); final visual patch regression and repository commit pending.

## 1. Objective and scope

Develop and validate a four-screen human-machine interface for configuration, monitoring and analysis of acoustic anomaly detection experiments, without requiring the physical STM32F407 board. The PC application uses deterministic synthetic telemetry. It does not execute the trained CNN or FreeRTOS on the MCU. No claim about physical timing, CPU utilization, power, classification accuracy or schedulability follows from these simulator results.

## 2. Environment and architecture

- TouchGFX Designer 4.26.0, Windows PC simulator, C++.
- Display design: 800 × 480 pixels, 24-bit color.
- Application directory: `hmi/AcousticSense_RT_HMI/`.
- Shared Model owns the simulation engine; active presenters forward state to views. Screen changes do not own or restart the experiment.
- Generated code is recreated by Designer; custom logic resides in `gui/include/gui/` and `gui/src/`.

```mermaid
flowchart TD
    A[Overview] <--> P[Presenters]
    B[AI Models - static estimates] --- P
    C[Real-Time] <--> P
    D[Control] <--> P
    P <--> M[Shared Model and ModelListener]
    M <--> E[Deterministic SimulationEngine]
    E --> H[60-sample circular history]
    E --> T[Latest telemetry and counters]
    F[Future STM32 telemetry adapter] -. planned .-> M
```

| Screen | Purpose |
|---|---|
| Overview | Machine state, anomaly score, selected model, anomaly history and runtime summary |
| AI Models | FP32 / INT8 resource comparison from STM32Cube AI Studio estimates |
| Real-Time | Inference/response time, CPU utilization, deadline misses and history graphs |
| Control | Model, workload, deadline, sample count, start/stop/reset, status and progress |

The interface uses 18 buffered dynamic text widgets, three dynamic graphs and 13 experiment callbacks. Twelve navigation interactions connect the four screens; a separate exhaustive navigation test record was not supplied.

## 3. Simulation configuration and behavior

| Parameter | Default | Allowed values |
|---|---|---|
| Model | INT8 | FP32, INT8 |
| Requested synthetic CPU workload | 25% | 0%, 25%, 50%, 75% |
| Deadline | 100 ms | 10–1000 ms, increments of 10 ms |
| Samples | 50 | 10–500, increments of 10 |
| Replay period | 1000 simulated ms | Fixed |
| History | 60 samples | Fixed circular buffer |

The shared Model advances the engine every 60 GUI ticks, assuming a nominal 60 Hz simulator tick rate. This is simulated time rather than a wall-clock guarantee. Synthetic inference time, response time, scores and utilization depend on the configuration and sample sequence. A deadline miss is recorded when `responseUs > deadlineUs`. Configuration is locked while running. Changing configuration outside a run clears previous results to prevent mixing experiments. START begins a fresh run; STOP preserves the current results; RESET clears results while retaining configuration. The history retains the most recent 60 samples. These properties are based on the Stage 3 source and the user-reported tests.

```mermaid
stateDiagram-v2
    [*] --> Ready
    Ready --> Running: START
    Running --> Stopped: STOP
    Running --> Completed: All samples processed
    Running --> Ready: RESET
    Stopped --> Ready: RESET
    Completed --> Ready: RESET
    Stopped --> Running: START
    Completed --> Running: START
```

## 4. AI resource estimates (not hardware measurements)

| Metric | FP32 | INT8 | Approximate reduction |
|---|---:|---:|---:|
| AI flash | 32 KB | 25 KB | 21.9% |
| AI RAM | 13 KB | 11 KB | 15.4% |
| Weights | 24 KB | 6 KB | 75.0% |
| MACC | 229,784 | 227,608 | 0.95% |

These values were recorded from prior STM32Cube AI Studio analysis; reductions use the rounded displayed values. They are not total firmware memory, measured latency or measured energy savings.

## 5. Functional test campaign

Evidence: manual simulator results submitted by the user in the project conversation, plus the user's confirmation of corrected text rendering and the stress-scenario screenshot. The following is a consolidated final result after corrections, not an assertion that every case passed on its first attempt. No automated GUI test runner was used. The final visual patch was provided after this campaign and has not yet been confirmed on the user's PC.

| Category | Cases | Passed |
|---|---|---:|
| Configuration | TC-01–07 | 7/7 |
| Execution | TC-08–13 | 6/6 |
| Telemetry | TC-14–21 | 8/8 |
| Deadline detection | TC-22–27 | 6/6 |
| Cross-screen synchronization | TC-28–33 | 6/6 |
| Boundary and robustness | TC-34–42 | 9/9 |
| **Total** | **42** | **42/42 (100%)** |

| ID | Test / acceptance criterion | Final result |
|---|---|---|
| TC-01 | FP32 selection updates | PASS |
| TC-02 | INT8 selection updates | PASS |
| TC-03 | All four workload choices update | PASS |
| TC-04 | Deadline increases by 10 ms | PASS |
| TC-05 | Deadline decreases by 10 ms | PASS |
| TC-06 | Sample count increases by 10 | PASS |
| TC-07 | Sample count decreases by 10 | PASS |
| TC-08 | START changes state to RUNNING | PASS |
| TC-09 | Sample counter increases | PASS |
| TC-10 | Progress bar and percentage advance | PASS |
| TC-11 | STOP preserves results and stops counting | PASS |
| TC-12 | RESET clears progress and restores READY | PASS |
| TC-13 | Run completes at target sample count | PASS |
| TC-14 | Machine status renders correctly | PASS — after font correction |
| TC-15 | Anomaly score renders and updates within 0–1 | PASS — after font correction |
| TC-16 | Active model renders correctly | PASS — after font correction |
| TC-17 | Anomaly graph receives samples | PASS |
| TC-18 | Inference time updates | PASS |
| TC-19 | Response time updates and is at least inference time | PASS |
| TC-20 | CPU utilization updates | PASS |
| TC-21 | Both real-time graphs update | PASS |
| TC-22 | Normal scenario has zero misses | PASS |
| TC-23 | Normal scenario shows green NO MISSES | PASS |
| TC-24 | Stress scenario miss counter increases | PASS — after stress retest |
| TC-25 | Stress scenario shows red MISSES status | PASS — after stress retest |
| TC-26 | Stress scenario records 10/10 misses | PASS — after stress retest |
| TC-27 | RESET clears missed-deadline counter | PASS |
| TC-28 | Active model synchronized across screens | PASS |
| TC-29 | Experiment continues across screen changes | PASS |
| TC-30 | Anomaly history retained | PASS |
| TC-31 | Real-time histories retained | PASS |
| TC-32 | Configuration retained | PASS |
| TC-33 | Completion state synchronized | PASS |
| TC-34 | Minimum deadline clamps at 10 ms | PASS |
| TC-35 | Maximum deadline clamps at 1000 ms | PASS |
| TC-36 | Minimum sample count clamps at 10 | PASS |
| TC-37 | Maximum sample count clamps at 500 | PASS |
| TC-38 | Configuration protected while running | PASS |
| TC-39 | Repeated START does not restart or accelerate | PASS |
| TC-40 | STOP while idle remains stable | PASS |
| TC-41 | RESET during execution stops and clears run | PASS |
| TC-42 | Graphs continue after 60 samples (70-sample run) | PASS |

## 6. Deadline monitoring: positive and negative tests

| Scenario | Model | Workload | Deadline | Samples | Final observed misses |
|---|---|---:|---:|---:|---:|
| A — normal | INT8 | 25% | 100 ms | 10 | 0 |
| B — deliberate stress | FP32 | 75% | 10 ms | 10 | 10 |

The stress retest screenshot showed 13.89 ms inference time and 16.59 ms response time for the last sample. The displayed response exceeded its deadline by 6.59 ms. Detecting the violation is a successful monitoring test, not successful real-time performance. The target in intended operating conditions remains zero missed deadlines. All numbers here are synthetic.

## 7. Defects and corrective actions

| Issue | Correction | Verification |
|---|---|---|
| Build failed with `-Werror=format-nonliteral` | Replaced variadic `std::snprintf` wrapper call with TouchGFX Unicode formatting | Simulator subsequently compiled and ran, per user |
| Missing glyphs displayed as `?` | Enabled printable ASCII ranges across all 14 typographies in `assets/texts/texts.xml` | User confirmed rendering works |
| CPU percentage symbol missing | Provided visual patch using `%u%c` and explicit percent character, also applied to workload and progress | Pending post-patch simulator check |
| Miss counter stayed green when nonzero | Provided dynamic color change in Overview and Real-Time views | Pending post-patch simulator check |

The earlier standalone test runs reported 12 simulation-engine tests and 5 shared-Model tests passing (17/17). These are separate from the 42 manual GUI cases; they are not hardware tests. Re-run them after changes to the simulation engine or Model.

## 8. Final regression and repository handoff

- Confirm the final visual patch compiles and renders CPU/workload/progress percentages correctly.
- Re-run scenarios A and B; verify both miss counters turn green at zero and red at nonzero values.
- Verify RESET and cross-screen navigation after the patch.
- Review tracked changes and exclude temporary archives, build output, executables, caches and any unlicensed third-party assets from publication. Preserve required TouchGFX project configuration and source assets under the applicable license.
- Commit the HMI sources and this report only after reviewing the staged files. Record the commit identifier and regression results.

## 9. Hardware integration limitations and next work

The STM32F407 hardware deployment is intentionally deferred. Future work must connect the HMI to real target telemetry and validate actual inference and response latency, CPU utilization, firmware memory usage, data transfer, deadline behavior and classification results. The PC simulator remains a separate validation tool. The 20 ms inference graph range is provisional and may need to expand for hardware measurements or synthetic outliers. No real-time deadline guarantee or measured WCET has been established.

**Conclusion:** the offline functional campaign reached 42/42 passed cases after corrective actions. Final visual regression, repository commit and physical-target validation remain open.
