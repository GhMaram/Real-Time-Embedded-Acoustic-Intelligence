# AcousticSense RT — FreeRTOS offline implementation and validation

**Stage:** 8A | **Target:** STM32F407 | **Kernel:** FreeRTOS / CMSIS-RTOS2

## Scope and evidence

This phase develops the RTOS application using a deterministic mock inference backend. Compilation of Step 8A.6 was reported successful (0 errors, 0 warnings). A clean build and the offline checks are to be recorded in `results/rtos/offline_validation.json`. The script checks source wiring and ARM ELF metadata, not scheduler execution. No physical-board results are claimed.

## Architecture

```mermaid
flowchart TD
    W[WorkloadTask: periodic busy wait] -. CPU interference .-> I[InferenceTask]
    R[ReplayTask] --> Q[Job queue: 4 entries]
    Q --> I
    I --> T[Telemetry queue: 8 entries]
    T --> C[CommTask: NDJSON]
    C --> D[Debugger buffer; UART pending]
    R -.-> E[Experiment manager]
    I -.-> E
    C -.-> E
```

| Task | CMSIS priority | Configured stack |
|---|---:|---:|
| Workload | 40 | 1024 B |
| Replay | 32 | 1024 B |
| Inference | 24 | 4096 B |
| Comm | 16 | 3072 B |

Default experiment: 50 release attempts, 1000 ms period, 100 ms deadline, 25% target workload. Workload period: 10 ms; configurable levels 0/25/50/75%. Current system clock: 25 MHz. DWT provides elapsed-cycle timing; TIM2 supplies FreeRTOS runtime statistics at a configured 100 kHz. CPU utilization is an estimate of non-idle task time, not a direct measurement of injected workload. Interrupt time can be attributed to the interrupted task. The first CPU sample establishes a baseline.

## Timing methodology

Inference elapsed time is finish minus start; response time is finish minus actual job-release timestamp. Both include preemption and interruptions. The deadline is missed if response exceeds the configured deadline (microsecond-resolution comparison). DWT subtraction assumes the elapsed interval is shorter than the counter wrap period. These are implementation definitions, not measured results. The mock backend uses a delay and cannot represent CNN compute time.

## Evidence to record

- Clean build console: `results/rtos/build_log.txt` (optional manual capture).
- Source/ELF checks: `results/rtos/offline_validation.json`.
- Record GNU `size` output from the clean build for text/data/bss. ELF file size on disk is not MCU Flash consumption. Selected ELF sections in the JSON are not a complete memory map.
- Build configuration: Debug, unless explicitly changed. Record compiler flags before comparing with baseline/AI builds.

## Hardware acceptance tests — pending

| ID | Test | Acceptance target | Status |
|---|---|---|---|
| HW01 | Startup and RTOS task creation | No fatal error; all tasks start | Pending |
| HW02 | Default mock experiment | 50 attempted, 50 accepted, 50 processed; completed | Pending |
| HW03 | Mock classification | 40 normal, 10 anomaly | Pending |
| HW04 | Queue and formatting | No unexpected drops; 50 valid NDJSON records | Pending |
| HW05 | Timing | DWT verified against independent timing reference | Pending |
| HW06 | Workload | Verify period and duty at all four levels | Pending |
| HW07 | CPU accounting | First sample invalid; subsequent values plausible, 0–100% | Pending |
| HW08 | Deadline detection | Test both met and missed deadlines | Pending |
| HW09 | Memory | Record stack high-water marks, heap and linker map | Pending |
| HW10 | Real backend | Deploy FP32 and INT8; compare predictions with reference | Pending |
| HW11 | UART/HMI | Validate actual NDJSON transport and display | Pending |

## Known limitations

One automatic experiment per startup. External start/stop/reset commands and physical UART delivery are not connected. Actual CNN execution, target scheduling, timing accuracy, stack headroom and end-to-end HMI integration remain unverified. The mock backend must not be used to report AI inference latency or accuracy. No WCET guarantee is established. Any change in clock or optimization flags requires consistent benchmarking configuration.

## Next phase

Step 9A: prepare reproducible telemetry capture and benchmark analysis; then deploy and validate on the actual board (Steps 7, 8B, 9B, 10B and 11B).
