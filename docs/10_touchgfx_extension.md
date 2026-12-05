# AcousticSense RT - TouchGFX Extension

## Objective

Develop an interactive human-machine interface
for embedded acoustic AI monitoring and real-time
performance evaluation.

## Platform

- TouchGFX Designer
- TouchGFX PC Simulator
- C++
- Model-View-Presenter architecture
- Target resolution: 800 x 480

## System Integration

The STM32F407 executes neural network inference,
FreeRTOS scheduling and performance measurements.

The PC executes the TouchGFX graphical interface
and custom serial communication backend.

No physical display or additional microcontroller
is required for the initial prototype.

## Functional Requirements

### Overview

- Normal or anomalous machine condition
- Anomaly score
- Active model representation
- Inference response time
- CPU utilization
- Deadline status

### Control

- Start and stop benchmark campaigns
- Configure workload intensity
- Configure inference repetitions
- Configure deadlines
- Display acknowledged settings and run IDs

### AI Models

- FP32 and INT8 comparison
- Classification metrics
- Flash and RAM consumption

### Benchmark

- Response-time history
- Mean and maximum observed latency
- Timing variability
- Deadline miss ratio

## Implementation Priorities

1. TouchGFX simulator initialization.
2. Overview and Control screens.
3. Mock telemetry backend.
4. Custom serial parser.
5. STM32 telemetry integration.
6. Live command handling.
7. Integration and validation.
8. Additional visualization screens if time permits.

## Communication

See:

hmi/protocol/protocol_v1.md

## Validation

- Verify displayed values against telemetry.
- Keep serial reads outside the GUI thread.
- Verify command acknowledgments.
- Detect malformed messages and sequence gaps.
- Handle disconnect and reconnect conditions.
- Distinguish simulated from measured data.
- Compare timing with telemetry enabled and disabled.

## Research Extension

H0: Telemetry disabled.
H1: Telemetry enabled with serial logging.
H2: Telemetry enabled with TouchGFX.

The objective is to evaluate the timing overhead
introduced by communication and monitoring.

## Limitations

The interface runs on the PC simulator.

On-target graphics performance is not evaluated.

Actual STM32 access and a working serial connection
are required for live integration.

## Status

Architecture: Defined.
Protocol: Defined.
Graphical implementation: Pending.
Serial integration: Pending.
Validation: Pending.
