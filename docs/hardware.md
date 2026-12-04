# Timing- and Resource-Aware TinyML on STM32F4

## Project Information

- Start date: 04/12/2026
- Deadline: 31/12/2026

## Hardware Identification

- Development board: To be confirmed
- Manufacturer: STMicroelectronics
- Microcontroller: STM32F407VGT6

## Hardware Specifications

| Parameter | Specification |
|---|---|
| CPU | ARM Cortex-M4 |
| Architecture | 32-bit |
| Maximum frequency | 168 MHz |
| Flash memory | 1024 KB |
| SRAM1 | 112 KB |
| SRAM2 | 16 KB |
| CCM RAM | 64 KB |
| Total main RAM | 192 KB |
| Backup SRAM | 4 KB |
| FPU | Single precision |
| DSP instructions | Supported |

## Hardware Constraints

- Limited Flash and RAM resources.
- CCM RAM is not accessible by DMA.
- AI inference shares CPU resources with FreeRTOS tasks.
- Model size must respect available memory.
- CPU frequency must remain identical during comparisons.

## Project Objective

Evaluate the impact of FP32 and INT8 neural network
representations on accuracy, memory consumption,
inference latency and real-time performance
under FreeRTOS workloads.

## References

- Official STM32F407VG product documentation.
- STM32F407 datasheet (DS8626).

## Hardware Interfaces

| Interface | Project purpose |
|---|---|
| ST-LINK / SWD | Programming and debugging |
| UART or USB | Exporting experimental results |
| DWT CYCCNT | High-resolution cycle measurement |
| SysTick | RTOS time base |
| Hardware timers | Periodic events and timing |
| NVIC | Interrupt management |
| GPIO | Visual indicators and timing verification |

## Hardware Configuration Plan

- Target CPU frequency: 168 MHz
- Programming interface: SWD
- Debugger: To be confirmed
- Communication interface: To be confirmed
- Timing measurement: DWT cycle counter
- External sensors: Not required for the core project
- Input data: Recorded sensor dataset

## Timing Measurement

CPU cycles = End cycle count - Start cycle count

Latency (s) = CPU cycles / CPU frequency (Hz)

Latency (ms) = CPU cycles / CPU frequency (Hz) * 1000

UART printing must remain outside the measured
inference section to avoid disturbing timing results.

## Hardware Verification

- Development board reference:
- ST-LINK detected by Windows:
- COM port detected:
- Connection to target MCU: Not tested yet