# AcousticSense RT - Protocol V1

## Transport

Newline-delimited JSON over UART or USB CDC.

Initial UART configuration, if applicable:
115200 baud, 8 data bits, no parity, 1 stop bit.

Maximum JSON frame length: 512 bytes.

## Message Types

STM32 to PC:

- hello
- result
- summary
- ack
- error

PC to STM32:

- start
- stop
- status

## Result Fields

v: Protocol version
type: Message type
run: Run identifier
seq: Sequence number
model: fp32 or int8
class: normal or anomaly
score: Anomaly model score
infer_us: Inference elapsed time in microseconds
response_us: Job response time in microseconds
deadline_us: Configured deadline in microseconds
miss: Deadline miss flag
dropped: Cumulative dropped telemetry count

## Start Command

Fields:

- v
- id
- cmd
- load_pct
- n
- deadline_ms

Valid workload values: 0, 25, 50, 75.

Reject malformed messages, unsupported settings
and start commands received during an active run.

Return an acknowledgment containing the command
identifier and the effective run configuration.

## Stop Command

Request termination of the current benchmark.

A stopped run must be marked as incomplete.

## HMI States

- Disconnected
- Idle
- Running
- Completed
- Stale
- Error

## Implementation Rules

Serial I/O runs outside the GUI thread.

Firmware telemetry must not block inference.

Full benchmark records are exported separately
from best-effort GUI telemetry.

The active model is determined by the loaded
firmware build.

All displayed values must distinguish simulated
data from actual hardware measurements.
