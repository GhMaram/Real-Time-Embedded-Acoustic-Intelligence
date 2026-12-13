# AcousticSense RT — Step 9A.1 and 9A.2

## Purpose
Freeze a proposed experiment matrix and prepare an NDJSON collector before physical STM32 validation. This package does not change the firmware.

## Files
- `config/benchmark_plan.json`: 30 planned runs (24 FreeRTOS, 6 bare-metal), 50 attempted jobs per run, 1,500 attempts in total. H1 telemetry mode is the primary plan; H0/H2 are separate future experiments.
- `config/research_palette.json`: 28 approved representative TouchGFX colors and semantic mapping for report/figures. These are the chosen screenshot-derived palette, not verified original Designer RGB values.
- `tools/collect_benchmark.py`: standard-library file replay, demo generation, input validation, CSV export, optional serial acquisition (requires pyserial).

## Laptop-only acceptance
From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe tools\collect_benchmark.py --self-test
.\.venv\Scripts\python.exe tools\collect_benchmark.py --demo
```

Expected: 8/8 synthetic collector checks pass, then 50/50 records accepted, zero rejected or missing, evidence source MOCK. The demo is synthetic and not obtained from STM32, real audio or the HMI simulator. It cannot support model-accuracy or hardware-performance claims.

Every capture creates a separate non-overwriting directory under `results/benchmarks/mock/` or `results/benchmarks/hardware/` with:
- `raw.ndjson`: original received bytes, including rejected frames.
- `telemetry.csv`: accepted records, including external campaign run ID and evidence source.
- `summary.json`: selected plan, record counts, missing sequences, validation errors and collection status.

`collection_pass` means the expected records were received in order and validated with no reported telemetry drops; it does not mean all inference attempts were successful or met their deadlines. Last reported dropped telemetry can omit failures after the last successful message. The source labels and selected workload/clock are operator/plan metadata, not independently measured or authenticated by the collector.

## Later: hardware capture
Only after UART and the real model are integrated and verified. Select the matching run ID from the plan and configure the firmware with the corresponding model, workload, deadline, sample order and clock. The current firmware auto-starts one mock run with internal ID R01; the collector uses an external campaign ID to distinguish repetitions. It does not send START/STOP/configuration commands. Capture from a serial port before triggering/resetting the target. Example (replace COM5 with the actual port):

```powershell
.\.venv\Scripts\python.exe -m pip install pyserial
.\.venv\Scripts\python.exe tools\collect_benchmark.py --port COM5 --run RTOS-INT8-L25-R01 --source hardware --seconds 65
```

For an existing NDJSON file:

```powershell
.\.venv\Scripts\python.exe tools\collect_benchmark.py --input path\to\capture.ndjson --run RTOS-INT8-L25-R01 --source hardware
```

Use `--source mock` for actual mock-backend captures. The collector rejects any record whose mock flag disagrees with the selected source. It cannot independently prove that a record came from hardware. Record firmware commit, model hash, feature manifest hash, actual clock and build settings separately before the hardware campaign. Both firmware variants must emit the v1 result schema; the bare-metal backend and physical serial link have not yet been integrated. H0 requires post-run export and cannot be captured through live telemetry in this implementation. Freeze identical ordered held-out features before collecting scientific results. No timing measurements are produced by the demo or by the run plan.

## Next
Step 9A.3: statistics using accepted CSV rows and run-quality metadata. Do not mix mock and hardware evidence. Step 9A.4: publication-ready figures using `research_palette.json`.
