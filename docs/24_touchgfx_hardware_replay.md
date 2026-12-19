# AcousticSense RT — Step 10B: hardware telemetry replay

## Scope
The original TouchGFX simulator, active STM32 firmware, and the 24-run benchmark campaign stay untouched.
A separate TouchGFX project is created under `workspace/hmi_replay/AcousticSense_RT_HMI`.
This demonstrates recorded on-device inference, NOT continuous live telemetry or remote target control.
The replay advances at one sample per simulated second; displayed inference/response times are the captured MCU measurements, not the replay duration.

## Installation (Windows PowerShell at repository root)
Extract this package into the repository root. Close open simulator windows.

```powershell
cd "$HOME\Documents\TinyML-STM32F4"
$py = ".\.venv\Scripts\python.exe"
& $py tools\install_hmi_hardware_replay.py --self-test
& $py tools\install_hmi_hardware_replay.py --capture .\workspace\live_demo\20261219-021154\capture_replay.bin
```

The script validates the complete capture's 25648-byte layout, exact run metadata (50% load, 25 MHz, 1000 ms period, 100 ms deadline, 50 records completed), ordered INT8 hardware results, and no dropped telemetry. The original binary is not modified. Replay configuration is fixed. Missing CPU load is displayed as -- and omitted from CPU history; its horizontal axis is available-sample index, not original sample index. No value is invented. Anomaly labels and scores are decoded independently.

Open the cloned .touchgfx project (do not open the source HMI):

```powershell
Get-ChildItem .\workspace\hmi_replay\AcousticSense_RT_HMI -Filter *.touchgfx | Select-Object FullName
```

Open that file in TouchGFX Designer. Generate Code and Run Simulator. The installer refuses to overwrite a previous replay copy. To create another copy, pass a different `--output` outside the original HMI path.

## Verification checklist
- Four screens have HW REPLAY mode label.
- Control shows 50% load, 100 ms deadline, 50 samples, INT8; configuration controls are locked.
- Start Replay displays sample 1, then progresses to sample 50.
- Sample 1 CPU load is unavailable (if missing in capture).
- Overview and Real-Time screens display the same hardware model/score/results and timing; inference graph accommodates the actual timing.
- STOP and RESET affect playback only; no commands reach STM32.
- Completion: 50/50 samples, 100%, zero deadline misses for this capture.
- The replay evidence folder contains exact frame text and the input capture SHA-256.
- Original HMI, validated benchmark paths and firmware are not edited.

## Evidence limitations
Offline parser self-tests use generated synthetic test data only and are not hardware measurements.
The C++ replay engine and model were tested with synthetic fixtures on the packaging host.
The full Windows TouchGFX simulator build and visual checks must be performed by the user. This replay does not add a continuous UART/SWD channel, and is not the benchmark H2 experiment. No physical LCD is needed.
