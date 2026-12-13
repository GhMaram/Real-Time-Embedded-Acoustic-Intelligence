# AcousticSense RT — Step 11A: offline integration and hardware handoff

## Scope

This stage integrates the **evidence and data interfaces** from the DSP pipeline, FP32/INT8 artifacts, RTOS firmware, benchmark collector/analyzer and PC simulator. It does not establish that the real network executes on STM32 or that the HMI can receive live serial telemetry. It neither modifies the firmware nor replaces the existing HMI simulation engine.

## Windows execution

Merge `tools` and `docs` into the repository. From PowerShell:

```powershell
cd "$HOME\Documents\TinyML-STM32F4"
.\.venv\Scripts\python.exe tools\integrate_offline.py --self-test
.\.venv\Scripts\python.exe tools\integrate_offline.py
```

NumPy is required (already used by feature extraction). Expect `Integration self-tests: 9/9 PASS (synthetic only)`, then `Offline integration audit: 7/7 | Replay: PASS | PC prediction: NOT_REQUESTED`. The audit checks current source and ELF fingerprints against Step 8A evidence, the 15 synthetic regression tests and their script/plan/palette hashes, the latest mock analysis and original captured files, TFLite file identifiers and hashes, the HMI source and user-reported test record, and the benchmark plan and palette. The model file identifier is not a validation of operators or accuracy. The HMI documentation is checked, not its tests rerun. If a check fails, inspect its printed detail; for changed RTOS/benchmark evidence rerun the appropriate Step 8A/9A validators in the same checkout. Do not edit the evidence JSON to make it pass.

## Frozen input corpus

Use `dataset/processed/test_features.npz` from the existing feature extraction script, the recording manifest `fan_manifest.csv`, and `normalization.npz`. Select a deterministic balanced timing subset: 25 normal, 25 anomalous windows, one window per distinct held-out machine-06 recording. Fixed NumPy seed 20261214. This does not reproduce the natural class prevalence or represent a full held-out evaluation. The original test features are already normalized using training statistics; do not normalize twice. The script checks manifest membership and labels, finite float32 data, dimensions, unique selected tensors and scaler dimensions. It does not independently re-extract audio or prove that the original scaler was fitted correctly.

The directory `dataset/processed/benchmark_replay/` is local only:

- `features_fp32.bin`: 50 × 61 × 32 little-endian float32 values, sample/frame/band order, 390,400 bytes (381.25 KiB); each sample is 7,808 bytes.
- `feature_manifest.json`: frozen ordering, labels, original recording/window indices, SHA-256 of every tensor, source files and plan; `sample_index` 0–49 corresponds to telemetry sequence 1–50.

Re-running with unchanged data must preserve the same manifest and bytes. A changed source or plan requires an explicit new `--replay-out` directory, not overwriting the prior corpus. Keep the dataset-derived binary and detailed sample manifest local unless dataset redistribution terms have been reviewed. Commit only the integration evidence containing fingerprints and counts, not binary features or recording names.

## Optional PC reference inference (real model files, not MCU)

```powershell
.\.venv\Scripts\python.exe tools\integrate_offline.py --predict
```

Requires a working local LiteRT/TFLite interpreter (ai_edge_litert, tflite_runtime or tensorflow.lite). If none is installed in this environment, use the existing model-training environment or postpone this option; do not reinstall Python or change the successful firmware. The default audit does not require an interpreter. The optional execution checks model I/O shape [1,61,32] -> [1,2] and FP32/INT8 data types, invokes both models on the same 50 features, and exports `features_int8.bin` (97,600 bytes / 95.31 KiB) using input quantization metadata, `pc_reference_predictions.csv` and `pc_reference_summary.json`. Rounding is nearest with ties-to-even and saturation. Check compatibility with the generated STM32 AI code and output class mapping before using reference predictions. Scores use output index 1 for anomaly as defined in the DSP class mapping; argmax agreement is not the separately calibrated anomaly decision or full-test accuracy. No PC latency is collected or presented as MCU latency. No interpreter or actual trained model was available to execute this optional path in the package author's environment.

## Hardware handoff checklist (pending)

1. Confirm the STM32F407 board and working ST-LINK; check actual serial interface/wiring before enabling UART. Preserve the baseline mock build. Check startup clock and DWT/TIM2 on physical hardware.
2. Confirm both generated AI Studio C packages, actual input/output types, dimensions, quantization conventions, activation buffers and license. Use the same compiler options and clock for comparable builds. Do not assume the PC model's quantization metadata equals the deployed generated model without verification.
3. Integrate the precomputed feature corpus into the appropriate Flash section or a deterministic host replay mechanism. Do not copy all 50 FP32 features into SRAM. The 381.25 KiB FP32 corpus and 95.31 KiB INT8 corpus should be kept in separate firmware builds if embedded; check full linker map and actual memory addresses before flashing. Stream/copy only one window into the input buffer as required. The 1 MiB Flash capacity alone does not establish the final link fits. Generated activation memory and stacks must be checked separately.
4. Replace mock inference with the actual AI backend and set the mock flag false only after real model execution is wired. Test numerical agreement against PC reference output where available. Keep validation thresholds and tolerances documented. The demo `osDelay(5)` is not real inference compute.
5. Implement UART NDJSON transport and experiment control or rebuild per condition as needed. The current ReplayTask runs once per startup. HMI is still a simulation; do not claim live controls before integration. Test no-loss serial collection at 115200 if the chosen physical link supports it.
6. Record for every run: campaign ID, board ID, firmware ELF SHA-256, source commit, model SHA-256, feature manifest SHA-256, replay binary SHA-256, actual clock, compiler options, workload, period, deadline, sample count, telemetry mode, reset conditions and any errors. Retain original serial logs. Use existing `collect_benchmark.py` and `analyze_benchmark.py` with `--source hardware` only after authenticating the run. Match feature input order and firmware configuration. Missing/dropped jobs are a campaign failure to investigate, not evidence of zero deadline misses.
7. Run the 30 planned H1 benchmark runs; H0/H2 overhead studies are additional. Physical HMI integration, on-target timing, numerical parity and final scientific conclusions remain pending.

## Evidence and Git

`results/integration/offline_integration.json` summarizes the seven audit groups, replay fingerprint and optional PC inference result. Only stage this evidence and the new script/documentation. Keep `dataset/processed` local; do not force-add replay binaries. Review the staged files. This document and the output JSON provide offline handoff evidence for the scientific report, not proof of end-to-end target execution.

```powershell
git add tools/integrate_offline.py docs/22_offline_integration.md results/integration/offline_integration.json
git --no-pager diff --cached --stat
git commit -m "Complete Step 11A: offline integration audit and reproducible replay corpus"
git push origin main
```
