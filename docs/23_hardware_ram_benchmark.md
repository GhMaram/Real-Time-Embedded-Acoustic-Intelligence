# Step 9B — RTOS hardware benchmark (H3)

H3 is a new capture condition: firmware formats and stores each NDJSON message in RAM; a debugger reads the capture only after the run. This is not H1 serial or H2 live HMI; bare-metal, UART and HMI-overhead benchmarks remain pending. The original 30-run plan and mock data remain untouched. The separate H3 plan contains 24 RTOS runs (2 models, 4 configured workloads, 3 repetitions, 50 ordered frozen features each). Keep 25 MHz, 1 s period, 100 ms deadline, unchanged compiler settings, diagnostic argmax. Inference elapsed includes input copying, model run, output handling and preemption. RAM logger runs after timing measurement but may contribute to system load. CPU utilization is a runtime-statistics estimate; configured interference is not measured CPU utilization. Deadline misses are results, not collection failures. No claims of WCET.

## Setup and first capture
From repository root, in PowerShell:
```
$py = '.\.venv\Scripts\python.exe'
$project = "$HOME\STM32CubeIDE\workspace_1.18.1\TinyML_F407_RTOS"
& $py tools\benchmark_ram.py --self-test
& $py tools\benchmark_ram.py --prepare --project $project
```
Terminate any previous debug session before changing files. Refresh, clean, build in CubeIDE. Save build output. The patch is applied only to the active project's acoustic_app.c and a backup is saved outside the compiled tree. The target adds a 25,648-byte RAM capture buffer. Verify actual linked RAM usage. No `.ioc` change.

Start Debug As STM32 C/C++ Application. At the initial main breakpoint (C runtime has initialized globals, scheduler not started), select Debugger Console, enter `set variable ac_bench_requested_workload = 25`, then `p ac_bench_requested_workload`. Close Live Expressions or disable automatic refresh before F8. No stepping/breakpoints/polling during the measurement. Run uninterrupted for at least 60 seconds, then Suspend, not Terminate. In Debugger Console enter:
```
p ac_bench_capture.meta
```
For load 25 expected `{1094926905,50,25,25000000,1000,100,50,1,50,0,0,50}` (magic may be displayed in hex; actual 0x41434239). Then dump the structure (use a forward-slash absolute path, no spaces):
```
dump binary memory C:/Users/ghmar/Documents/TinyML-STM32F4/workspace/ram_capture.bin &ac_bench_capture ((char*)&ac_bench_capture+sizeof(ac_bench_capture))
```
In PowerShell, with the same project/py variables:
```
& $py tools\benchmark_ram.py --capture .\workspace\ram_capture.bin --run RTOS-FP32-L25-R01 --project $project
```
Check 50/50 accepted, actual valid count and deadline misses. This copies the dump into a unique run folder; don't overwrite existing accepted captures. If a capture fails, retain its evidence separately before repeating. Ensure the firmware currently flashed is exactly the ELF hashed during import. Don't rebuild between repetitions of a model. The script cannot prove debugger polling was disabled or identify a stale dump with identical conditions; use a fresh dump each run. Preserve screenshots, but don't substitute them for sample-level data.

## Campaign
FP32 first, then INT8, workloads 0,25,50,75. For each repetition R01,R02,R03, restart debug session (main breakpoint) and set `ac_bench_requested_workload` to the desired load before resume. Use identifiers `RTOS-FP32-L00-R01`, `RTOS-FP32-L25-R01`, `RTOS-FP32-L50-R01`, `RTOS-FP32-L75-R01`, and corresponding R02/R03; INT8 IDs replace FP32 with INT8. Each run must be separately dumped and imported before reusing ram_capture.bin. Only repeat a run if evidence was preserved and failed capture removed from the active campaign. The logger checks count, final completed state, actual configured workload, clock, period, deadline, dropped counters, sequence and model.

After FP32 runs and import, terminate debugging. Restore the verified INT8 backup, preserving the logger:
```
& $py tools\benchmark_ram.py --switch-int8 "$HOME\Documents\TinyML-STM32F4\workspace\int8_hardware_backups\20261215_025019_922670" --project $project
```
Refresh, clean, build once, then repeat all INT8 runs. FP32 source and build files are backed up. The switch operation is local and does not update GitHub.

## Analysis
```
& $py tools\benchmark_ram.py --analyze
```
Outputs under results/benchmarks_ram/analysis with existing analyzer and research palette. Partial campaigns are labelled through coverage; matched model comparison requires all three repetitions. Preserve provenance and build evidence locally. Do not publish dataset-derived replay arrays, raw memory dumps, or ST runtime binaries without checking license and repository policy. Stage only reviewed analysis summaries/figures, plan, script and documentation. Synchronize active source modifications to repository copy intentionally, not by deleting the active project.

The Python self-test is synthetic. Actual compilation, GDB dump and hardware timing are not tested in the assistant environment. If the logger cannot find its anchors, or the target build fails, stop and inspect the exact error instead of changing unrelated firmware.
