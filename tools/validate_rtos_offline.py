"""Step 8A offline evidence collector. Run from repository root with Python 3."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'firmware_rtos' / 'TinyML_F407_RTOS'
OUT = ROOT / 'results' / 'rtos' / 'offline_validation.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=P)
    args = parser.parse_args()
    p = args.project.resolve()
    checks = []
    hashes = {}
    def check(name, ok, detail=''):
        checks.append({'check':name, 'passed':bool(ok), 'detail':str(detail)})
        print(f"{'PASS' if ok else 'FAIL'} | {name} | {detail}")
    def read(rel):
        f = p / rel
        if not f.is_file(): return ''
        data = f.read_bytes()
        hashes[rel] = hashlib.sha256(data).hexdigest()
        s = data.decode('utf-8', errors='replace')
        return re.sub(r'/\*.*?\*/|//[^\n]*', '', s, flags=re.S)
    def has(s, *patterns):
        return all(re.search(x,s,re.S) is not None for x in patterns)
    for n in ('app','experiment','inference','telemetry','timing','workload'):
        check(f'{n}: source and header', (p/f'Core/Src/acoustic_{n}.c').is_file() and (p/f'Core/Inc/acoustic_{n}.h').is_file())
        read(f'Core/Src/acoustic_{n}.c'); read(f'Core/Inc/acoustic_{n}.h')
    types = read('Core/Inc/acoustic_types.h')
    check('Shared data types', has(types,r'\bInferenceJob_t\b',r'\bTelemetry_t\b',r'\bExperimentStats_t\b',r'\binference_is_mock\b',r'\bdropped_telemetry\b'))
    app = read('Core/Src/acoustic_app.c')
    main_c = read('Core/Src/main.c')
    freertos = read('Core/Src/freertos.c')
    config = read('Core/Inc/FreeRTOSConfig.h')
    timing = read('Core/Src/acoustic_timing.c')
    workload = read('Core/Src/acoustic_workload.c')
    experiment = read('Core/Src/acoustic_experiment.c')
    telem = read('Core/Src/acoustic_telemetry.c')
    infer = read('Core/Src/acoustic_inference.c')
    all_task_code = main_c+'\n'+freertos
    check('Task entry point wiring',has(all_task_code,*[r'\b'+n+r'\s*\(' for n in ('AcousticApp_RunReplay','AcousticApp_RunInference','AcousticApp_RunComm','AcousticWorkload_Run')]))
    check('DWT initialization and scheduler calls',has(all_task_code,r'AcousticWorkload_Init\s*\(') and has(main_c,r'osKernelStart\s*\('), 'Presence only; verify startup order on target')
    check('Two queue creation calls',len(re.findall(r'\bosMessageQueueNew\s*\(',app))==2)
    check('Queue put/get and blocking reception',has(app,r'osMessageQueuePut\s*\(',r'osMessageQueueGet\s*\(',r'osWaitForever'))
    check('Experiment integration',has(app,*[r'\b'+n+r'\s*\(' for n in ('AcousticExperiment_Begin','AcousticExperiment_RecordRelease','AcousticExperiment_RecordResult','AcousticExperiment_CloseReleases','AcousticExperiment_GetSnapshot')]))
    check('Critical section calls present',has(experiment,r'taskENTER_CRITICAL\s*\(',r'taskEXIT_CRITICAL\s*\('))
    check('DWT timestamps and CPU reporting wired',has(app,r'release_cycles\s*=\s*AcousticTiming_Now\s*\(',r'AcousticTiming_ElapsedUs\s*\(\s*start_cycles',r'AcousticTiming_ElapsedUs\s*\(\s*job\.release_cycles',r'AcousticTiming_CpuLoad\s*\(') and 'AcousticApp_TicksToUs' not in app)
    check('Deadline comparison present',has(app,r'response_us\s*>\s*result\.deadline_us'))
    check('Runtime stats configuration',has(config,r'#\s*define\s+configGENERATE_RUN_TIME_STATS\s+1\b',r'portCONFIGURE_TIMER_FOR_RUN_TIME_STATS',r'portGET_RUN_TIME_COUNTER_VALUE'))
    check('Runtime counter and idle accounting',has(timing,r'TIM2\s*->\s*CNT',r'ulTaskGetIdleRunTimeCounter\s*\('))
    check('Periodic workload and cycle counter',has(workload,r'DWT\s*->\s*CYCCNT',r'osDelayUntil\s*\(',r'workload_pct'))
    check('NDJSON serializer and mock flag',has(telem,r'\bsnprintf\s*\(',r'inference_is_mock',r'\\n') and has(app,r'AcousticTelemetry_Format\s*\('))
    check('Mock inference identified',has(read('Core/Inc/acoustic_inference.h'),r'#\s*define\s+AC_INFERENCE_IS_MOCK\s+1U?\b') and has(infer,r'AcousticInference_Run\s*\('))
    elf = p/'Debug/TinyML_F407_RTOS.elf'
    elf_info = {'path':str(elf.relative_to(p)), 'size_on_disk_bytes':None}
    valid = False
    if elf.is_file():
        b=elf.read_bytes()
        valid = len(b)>=52 and b[:4]==b'\x7fELF' and b[4:6]==b'\x01\x01' and struct.unpack_from('<H',b,18)[0]==40
        elf_info.update(size_on_disk_bytes=len(b),sha256=hashlib.sha256(b).hexdigest(), modification_time_utc=datetime.fromtimestamp(elf.stat().st_mtime,timezone.utc).isoformat())
        if valid:
            # Section sizes: not equivalent to the on-disk ELF file size.
            try:
                shoff=struct.unpack_from('<I',b,32)[0]; shentsize,shnum,shstr=struct.unpack_from('<HHH',b,46)
                if shentsize<40 or shstr>=shnum: raise ValueError('invalid section table')
                sections=[struct.unpack_from('<10I',b,shoff+i*shentsize) for i in range(shnum)]
                st=sections[shstr]; names=b[st[4]:st[4]+st[5]]
                sizes={}
                for s in sections:
                    n=names[s[0]:].split(b'\0',1)[0].decode('ascii',errors='replace')
                    if n in ('.text','.data','.bss','.rodata','._user_heap_stack'):
                        sizes[n]=s[5]
                elf_info['selected_section_bytes']=sizes
            except (struct.error,ValueError,IndexError): pass
    check('Debug ARM ELF exists',valid,elf_info['path'])
    result={'scope':'Offline source-presence / wiring checks and ARM ELF inspection; not runtime or hardware tests', 'generated_utc':datetime.now(timezone.utc).isoformat(), 'checks':checks, 'passed':sum(x['passed'] for x in checks),'total':len(checks),'elf':elf_info,'source_sha256':hashes,'hardware_validation':'PENDING','actual_cnn_execution':'PENDING','uart_delivery':'PENDING'}
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(f"\nOffline checks: {result['passed']}/{result['total']}")
    print('ELF selected section sizes:',elf_info.get('selected_section_bytes','unavailable'))
    print('Evidence:',OUT)
    print('Hardware/runtime validation: PENDING')
    return int(result['passed']!=result['total'])

if __name__=='__main__': raise SystemExit(main())
