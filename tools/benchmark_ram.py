"""Step 9B: post-run ST-LINK/GDB RAM capture, separate from original serial plan."""
import argparse, hashlib, json, shutil, struct, tempfile, time
from pathlib import Path
import collect_benchmark as collector
ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'config/benchmark_plan_ram.json'
BASE=ROOT/'results/benchmarks_ram'
MAGIC=0x41434239
N=50; WIDTH=512; META=12
MARK='/* AC_BENCH_RAM_V1 */'
DECL='''/* AC_BENCH_RAM_V1 */
#include <string.h>
extern uint32_t SystemCoreClock;
volatile uint32_t ac_bench_requested_workload = 25U;
/* meta: magic,count,load,clock,period,deadline,planned,completed,
 * processed,dropped_jobs,dropped_telemetry,last_sequence */
volatile struct {
    uint32_t meta[12];
    char frames[50][512];
} ac_bench_capture;
_Static_assert(sizeof(ac_bench_capture)==25648U, "RAM capture layout");
_Static_assert(AC_TELEMETRY_BUFFER_SIZE<=512U, "Frame too large");
'''
START='''    const uint32_t run_id = 1U;'''
STARTNEW='''    const uint32_t run_id = 1U;
    ac_bench_capture.meta[0] = 0x41434239U;
    ac_bench_capture.meta[1] = 0U;
    ac_bench_capture.meta[2] = config.workload_pct;
    ac_bench_capture.meta[3] = SystemCoreClock;
    ac_bench_capture.meta[4] = config.period_ms;
    ac_bench_capture.meta[5] = config.deadline_ms;
    ac_bench_capture.meta[6] = config.sample_count;
    if ((config.sample_count != 50U) ||
        ((ac_bench_requested_workload != 0U) &&
         (ac_bench_requested_workload != 25U) &&
         (ac_bench_requested_workload != 50U) &&
         (ac_bench_requested_workload != 75U))) {
        AcousticExperiment_Fail(); return;
    }'''
STORE='''        comm_formatted++;'''
STORENEW='''        comm_formatted++;
        /* Store exactly the existing formatted message after timing is recorded.
         * Single writer; debugger reads only after completion and suspension. */
        uint32_t bi = ac_bench_capture.meta[1];
        if (bi < 50U) {
            const char *end = memchr(message, '\\0', sizeof(message));
            if (end != NULL) {
                size_t len = (size_t)(end - message);
                for (size_t j=0U; j<=len; ++j)
                    ac_bench_capture.frames[bi][j] = message[j];
                ac_bench_capture.meta[7] = (snapshot.state == AC_STATE_COMPLETED);
                ac_bench_capture.meta[8] = snapshot.stats.processed_jobs;
                ac_bench_capture.meta[9] = snapshot.stats.dropped_jobs;
                ac_bench_capture.meta[10] = snapshot.stats.dropped_telemetry;
                ac_bench_capture.meta[11] = result.sequence;
                ac_bench_capture.meta[1] = bi + 1U;
            }
        }'''
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def replace(s,a,b):
    require(s.count(a)==1,'Unexpected source: expected exactly one '+a)
    return s.replace(a,b,1)
def patch(s):
    if MARK in s: return s
    s=replace(s,'#include "acoustic_timing.h"','#include "acoustic_timing.h"\n'+DECL)
    s=replace(s,'.workload_pct = AC_DEFAULT_WORKLOAD_PCT','.workload_pct = (uint8_t)ac_bench_requested_workload')
    s=replace(s,START,STARTNEW)
    return replace(s,STORE,STORENEW)
def loadplan(): return json.loads(PLAN.read_text(encoding='utf-8'))
def run_for(rid):
    collector.PLAN=PLAN
    return collector.get_run(rid)
def decode(raw,run):
    require(len(raw)==META*4+N*WIDTH,'Wrong dump size: expected 25648 bytes')
    m=struct.unpack_from('<12I',raw)
    expected=(MAGIC,50,run['workload_pct'],run['clock_hz'],run['period_ms'],run['deadline_ms'],50,1,50,0,0,50)
    require(m==expected,f'Capture incomplete or condition mismatch: got {m}; expected {expected}')
    lines=[]
    for i in range(N):
        slot=raw[META*4+i*WIDTH:META*4+(i+1)*WIDTH]
        require(b'\0' in slot,'Missing frame terminator')
        line=slot.split(b'\0',1)[0]
        if not line.endswith(b'\n'): line+=b'\n'
        rec=collector.validate(json.loads(line),run,'hardware')
        require(rec['seq']==i+1 and rec['sample_index']==i,'Wrong sample order')
        lines.append(line)
    return lines,m

def prepare(project):
    f=project/'Core/Src/acoustic_app.c'; old=f.read_text(encoding='utf-8-sig'); new=patch(old)
    if old==new: print('RAM logger already installed');return
    b=ROOT/'workspace/ram_benchmark_backups'/time.strftime('%Y%m%d-%H%M%S');b.mkdir(parents=True,exist_ok=False)
    shutil.copy2(f,b/f.name); f.write_text(new,encoding='utf-8');print('RAM logger installed | backup:',b)

def switch(project,backup):
    inc=['network.h','network_data.h','network_details.h','acoustic_inference.h']
    src=['network.c','network_data.c','acoustic_inference.c','acoustic_replay_int8.c']
    require('"fp32_cnn_v1"' in (project/'Core/Inc/network.h').read_text(),'Active model must be FP32')
    require('"int8_cnn_v1"' in (backup/'Core/Inc/network.h').read_text(),'Backup must contain INT8')
    require(MARK in (project/'Core/Src/acoustic_app.c').read_text(),'Install RAM logger first')
    for folder,names in [('Inc',inc),('Src',src)]:
        for n in names: require((backup/'Core'/folder/n).is_file(),'Backup missing '+n)
    require((backup/'AI_Runtime/Lib/NetworkRuntime1210_CM4_GCC.a').is_file(),'Backup runtime missing')
    old=ROOT/'workspace/fp32_hardware_backups'/time.strftime('%Y%m%d-%H%M%S');old.mkdir(parents=True,exist_ok=False)
    for n in ('Core','AI_Runtime'):shutil.copytree(project/n,old/n)
    for f in (project/'Debug').glob('*'):
        if f.is_file() and f.suffix in ('.elf','.map','.list','.hex','.bin'):shutil.copy2(f,old/f.name)
    for folder,names in [('Inc',inc),('Src',src)]:
        for n in names:shutil.copy2(backup/'Core'/folder/n,project/'Core'/folder/n)
    shutil.copytree(backup/'AI_Runtime',project/'AI_Runtime',dirs_exist_ok=True)
    (project/'Core/Src/acoustic_replay_fp32.c').unlink()
    print('INT8 restored; RAM logger preserved. FP32 backup:',old)

def capture(project,rawpath,rid):
    run=run_for(rid);raw=rawpath.read_bytes();lines,m=decode(raw,run)
    h=project/'Core/Inc/network.h'; app=project/'Core/Src/acoustic_app.c'; elf=project/'Debug/TinyML_F407_RTOS.elf'; mp=elf.with_suffix('.map')
    require('"'+run['model']+'_cnn_v1"' in h.read_text(),'Active header does not match captured model')
    require(MARK in app.read_text(),'Active RAM capture source missing')
    replay=ROOT/'dataset/processed/benchmark_replay'; manifest=replay/'feature_manifest.json'; fp=replay/'features_fp32.bin'; manifest_data=json.loads(manifest.read_text(encoding='utf-8-sig'))
    require(sha(fp)==manifest_data['binary_sha256'],'Frozen FP32 replay hash mismatch')
    model_data=project/'Core/Src'/('acoustic_replay_'+run['model']+'.c')
    paths={'elf':elf,'map':mp,'network_header':h,'network_source':project/'Core/Src/network.c','network_data':project/'Core/Src/network_data.c','runtime':project/'AI_Runtime/Lib/NetworkRuntime1210_CM4_GCC.a','inference':project/'Core/Src/acoustic_inference.c','app':app,'replay_source':model_data,'feature_manifest':manifest,'fp32_corpus':fp}
    hashes={k:sha(v) for k,v in paths.items()}
    out=BASE/'hardware'/rid
    summary=collector.collect(lines,run,'hardware',out)
    (out/'ram_dump.bin').write_bytes(raw)
    prov={'capture_mode':'H3 RAM logging + post-run ST-LINK dump; no serial or HMI','operator_note':'Operator must confirm ELF was flashed, no debugger polling or breakpoints during run','meta':list(m),'sha256':hashes,'dump_sha256':sha(out/'ram_dump.bin'),'decision':'diagnostic argmax; not calibrated threshold'}
    (out/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
    # Keep build footprint evidence once per unique ELF; never publish vendor binaries automatically.
    bd=BASE/'builds'/hashes['elf'];bd.mkdir(parents=True,exist_ok=True)
    for f in (elf,mp):
        dest=bd/f.name
        if not dest.exists():shutil.copy2(f,dest)
    require(summary['collection_pass'],'Collector rejected capture')
    print(f"{rid}: {summary['accepted']}/50 accepted | valid {summary['valid_inferences']} | deadline misses {summary['deadline_misses']}")
    print('Saved:',out)

def analyze():
    import analyze_benchmark as a
    a.PLAN=PLAN;a.BASE=BASE;collector.PLAN=PLAN
    paths=a.discover('hardware',None,False)
    groups={}; common=set()
    for p in paths:
        prov=json.loads((p/'provenance.json').read_text());require(sha(p/'ram_dump.bin')==prov['dump_sha256'],'RAM dump changed')
        r=json.loads((p/'summary.json').read_text())['run_plan'];lines,_=decode((p/'ram_dump.bin').read_bytes(),r)
        require(b''.join(lines)==(p/'raw.ndjson').read_bytes(),'Dump/raw mismatch')
        h=prov['sha256'];groups.setdefault(r['model'],set()).add(h['elf']); common.add((h['app'],h['feature_manifest'],h['fp32_corpus']))
    require(all(len(v)==1 for v in groups.values()) and len(common)==1,'Mixed builds or feature corpus; separate campaign required')
    out=BASE/'analysis'/(time.strftime('%Y%m%d-%H%M%S')+f'-{time.time_ns()%1000000000:09d}')
    ev=a.analyze('hardware',paths,out,False);print(f"Analysis PASS: {ev['analyzed_runs']}/{ev['planned_runs']} runs, {ev['accepted_records']} records; {ev['matched_comparisons']} metric comparisons");print('Output:',out)

def selftest():
    r=run_for('RTOS-FP32-L25-R01');lines=[]
    for l in collector.demo_lines(r):
        x=json.loads(l);x['mock']=False;lines.append((json.dumps(x)+'\n').encode())
    raw=struct.pack('<12I',MAGIC,50,25,25000000,1000,100,50,1,50,0,0,50)+b''.join(l.ljust(512,b'\0') for l in lines)
    assert decode(raw,r)[0]==lines
    for bad in (raw[:-1],raw[:8]+struct.pack('<I',75)+raw[12:]):
        try:decode(bad,r)
        except ValueError:pass
        else:raise AssertionError('Invalid dump accepted')
    s='#include "acoustic_timing.h"\n.workload_pct = AC_DEFAULT_WORKLOAD_PCT\n'+START+'\n'+STORE
    p=patch(s);assert patch(p)==p and 'ac_bench_capture.frames' in p
    with tempfile.TemporaryDirectory() as t:
        assert collector.collect(lines,r,'hardware',Path(t)/'test')['collection_pass']
    print('RAM benchmark self-test PASS (synthetic in temporary directory only)')

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--self-test',action='store_true');g.add_argument('--prepare',action='store_true');g.add_argument('--capture',type=Path);g.add_argument('--switch-int8',type=Path);g.add_argument('--analyze',action='store_true')
    p.add_argument('--project',type=Path);p.add_argument('--run');a=p.parse_args()
    if a.self_test:selftest();return
    if a.analyze:analyze();return
    require(a.project is not None,'Specify active --project')
    if a.prepare:prepare(a.project)
    elif a.switch_int8:switch(a.project,a.switch_int8)
    else:require(a.run is not None,'Specify --run');capture(a.project,a.capture,a.run)
if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError,RuntimeError,TypeError) as e:raise SystemExit('ERROR: '+str(e))
