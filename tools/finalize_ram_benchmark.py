"""AcousticSense RT: strict H3 campaign audit and workload-aware analysis."""
import argparse
import json
import struct
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import benchmark_ram as ram
import analyze_benchmark as analysis

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/benchmarks_ram'
PLAN = ROOT / 'config/benchmark_plan_ram.json'
KEYS = ('elf','map','network_header','network_source','network_data','runtime',
        'inference','app','replay_source','feature_manifest','fp32_corpus')
STABLE = ('network_header','network_source','network_data','runtime','inference','replay_source')

def audit(base=BASE):
    analysis.PLAN = ram.PLAN = PLAN
    analysis.collector.PLAN = PLAN
    planned = analysis.read_plan()
    expected = {f'RTOS-{m}-L{l:02d}-R{r:02d}' for m in ('FP32','INT8') for l in (0,25,50,75) for r in (1,2,3)}
    if set(planned) != expected or any(r['sample_count'] != 50 or r['telemetry_mode'] != 'H3' or r['clock_hz'] != 25000000 or r['period_ms'] != 1000 or r['deadline_ms'] != 100 for r in planned.values()):
        raise ValueError('Unexpected H3 plan; expected 24 runs with 50 samples, 25 MHz, 1 s period, 100 ms deadline')
    issues=[]; rows=[]; paths=[]; by_condition=defaultdict(list); by_model=defaultdict(list)
    dump_hashes=defaultdict(list); raw_hashes=defaultdict(list)
    folders=base/'hardware'
    for p in sorted(folders.glob('*')):
        if p.is_dir() and p.name not in planned:
            issues.append('Unexpected result folder: '+p.name)
    for rid,run in planned.items():
        p=folders/rid
        try:
            prov=analysis.read_json(p/'provenance.json')
            raw=(p/'ram_dump.bin').read_bytes()
            dump_hash=analysis.sha(p/'ram_dump.bin')
            if dump_hash != prov['dump_sha256']: raise ValueError('RAM dump SHA256 mismatch')
            lines,meta=ram.decode(raw,run)
            if list(meta)!=prov['meta']: raise ValueError('Provenance metadata mismatch')
            if b''.join(lines)!=(p/'raw.ndjson').read_bytes(): raise ValueError('RAM dump / raw NDJSON mismatch')
            if not prov['capture_mode'].startswith('H3 RAM logging'): raise ValueError('Wrong capture mode')
            if prov['decision']!='diagnostic argmax; not calibrated threshold': raise ValueError('Unexpected decision rule')
            h=prov['sha256']
            for k in KEYS:
                v=h[k]
                if not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v): raise ValueError('Invalid SHA256: '+k)
            bd=base/'builds'/h['elf']
            for k,filename in [('elf','TinyML_F407_RTOS.elf'),('map','TinyML_F407_RTOS.map')]:
                if analysis.sha(bd/filename)!=h[k]: raise ValueError('Archived '+k+' fingerprint mismatch')
            cap=analysis.load_capture(p,'hardware',planned)
            if cap['run']!=run or cap['summary']['accepted']!=50: raise ValueError('Run ID or count mismatch')
            row=dict(run_id=rid,model=run['model'],workload_pct=run['workload_pct'],accepted=cap['summary']['accepted'],valid=cap['summary']['valid_inferences'],deadline_misses=cap['summary']['deadline_misses'],dump_sha256=dump_hash,raw_sha256=analysis.sha(p/'raw.ndjson'),sha256=h)
            rows.append(row);paths.append(p);by_condition[(run['model'],run['workload_pct'])].append(row);by_model[run['model']].append(row)
            dump_hashes[dump_hash].append(rid);raw_hashes[row['raw_sha256']].append(rid)
            print(f"[PASS] {rid}: 50/50 | valid {row['valid']} | misses {row['deadline_misses']}")
        except (OSError,ValueError,KeyError,TypeError,AttributeError,RuntimeError,struct.error) as e:
            msg=f'{rid}: {e}';issues.append(msg);print('[FAIL]',msg)
    for label,groups in [('RAM dump',dump_hashes),('raw telemetry',raw_hashes)]:
        for ids in groups.values():
            if len(ids)>1: issues.append(f'Identical {label}; investigate independence: '+', '.join(ids))
    for (model,load),rs in by_condition.items():
        for k in KEYS:
            if len({r['sha256'][k] for r in rs})>1: issues.append(f'{model} {load}%: mixed {k} fingerprints across repetitions')
    for model,rs in by_model.items():
        for k in STABLE:
            if len({r['sha256'][k] for r in rs})>1: issues.append(f'{model}: {k} changed across workloads')
    for k in ('feature_manifest','fp32_corpus'):
        if len({r['sha256'][k] for r in rows})>1: issues.append(f'Frozen replay {k} differs across campaign')
    for load in (0,25,50,75):
        rs=[r for r in rows if r['workload_pct']==load]
        if len({r['sha256']['app'] for r in rs})>1: issues.append(f'{load}%: application source differs across models')
    if len(rows)==24:
        for model,rs in by_model.items():
            if len({r['sha256']['app'] for r in rs})!=4: issues.append(f'{model}: expected four distinct workload-specific application source hashes')
            if len({r['sha256']['elf'] for r in rs})!=4: issues.append(f'{model}: expected four distinct workload-specific ELF hashes')
    result=dict(audit_pass=len(rows)==24 and not issues,planned_runs=24,verified_runs=len(rows),accepted_records=sum(r['accepted'] for r in rows),valid_inferences=sum(r['valid'] for r in rows),deadline_misses=sum(r['deadline_misses'] for r in rows),issues=issues,runs=rows,limitations=['Operator-labelled physical execution; independent resets and flashed ELF must be confirmed by operator.', 'Hashes establish consistency of recorded artifacts, not that the workload initializer was the sole source change between workloads; review source/build history.', 'Identical captures are blocked pending investigation; different hashes alone do not prove independence.', 'H3 replay, diagnostic argmax, not live microphone or calibrated classification.'])
    base.mkdir(parents=True,exist_ok=True)
    analysis.write_json(base/'final_audit.json',result)
    for issue in issues: print('[ISSUE]',issue)
    print(f"AUDIT {'PASS' if result['audit_pass'] else 'FAIL'} | {len(rows)}/24 runs | {result['accepted_records']}/1200 records")
    print('Audit report:',base/'final_audit.json')
    return result,paths

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--audit',action='store_true');g.add_argument('--analyze',action='store_true')
    args=p.parse_args()
    ev,paths=audit()
    if not ev['audit_pass']: return 2
    if args.analyze:
        analysis.BASE=BASE
        out=BASE/'analysis'/(time.strftime('%Y%m%d-%H%M%S')+f'-{time.time_ns()%1000000000:09d}')
        result=analysis.analyze('hardware',paths,out,False)
        analysis.write_json(out/'hardware_integrity_audit.json',ev)
        result['output_sha256']['hardware_integrity_audit.json']=analysis.sha(out/'hardware_integrity_audit.json')
        result['finalizer_sha256']=analysis.sha(Path(__file__))
        result['ram_importer_sha256']=analysis.sha(Path(ram.__file__))
        analysis.write_json(out/'analysis_validation.json',result)
        print(f"ANALYSIS PASS | {result['analyzed_runs']}/24 runs | {result['accepted_records']}/1200 records | {result['matched_comparisons']} matched comparisons | {result['figure_files']} figure files")
        print('Output:',out)
    return 0

if __name__=='__main__':
    try: raise SystemExit(main())
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,ImportError) as e: raise SystemExit('ERROR: '+str(e))
