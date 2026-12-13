"""AcousticSense RT v1 telemetry collection; Python 3.10+, pyserial only for UART."""
import argparse
import csv
import json
import math
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'config' / 'benchmark_plan.json'
DEMO_RUN = 'RTOS-INT8-L25-R01'
FIELDS = ('v','type','run','seq','sample_index','model','class','score','infer_us',
          'response_us','deadline_us','cpu_pct','miss','valid','mock','dropped')


def get_run(run_id):
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    matches = [r for r in plan['runs'] if r['id'] == run_id]
    if len(matches) != 1:
        raise ValueError(f'Unknown run identifier: {run_id}')
    return matches[0]


def validate(record, run, source):
    if not isinstance(record, dict) or any(k not in record for k in FIELDS):
        raise ValueError('Missing required telemetry fields')
    if type(record['v']) is not int or record['v'] != 1 or record['type'] != 'result':
        raise ValueError('Unsupported protocol/message type')
    if not isinstance(record['run'], str) or not record['run']:
        raise ValueError('Invalid firmware run ID')
    for k in ('seq','sample_index','infer_us','response_us','deadline_us','dropped'):
        if type(record[k]) is not int or not 0 <= record[k] <= 0xffffffff:
            raise ValueError(f'Invalid unsigned integer: {k}')
    if not 1 <= record['seq'] <= run['sample_count']:
        raise ValueError('Sequence outside planned sample range')
    if record['model'] != run['model']:
        raise ValueError('Model does not match selected run')
    for k in ('miss','valid','mock'):
        if type(record[k]) is not bool:
            raise ValueError(f'Invalid boolean: {k}')
    if record['mock'] != (source == 'mock'):
        raise ValueError('Mock flag disagrees with selected evidence source')
    if record['deadline_us'] != run['deadline_ms'] * 1000:
        raise ValueError('Deadline does not match run plan')
    if record['response_us'] < record['infer_us']:
        raise ValueError('Response time smaller than inference elapsed time')
    if record['miss'] != (record['response_us'] > record['deadline_us']):
        raise ValueError('Inconsistent deadline flag')
    if record['valid']:
        s = record['score']
        if record['class'] not in ('normal','anomaly') or type(s) not in (int,float) or not math.isfinite(s) or not 0 <= s <= 1:
            raise ValueError('Invalid classification or score')
    elif record['class'] != 'unknown' or record['score'] is not None:
        raise ValueError('Failed inference must report unknown/null')
    cpu = record['cpu_pct']
    if cpu is not None and (type(cpu) is not int or not 0 <= cpu <= 100):
        raise ValueError('Invalid CPU utilization')
    return record


def demo_lines(run):
    for seq in range(1, run['sample_count'] + 1):
        infer = 5000 + (seq % 7) * 100
        response = infer + (seq % 3) * 200
        record = dict(v=1,type='result',run='R01',seq=seq,sample_index=seq-1,
                      model=run['model'],score=0.85 if seq%5==0 else 0.10,
                      infer_us=infer,response_us=response,deadline_us=run['deadline_ms']*1000,
                      cpu_pct=None if seq==1 else run['workload_pct'],miss=False,
                      valid=True,mock=True,dropped=0)
        record['class'] = 'anomaly' if seq%5==0 else 'normal'
        yield (json.dumps(record,separators=(',',':'))+'\n').encode('utf-8')


def collect(lines, run, source, out):
    out.mkdir(parents=True, exist_ok=False)
    seen=set(); errors=[]; accepted=[]; firmware_id=None; last_dropped=0
    with (out/'raw.ndjson').open('wb') as raw, (out/'telemetry.csv').open('w',newline='',encoding='utf-8') as csvfile:
        writer=csv.DictWriter(csvfile,fieldnames=('campaign_run','evidence_source',*FIELDS),extrasaction='ignore')
        writer.writeheader()
        for line_no, line in enumerate(lines,1):
            raw.write(line)
            try:
                if len(line)>512 or not line.endswith(b'\n'):
                    raise ValueError('Oversized or unterminated frame')
                record=validate(json.loads(line),run,source)
                if firmware_id is not None and record['run']!=firmware_id:
                    raise ValueError('Firmware run ID changed mid-capture')
                if record['seq'] in seen:
                    raise ValueError('Duplicate sequence')
                if accepted and record['seq'] < accepted[-1]['seq']:
                    raise ValueError('Out-of-order sequence')
                if record['dropped']<last_dropped:
                    raise ValueError('Dropped telemetry counter decreased')
                firmware_id=record['run']; last_dropped=record['dropped']
                seen.add(record['seq']); accepted.append(record)
                writer.writerow(dict(campaign_run=run['id'],evidence_source=source,**{k:record[k] for k in FIELDS}))
            except (ValueError,TypeError,OverflowError,UnicodeError) as exc:
                errors.append({'line':line_no,'error':str(exc)})
    missing=sorted(set(range(1,run['sample_count']+1))-seen)
    summary=dict(schema_version=1,run_plan=run,evidence_source=source,
                 evidence_note='Synthetic demo or mock telemetry; never physical CNN measurements.' if source=='mock' else 'Operator-labelled hardware capture; verify firmware and board provenance separately.',
                 firmware_run_id=firmware_id,accepted=len(accepted),expected=run['sample_count'],
                 rejected=len(errors),missing_sequences=missing,reported_dropped_telemetry=last_dropped,
                 valid_inferences=sum(r['valid'] for r in accepted),deadline_misses=sum(r['miss'] for r in accepted),
                 cpu_samples=sum(r['cpu_pct'] is not None for r in accepted),
                 collection_pass=not errors and not missing and last_dropped==0,
                 hardware_validation='not established by collector',errors=errors)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary


def serial_lines(port, baud, seconds):
    try:
        import serial
    except ImportError as exc:
        raise RuntimeError('Install pyserial in your virtual environment before UART capture') from exc
    with serial.Serial(port,baudrate=baud,timeout=0.2) as device:
        print('Serial opened. Start or reset target now.',flush=True)
        end=time.monotonic()+seconds
        pending=bytearray()
        while time.monotonic()<end:
            pending.extend(device.read(device.in_waiting or 1))
            while b'\n' in pending:
                frame,_,rest=pending.partition(b'\n'); pending=bytearray(rest)
                yield bytes(frame)+b'\n'
            if len(pending)>4096:
                yield bytes(pending); pending.clear()
        if pending:
            yield bytes(pending)


def self_test():
    run=get_run(DEMO_RUN); lines=list(demo_lines(run)); tests=0
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        good=collect(lines,run,'mock',p/'good'); assert good['collection_pass'] and good['accepted']==50; tests+=1
        assert good['cpu_samples']==49 and good['valid_inferences']==50; tests+=1
        assert not collect(lines[:-1],run,'mock',p/'missing')['collection_pass']; tests+=1
        assert not collect(lines+[lines[-1]],run,'mock',p/'duplicate')['collection_pass']; tests+=1
        assert not collect([b'{broken}\n']+lines,run,'mock',p/'bad_json')['collection_pass']; tests+=1
        assert not collect(lines,run,'hardware',p/'wrong_source')['collection_pass']; tests+=1
        bad=json.loads(lines[0]); bad['miss']=True
        assert not collect([(json.dumps(bad)+'\n').encode()]+lines[1:],run,'mock',p/'wrong_deadline')['collection_pass']; tests+=1
        bad=json.loads(lines[0]); bad['model']='fp32'
        assert not collect([(json.dumps(bad)+'\n').encode()]+lines[1:],run,'mock',p/'wrong_model')['collection_pass']; tests+=1
    print(f'Collector self-tests: {tests}/{tests} PASS (synthetic only)')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    modes=ap.add_mutually_exclusive_group(required=True)
    modes.add_argument('--self-test',action='store_true'); modes.add_argument('--demo',action='store_true')
    modes.add_argument('--input',type=Path); modes.add_argument('--port')
    ap.add_argument('--run'); ap.add_argument('--source',choices=['mock','hardware']); ap.add_argument('--baud',type=int,default=115200)
    ap.add_argument('--seconds',type=float,default=65); ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    try:
        if args.self_test: self_test(); return 0
        if args.demo:
            run=get_run(DEMO_RUN); source='mock'; lines=demo_lines(run)
        else:
            if not args.run or not args.source: ap.error('--run and --source are required for file/serial acquisition')
            run=get_run(args.run); source=args.source
            if args.port:
                if args.seconds<=0: ap.error('--seconds must be positive')
                lines=serial_lines(args.port,args.baud,args.seconds)
            else:
                def file_lines():
                    with args.input.open('rb') as f: yield from f
                lines=file_lines()
        out=args.out or ROOT/'results'/'benchmarks'/source/(run['id']+'-'+time.strftime('%Y%m%d-%H%M%S')+f'-{time.time_ns()%1000000000:09d}')
        summary=collect(lines,run,source,out)
        print(f"Accepted: {summary['accepted']}/{summary['expected']}")
        print(f"Rejected: {summary['rejected']} | Missing: {len(summary['missing_sequences'])}")
        print(f"Evidence source: {source.upper()} | Collection: {'PASS' if summary['collection_pass'] else 'FAIL'}")
        print(f'Output: {out}')
        return 0 if summary['collection_pass'] else 1
    except (OSError,ValueError,RuntimeError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr); return 2

if __name__=='__main__':
    raise SystemExit(main())
