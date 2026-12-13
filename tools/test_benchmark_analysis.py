"""Synthetic regression tests for the Step 9A analyzer. No board required."""
import argparse
import json
import math
import tempfile
from pathlib import Path

import analyze_benchmark as a
import collect_benchmark as c


def require(condition, name):
    if not condition:
        raise AssertionError(name)


def rejects(fn):
    try:
        fn()
    except (ValueError, KeyError, OSError):
        return True
    return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,default=a.BASE/'analysis'/'self_test.json')
    args=parser.parse_args()
    results=[]
    def check(name, condition):
        require(condition,name);results.append(name);print('PASS | '+name)
    plan=a.read_plan(); run=plan[c.DEMO_RUN]
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        lines=list(c.demo_lines(run))
        c.collect(lines,run,'mock',p/'good')
        cap=a.load_capture(p/'good','mock',plan)
        check('Collector output and schema compatibility',len(cap['records'])==50)
        d=a.describe([1,2,3,4,5])
        check('Mean, median, sample SD and linear percentiles',d['mean']==3 and d['median']==3 and math.isclose(d['sd'],math.sqrt(2.5)) and math.isclose(d['p95'],4.8) and math.isclose(d['p99'],4.96))
        check('Empty and singleton statistics remain undefined where appropriate',a.describe([])['mean'] is None and a.describe([2])['sd'] is None)
        m=a.metrics(cap['records'])
        check('Null CPU exclusion and expected mock statistics',m['cpu_samples']==49 and m['cpu_pct_mean']==25 and m['valid_inferences']==50 and m['deadline_misses']==0 and math.isclose(m['infer_ms_mean'],5.296))
        rows,groups,cmp,coverage=a.summarize([cap],plan,'mock')
        check('Partial campaign and no fabricated FP32 comparison',len(rows)==1 and len(groups)==1 and not cmp and sum(g['planned_runs'] for g in coverage)==30 and not groups[0]['complete_group'])
        check('Duplicate run rejection',rejects(lambda:a.summarize([cap,cap],plan,'mock')))
        check('Mock/hardware source rejection',rejects(lambda:a.load_capture(p/'good','hardware',plan)))
        c.collect(lines[:-1],run,'mock',p/'missing')
        check('Incomplete collection rejection',rejects(lambda:a.load_capture(p/'missing','mock',plan)))
        c.collect(lines,run,'mock',p/'tampered')
        f=p/'tampered'/'telemetry.csv'; f.write_text(f.read_text().replace('5000','9000',1),encoding='utf-8')
        check('CSV tampering detection',rejects(lambda:a.load_capture(p/'tampered','mock',plan)))
        c.collect(lines,run,'mock',p/'changed_plan')
        f=p/'changed_plan'/'summary.json'; d=a.read_json(f); d['run_plan']['clock_hz']=168000000;a.write_json(f,d)
        check('Plan mismatch rejection',rejects(lambda:a.load_capture(p/'changed_plan','mock',plan)))
        changed=[dict(r) for r in cap['records']]; changed[0]['sample_index']=99
        other=plan['RTOS-FP32-L25-R01']; othercap=dict(cap,run=other,records=changed)
        check('Feature index order mismatch rejection',rejects(lambda:a.summarize([cap,othercap],plan,'mock')))
        bad=dict(cap['records'][0],valid=False,miss=True,score=None,**{'class':'unknown'},response_us=101000,cpu_pct=None)
        m=a.metrics([bad,cap['records'][1]])
        check('Failed inference and deadline denominators',m['inference_errors']==1 and m['infer_ms_n']==1 and m['response_ms_n']==2 and m['deadline_miss_pct']==50 and m['cpu_samples']==1)
        all_caps=[]
        for r in plan.values():
            dest=p/r['id']; c.collect(c.demo_lines(r),r,'mock',dest); all_caps.append(a.load_capture(dest,'mock',plan))
        rr,gg,cc,cv=a.summarize(all_caps,plan,'mock')
        check('Full 30-run synthetic campaign and matched comparisons',len(rr)==30 and sum(r['received'] for r in rr)==1500 and len(gg)==10 and len(cc)==10 and all(x['complete_group'] for x in gg))
        out=p/'analysis'; ev=a.analyze('mock',[p/'good'],out)
        check('PNG and SVG export, provenance and output hashes',len(ev['figures'])==7 and ev['figure_files']==14 and all(a.sha(out/n)==digest for n,digest in ev['output_sha256'].items()) and all((out/'figures'/f'{n}.png').stat().st_size>1000 and 'MOCK DATA' in (out/'figures'/f'{n}.svg').read_text() for n in ev['figures']))
        check('Report carries mock warning and no unsupported comparison','MOCK / SYNTHETIC DATA' in (out/'report_tables.md').read_text() and 'No complete matched' in (out/'report_tables.md').read_text() and not ev['complete_campaign'])
    args.report.parent.mkdir(parents=True,exist_ok=True)
    a.write_json(args.report,dict(evidence_source='synthetic_test_only',passed=len(results),total=15,tests=results,hardware_validation='pending',analyzer_sha256=a.sha(Path(a.__file__)),collector_sha256=a.sha(Path(c.__file__)),test_sha256=a.sha(Path(__file__)),palette_sha256=a.sha(a.PALETTE),plan_sha256=a.sha(a.PLAN)))
    print(f'Analysis self-tests: {len(results)}/15 PASS (synthetic only)')
    print(f'Evidence: {args.report}')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
