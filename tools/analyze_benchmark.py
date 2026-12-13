"""AcousticSense RT Step 9A.3–5: validated descriptive analysis and figures.
Python 3.10+; matplotlib for PNG/SVG figures. Run from any working directory.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics as st
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import collect_benchmark as collector

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results' / 'benchmarks'
PLAN = ROOT / 'config' / 'benchmark_plan.json'
PALETTE = ROOT / 'config' / 'research_palette.json'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def percentile(values, q):
    """Linear interpolation at rank (n-1)*q; q in [0,1]."""
    if not values:
        return None
    a = sorted(values)
    rank = (len(a)-1)*q
    lo, hi = math.floor(rank), math.ceil(rank)
    return a[lo] + (a[hi]-a[lo])*(rank-lo)


def describe(values):
    if not values:
        return dict(n=0, mean=None, median=None, sd=None, p95=None, p99=None,
                    minimum=None, maximum=None, peak_to_peak=None)
    return dict(n=len(values), mean=st.mean(values), median=st.median(values),
                sd=st.stdev(values) if len(values)>1 else None,
                p95=percentile(values,.95), p99=percentile(values,.99),
                minimum=min(values), maximum=max(values), peak_to_peak=max(values)-min(values))


def read_plan():
    plan = read_json(PLAN)
    runs = {r['id']:r for r in plan['runs']}
    if len(runs) != len(plan['runs']) or not runs:
        raise ValueError('Empty benchmark plan or duplicate run IDs')
    return runs


def load_capture(path, source, planned):
    """Re-run original collector against raw data and compare both derived files."""
    summary = read_json(path/'summary.json')
    run_id = summary['run_plan']['id']
    if run_id not in planned or summary['run_plan'] != planned[run_id]:
        raise ValueError(f'{path.name}: run metadata differs from current plan')
    run = planned[run_id]
    if summary['evidence_source'] != source:
        raise ValueError(f'{path.name}: evidence source mismatch')
    raw_path = path/'raw.ndjson'
    with tempfile.TemporaryDirectory() as temp:
        rebuilt = Path(temp)/'rebuilt'
        with raw_path.open('rb') as raw:
            checked = collector.collect(raw, run, source, rebuilt)
        if not checked['collection_pass']:
            raise ValueError(f'{path.name}: failed/incomplete collection; recollect before analysis')
        if checked != summary or read_csv(path/'telemetry.csv') != read_csv(rebuilt/'telemetry.csv'):
            raise ValueError(f'{path.name}: raw log, CSV and summary disagree')
    records = [json.loads(line) for line in raw_path.read_bytes().splitlines()]
    return dict(run=run, records=records, summary=summary, path=str(path.resolve()),
                hashes={n:sha(path/n) for n in ('raw.ndjson','telemetry.csv','summary.json')})


def discover(source, captures, latest):
    if latest and source != 'mock':
        raise ValueError('--latest-per-run is restricted to mock captures; select hardware captures explicitly')
    paths = captures or sorted(p.parent for p in (BASE/source).glob('*/summary.json'))
    if not paths:
        raise ValueError(f'No captures found for {source}; run collector --demo first for mock data')
    if latest:
        chosen = {}
        for p in paths:
            rid = read_json(p/'summary.json')['run_plan']['id']
            key = ((p/'summary.json').stat().st_mtime_ns, str(p))
            if rid not in chosen or key > chosen[rid][0]:
                chosen[rid] = (key,p)
        paths = [v[1] for v in chosen.values()]
    return paths


def metrics(records):
    valid = [r for r in records if r['valid']]
    misses = sum(r['miss'] for r in records)
    cpu = [r['cpu_pct'] for r in records if r['cpu_pct'] is not None]
    n = len(records)
    out = dict(received=n, valid_inferences=len(valid), inference_errors=n-len(valid),
               deadline_misses=misses, deadline_miss_pct=100*misses/n if n else None,
               cpu_samples=len(cpu), reported_dropped_telemetry=max((r['dropped'] for r in records),default=0))
    for prefix, vals in [('infer_ms',[r['infer_us']/1000 for r in valid]),
                         ('response_ms',[r['response_us']/1000 for r in records]),
                         ('pre_inference_ms',[(r['response_us']-r['infer_us'])/1000 for r in records]),
                         ('cpu_pct',cpu)]:
        out.update({f'{prefix}_{k}':v for k,v in describe(vals).items()})
    return out


def condition(run):
    return (run['mode'],run['workload_pct'],run['clock_hz'],run['deadline_ms'],run['period_ms'],run['telemetry_mode'],run['sample_count'])


def label(key):
    mode,load,clock,deadline,period,telemetry,n=key
    return f'{"Bare metal" if mode=="baremetal" else "RTOS"} {load}% | {clock/1e6:g} MHz | {deadline} ms D | {period} ms T | {telemetry} | n={n}'


def summarize(caps, planned, source):
    if not caps:
        raise ValueError('No captures supplied')
    seen=set(); ref=None; grouped=defaultdict(list); run_rows=[]
    for c in caps:
        r=c['run']; rid=r['id']
        if rid in seen:
            raise ValueError(f'Duplicate campaign run {rid}; select one capture per planned run')
        seen.add(rid)
        indexes=tuple(x['sample_index'] for x in c['records'])
        if ref is None: ref=indexes
        elif indexes != ref:
            raise ValueError('Ordered feature indices differ across captures; cannot use matched benchmark protocol')
        m=metrics(c['records'])
        run_rows.append(dict(evidence_source=source,run_id=rid,mode=r['mode'],model=r['model'],
                             workload_pct=r['workload_pct'],repetition=r['repetition'],clock_hz=r['clock_hz'],
                             deadline_ms=r['deadline_ms'],period_ms=r['period_ms'],telemetry_mode=r['telemetry_mode'],
                             planned_samples=r['sample_count'],**m))
        grouped[(condition(r),r['model'])].append(c)
    plan_groups=defaultdict(list)
    for r in planned.values(): plan_groups[(condition(r),r['model'])].append(r['id'])
    group_rows=[]; comparisons=[]; coverage=[]
    for (key,model), ids in plan_groups.items():
        matches=grouped.get((key,model),[])
        coverage.append(dict(condition=label(key),model=model,received_runs=len(matches),planned_runs=len(ids)))
        if not matches: continue
        recs=[r for c in matches for r in c['records']]
        rm=[metrics(c['records']) for c in matches]
        row=dict(evidence_source=source,condition=label(key),mode=key[0],workload_pct=key[1],clock_hz=key[2],deadline_ms=key[3],period_ms=key[4],telemetry_mode=key[5],samples_per_run=key[6],model=model,
                 runs=len(matches),planned_runs=len(ids),complete_group=len(matches)==len(ids),**metrics(recs))
        for metric in ('infer_ms_mean','response_ms_mean','cpu_pct_mean','deadline_miss_pct'):
            vals=[m[metric] for m in rm if m[metric] is not None]
            row[metric+'_across_runs']=st.mean(vals) if vals else None
            row[metric+'_run_sd']=st.stdev(vals) if len(vals)>1 else None
        group_rows.append(row)
    for key in dict.fromkeys(k for k,_ in plan_groups):
        fp=grouped.get((key,'fp32'),[]); it=grouped.get((key,'int8'),[])
        if not fp or not it: continue
        if len(fp)!=len(plan_groups[(key,'fp32')]) or len(it)!=len(plan_groups[(key,'int8')]): continue
        f={c['run']['repetition']:metrics(c['records']) for c in fp}
        t={c['run']['repetition']:metrics(c['records']) for c in it}
        if f.keys()!=t.keys() or any(m['inference_errors'] for m in [*f.values(),*t.values()]): continue
        for metric in ('infer_ms_mean','response_ms_mean'):
            a=st.mean(x[metric] for x in f.values()); b=st.mean(x[metric] for x in t.values())
            comparisons.append(dict(evidence_source=source,condition=label(key),metric=metric,matched_repetitions=len(f),fp32=a,int8=b,
                                    int8_reduction_pct=(100*(a-b)/a if a else None)))
    return run_rows,group_rows,comparisons,coverage


def plots(out,caps,groups,coverage,source,palette):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    colors=palette['colors']; sem=palette['semantic']
    fp=colors[sem['fp32']]; it=colors[sem['int8']]; ink=colors['dark_amethyst']; slate=colors['deep_slate']
    modelcolor={'fp32':fp,'int8':it}
    note='MOCK DATA — synthetic / simulated; not STM32 measurements' if source=='mock' else 'OPERATOR-LABELLED HARDWARE — board/firmware provenance not independently verified'
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],
                        'font.size':10,'axes.labelcolor':slate,'text.color':ink,'axes.edgecolor':colors['muted_violet'],
                        'xtick.color':slate,'ytick.color':slate,'figure.facecolor':'white','axes.facecolor':'white',
                        'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False})
    figures=out/'figures'; figures.mkdir()
    names=[]
    def save(fig,name,title):
        fig.suptitle(title,fontsize=15,fontweight='bold',color=ink,y=.98)
        fig.text(.5,.025,note,ha='center',fontsize=9,color=slate,weight='bold')
        fig.tight_layout(rect=(0,.07,1,.92))
        for ext in ('png','svg'):
            fig.savefig(figures/f'{name}.{ext}',dpi=300,facecolor='white')
        plt.close(fig); names.append(name)
    # Per-run traces: the latest selected condition is not silently substituted for the others.
    for cap in caps:
        r=cap['run']; rows=cap['records']; x=[v['seq'] for v in rows]
        fig,ax=plt.subplots(figsize=(9,4.6))
        ax.plot(x,[v['infer_us']/1000 if v['valid'] else math.nan for v in rows],color=colors['warm_amber'],marker='o',markersize=3,markeredgecolor=slate,linewidth=1.3,label='Inference elapsed (valid only)')
        ax.plot(x,[v['response_us']/1000 for v in rows],color=colors['electric_cyan'],marker='s',markersize=3,markeredgecolor=slate,linewidth=1.3,label='Job response')
        max_response = max(v['response_us']/1000 for v in rows)
        if r['deadline_ms'] <= max_response*1.5:
            ax.axhline(r['deadline_ms'],color=colors['muted_coral'],linestyle='--',label=f"Deadline ({r['deadline_ms']} ms)")
        else:
            ax.text(.98,.03,f"Deadline: {r['deadline_ms']} ms (above displayed range)",transform=ax.transAxes,ha='right',va='bottom',fontsize=8,color=slate)
        ax.set_ylim(bottom=0)
        ax.set(xlabel='Job sequence',ylabel='Elapsed time (ms)'); ax.grid(axis='y',alpha=.18); ax.legend(loc='best',fontsize=8)
        save(fig,'trace_'+r['id'],f"Timing history | {r['id']}")
    # Group summaries: single-model data stay single-model, never zero-fill missing groups.
    def bars(metric,name,title,ylabel,fmt,upper=None):
        actual=[g for g in groups if g[metric] is not None]
        if not actual:return
        keys=list(dict.fromkeys(g['condition'] for g in actual))
        fig,ax=plt.subplots(figsize=(max(8,1.65*len(keys)),4.8))
        for idx,key in enumerate(keys):
            for model,offset,hatch in [('fp32',-.19,'/'),('int8',.19,'.')]:
                g=next((z for z in actual if z['condition']==key and z['model']==model),None)
                if g is None:continue
                val=g[metric]
                if sum(z['condition']==key for z in actual)==1: offset=0
                ax.bar(idx+offset,val,width=.30,color=modelcolor[model],edgecolor=ink,linewidth=.65,hatch=hatch)
                ax.annotate(fmt.format(val)+f"\n({g['runs']}/{g['planned_runs']} runs)",(idx+offset,val),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor=modelcolor[m],edgecolor=ink,hatch=h,label=m.upper()) for m,h in [('fp32','/'),('int8','.')] if any(g['model']==m for g in actual)],loc='best')
        labels=[k.replace(' | ','\n') for k in keys]
        ax.set_xticks(range(len(keys)),labels,fontsize=8); ax.set_xlim(-.65,len(keys)-.35); ax.set_ylabel(ylabel); ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
        top=max(g[metric] for g in actual); ax.set_ylim(0,upper if upper else max(top*1.38,.1))
        if upper and top>=upper*.95: ax.set_ylim(0,upper*1.12)
        save(fig,name,title)
    bars('infer_ms_mean','inference_mean','Mean inference elapsed time (valid predictions)','Time (ms)','{:.2f}')
    bars('response_ms_p95','response_p95','95th percentile of observed response times','Time (ms)','{:.2f}')
    bars('response_ms_sd','response_variability','Observed response-time variability (sample SD)','Time (ms)','{:.3f}')
    bars('cpu_pct_mean','cpu_utilization','Mean reported CPU utilization (available samples)','CPU utilization (%)','{:.1f}',100)
    bars('deadline_miss_pct','deadline_misses','Observed deadline miss ratio','Misses / received jobs (%)','{:.1f}',100)
    # Run-level coverage makes partial campaigns conspicuous.
    fig,ax=plt.subplots(figsize=(9,5.0)); labels=[f"{c['condition'].split(' | ')[0]} / {c['model'].upper()}" for c in coverage]
    y=list(range(len(coverage)))
    ax.barh(y,[c['planned_runs'] for c in coverage],color=colors['pearl_white'],edgecolor=colors['silver_gray'],label='Planned')
    ax.barh(y,[c['received_runs'] for c in coverage],color=[modelcolor[c['model']] for c in coverage],edgecolor=ink,label='Collected')
    for i,c in enumerate(coverage):ax.text(c['planned_runs']+.08,i,f"{c['received_runs']}/{c['planned_runs']}",va='center',fontsize=9)
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('Runs');ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.set_xlim(0,max(c['planned_runs'] for c in coverage)+.65);ax.legend(loc='lower right')
    save(fig,'campaign_coverage','Benchmark campaign coverage')
    return names


def render_report(out,source,rows,groups,comparisons,coverage):
    def f(v):return '—' if v is None else f'{v:.3f}'
    title='MOCK / SYNTHETIC DATA — NOT HARDWARE RESULTS' if source=='mock' else 'OPERATOR-LABELLED HARDWARE CAPTURE — PROVENANCE REVIEW REQUIRED'
    lines=['# AcousticSense RT — Benchmark analysis', '',f'**{title}**','',f'Campaign coverage: {len(rows)}/{sum(c["planned_runs"] for c in coverage)} runs.','',
           '| Run | Valid / received | Inference mean (ms) | Response P95 (ms) | Response max observed (ms) | Misses | CPU mean (%) |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['run_id']} | {r['valid_inferences']}/{r['received']} | {f(r['infer_ms_mean'])} | {f(r['response_ms_p95'])} | {f(r['response_ms_maximum'])} | {r['deadline_misses']} | {f(r['cpu_pct_mean'])} |")
    lines+=['','## Matched model comparisons','']
    if not comparisons:lines+=['No complete matched FP32/INT8 groups available. No speedup or reduction is claimed.']
    else:
        lines+=['| Condition | Metric | FP32 (ms) | INT8 (ms) | INT8 reduction (%) |','|---|---|---:|---:|---:|']
        for c in comparisons:lines.append(f"| {c['condition'].replace('|','/')} | {c['metric']} | {f(c['fp32'])} | {f(c['int8'])} | {f(c['int8_reduction_pct'])} |")
    lines+=['','## Interpretation limits','',
            '- Inference elapsed time includes blocking and preemption; it is not isolated CPU execution time.',
            '- Response time covers accepted jobs from release to inference completion, not UART delivery.',
            '- Maximum observed is not a proven WCET. Percentiles are descriptive, not confidence bounds.',
            '- CPU samples exclude nulls; the mean is an unweighted sample mean, not an independently calibrated utilization measurement.',
            '- The telemetry schema has no reference labels; classification accuracy is not calculated.',
            '- An incomplete or failed collection is rejected rather than silently treated as a complete experiment.',
            '- Plan metadata is operator-selected; clock, workload and sample-index-to-feature mapping still require target evidence.','']
    (out/'report_tables.md').write_text('\n'.join(lines),encoding='utf-8')


def analyze(source,paths,out,latest=False):
    planned=read_plan(); palette=read_json(PALETTE)
    caps=[load_capture(p,source,planned) for p in paths]
    caps.sort(key=lambda c:list(planned).index(c['run']['id']))
    rows,groups,comparisons,coverage=summarize(caps,planned,source)
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'run_statistics.csv',rows)
    write_csv(out/'condition_statistics.csv',groups)
    write_csv(out/'model_comparison.csv',comparisons,['evidence_source','condition','metric','matched_repetitions','fp32','int8','int8_reduction_pct'])
    write_csv(out/'campaign_coverage.csv',coverage)
    render_report(out,source,rows,groups,comparisons,coverage)
    figs=plots(out,caps,groups,coverage,source,palette)
    evidence=dict(schema_version=1,evidence_source=source,analysis_pass=True,hardware_validation='not established by analyzer',
                  plan_sha256=sha(PLAN),palette_sha256=sha(PALETTE),analyzer_sha256=sha(Path(__file__)),collector_sha256=sha(Path(collector.__file__)),
                  planned_runs=len(planned),analyzed_runs=len(rows),accepted_records=sum(r['received'] for r in rows),
                  planned_records=sum(r['sample_count'] for r in planned.values()),complete_campaign=len(rows)==len(planned),
                  matched_comparisons=len(comparisons),latest_per_run_mock=latest,
                  input_captures=[dict(run_id=c['run']['id'],directory=Path(c['path']).name,sha256=c['hashes']) for c in caps],
                  figures=figs,figure_files=len(figs)*2,
                  output_sha256={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    write_json(out/'analysis_validation.json',evidence)
    return evidence


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',choices=['mock','hardware'],default='mock')
    ap.add_argument('--capture',type=Path,action='append',help='Select one or more collector output folders; repeat flag')
    ap.add_argument('--latest-per-run',action='store_true',help='Mock only: select newest capture per run ID')
    ap.add_argument('--out',type=Path)
    a=ap.parse_args()
    try:
        paths=discover(a.source,a.capture,a.latest_per_run)
        out=a.out or BASE/'analysis'/a.source/(time.strftime('%Y%m%d-%H%M%S')+f'-{time.time_ns()%1000000000:09d}')
        ev=analyze(a.source,paths,out,a.latest_per_run)
        print(f"Analysis: PASS | Source: {a.source.upper()}")
        print(f"Campaign coverage: {ev['analyzed_runs']}/{ev['planned_runs']} runs | {ev['accepted_records']}/{ev['planned_records']} records")
        print(f"Matched model comparisons: {ev['matched_comparisons']}")
        print(f"Figures: {len(ev['figures'])} ({ev['figure_files']} PNG/SVG files)")
        print(f'Output: {out}')
        print('Hardware/runtime validation: NOT ESTABLISHED')
        return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,ImportError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);return 2

if __name__=='__main__':
    raise SystemExit(main())
