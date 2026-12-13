"""AcousticSense RT Step 11A: provenance audit and frozen held-out feature replay.
No board required. Default execution does not run neural networks.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tempfile
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHAPE = (61, 32)
N = 50
SEED = 20261214
MODELS = {'fp32': 'models/acoustic/fp32_cnn_v1.tflite',
          'int8': 'models/acoustic/int8_cnn_v1.tflite'}

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def verify_hashes(base, hashes):
    require(isinstance(hashes, dict) and bool(hashes), 'Missing hash manifest')
    for rel, expected in hashes.items():
        p = (base / rel).resolve()
        require(p.is_relative_to(base.resolve()) and p.is_file(), f'Missing or unsafe path: {rel}')
        require(sha(p) == expected, f'Hash changed: {rel}; regenerate corresponding evidence')

def read_plan(root):
    p = read(root/'config/benchmark_plan.json')
    runs = p['runs']
    require(p['feature_shape'] == list(SHAPE), 'Feature shape differs from benchmark plan')
    expected = {(mode, model, load, rep) for mode, loads in [('baremetal',[0]),('rtos',[0,25,50,75])] for load in loads for model in MODELS for rep in (1,2,3)}
    actual = {(r['mode'],r['model'],r['workload_pct'],r['repetition']) for r in runs}
    require(len(runs)==30 and len({r['id'] for r in runs})==30 and actual==expected, 'Unexpected campaign matrix')
    require(all(r['sample_count']==N and r['deadline_ms']==100 and r['period_ms']==1000 and r['telemetry_mode']=='H1' for r in runs), 'Benchmark settings changed; review freeze design')
    require(len({r['clock_hz'] for r in runs})==1 and p['workload_period_ms']==10, 'Inconsistent clock/workload period')
    return p

def select_features(X,y,recording,window,allowed):
    require(X.ndim==3 and X.shape[1:]==SHAPE and X.dtype==np.float32, 'Expected float32 features (N,61,32)')
    require(y.shape==recording.shape==window.shape==(len(X),), 'Feature metadata dimensions differ')
    require(np.issubdtype(y.dtype,np.integer) and np.issubdtype(window.dtype,np.integer) and np.all(window>=0), 'Invalid label/window types')
    require(set(np.unique(y).tolist())=={0,1}, 'Expected both binary classes')
    require(np.isfinite(X).all(), 'Non-finite features')
    groups = {0:{},1:{}}
    for i,(path,label) in enumerate(zip(recording,y)):
        path=str(path).replace('\\','/')
        require(path in allowed and allowed[path]==int(label), f'Feature not in held-out manifest or label differs: {path}')
        groups[int(label)].setdefault(path,[]).append(i)
    rng=np.random.default_rng(SEED)
    chosen=[]
    for label in (0,1):
        keys=sorted(groups[label])
        require(len(keys)>=N//2, f'Need at least {N//2} distinct recordings for class {label}')
        for k in rng.choice(len(keys),N//2,replace=False):
            chosen.append(int(rng.choice(groups[label][keys[int(k)]])))
    chosen=np.asarray(chosen)[rng.permutation(N)]
    data=np.ascontiguousarray(X[chosen],dtype='<f4')
    rows=[dict(sample_index=j, original_window_row=int(i),recording=str(recording[i]).replace('\\','/'),window_index=int(window[i]),label=int(y[i]),feature_sha256=hashlib.sha256(data[j].tobytes()).hexdigest()) for j,i in enumerate(chosen)]
    require(len({r['feature_sha256'] for r in rows})==N,'Duplicate selected feature tensors; inspect source data')
    return data,rows

def freeze(root,out):
    base=root/'dataset/processed'
    manifest=base/'fan_manifest.csv'; npz=base/'test_features.npz'; norm=base/'normalization.npz'
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        records=list(csv.DictReader(f))
    allowed={}
    for r in records:
        if r['split']=='test':
            require(r['machine_id']=='06','Unexpected test machine; expected 06')
            p=r['path'].replace('\\','/')
            require(p not in allowed,'Duplicate test recording path')
            allowed[p]=int(r['label'])
    with np.load(norm,allow_pickle=False) as n:
        require(n['mean'].shape==n['std'].shape==(32,) and np.isfinite(n['mean']).all() and np.isfinite(n['std']).all() and np.all(n['std']>0),'Invalid training normalization arrays')
    with np.load(npz,allow_pickle=False) as f:
        data,rows=select_features(f['X'],f['y'],f['recording'],f['window_index'],allowed)
    out.mkdir(parents=True,exist_ok=True)
    binary=out/'features_fp32.bin'; meta=out/'feature_manifest.json'
    binary_bytes=data.tobytes(order='C')
    info=dict(schema_version=1,source='held_out_dataset_features_not_hardware',selection='25 normal and 25 anomaly; distinct recordings, deterministic seeded selection; timing subset, not full-test accuracy',seed=SEED,shape=[N,*SHAPE],dtype='little-endian float32',layout='sample,frame,mel-band (C order)',test_machine='06',source_sha256={p.relative_to(root).as_posix():sha(p) for p in [npz,norm,manifest]},benchmark_plan_sha256=sha(root/'config/benchmark_plan.json'),binary_sha256=hashlib.sha256(binary_bytes).hexdigest(),binary_bytes=len(binary_bytes),samples=rows)
    # Freeze once; if inputs change, require a deliberate new output directory.
    if meta.exists() or binary.exists():
        require(meta.exists() and binary.exists() and read(meta)==info and sha(binary)==info['binary_sha256'],'Existing replay differs or incomplete; preserve old files and choose --replay-out NEW_PATH')
    else:
        binary.write_bytes(binary_bytes); write(meta,info)
    return info,data

def audit(root,report):
    report['checks']=[]
    def check(name,fn):
        try:
            details=fn(); status='PASS'
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            status='FAIL'; details=str(exc)
        report['checks'].append(dict(name=name,status=status,detail=details))
        print(f'{status} | {name} | {details}')
    def rtos():
        r=read(root/'results/rtos/offline_validation.json')
        require(r['passed']==r['total']==21 and len(r['checks'])==21 and all(c['passed'] is True for c in r['checks']),'RTOS evidence not 21/21')
        project=root/'firmware_rtos/TinyML_F407_RTOS'
        verify_hashes(project,r['source_sha256'])
        elf=project/Path(r['elf']['path'].replace('\\','/'))
        require(elf.is_file() and sha(elf)==r['elf']['sha256'],'ELF missing or changed; rerun Step 8A validation')
        return {'checks':21,'elf_sha256':sha(elf),'scope':'source checks + existing ELF; no runtime'}
    def benchmark():
        p=root/'results/benchmarks/analysis/self_test.json'; r=read(p)
        require(r['passed']==r['total']==15 and r['evidence_source']=='synthetic_test_only','Analysis tests not 15/15')
        for name,rel in [('analyzer','tools/analyze_benchmark.py'),('collector','tools/collect_benchmark.py'),('test','tools/test_benchmark_analysis.py'),('palette','config/research_palette.json'),('plan','config/benchmark_plan.json')]:
            require(sha(root/rel)==r[name+'_sha256'],f'{rel} differs from self-test evidence')
        return {'tests':15,'scope':'synthetic regression only','sha256':sha(p)}
    def mock():
        paths=list((root/'results/benchmarks/analysis/mock').glob('*/analysis_validation.json'))
        require(paths,'No mock analysis evidence')
        p=max(paths,key=lambda x:(x.stat().st_mtime_ns,str(x))); r=read(p)
        require(r['analysis_pass'] is True and r['evidence_source']=='mock' and r['accepted_records']>0,'Mock analysis not passed')
        for name,rel in [('analyzer','tools/analyze_benchmark.py'),('collector','tools/collect_benchmark.py'),('palette','config/research_palette.json'),('plan','config/benchmark_plan.json')]:
            require(sha(root/rel)==r[name+'_sha256'],f'{rel} differs from mock analysis')
        verify_hashes(p.parent,r['output_sha256'])
        for capture in r['input_captures']:
            base=root/'results/benchmarks/mock'; d=(base/capture['directory']).resolve()
            require(d.is_relative_to(base.resolve()),'Unsafe capture directory')
            verify_hashes(d,capture['sha256'])
        return dict(path=p.relative_to(root).as_posix(),runs=r['analyzed_runs'],records=r['accepted_records'],scope='mock only',sha256=sha(p))
    def models():
        result={}
        for model,rel in MODELS.items():
            p=root/rel
            with p.open('rb') as f: head=f.read(8)
            require(head[4:8]==b'TFL3',f'{rel}: missing TFLite identifier')
            result[model]=dict(path=rel,bytes=p.stat().st_size,sha256=sha(p))
        require(result['fp32']['sha256']!=result['int8']['sha256'],'Model files identical')
        return result
    def hmi():
        p=root/'docs/18_touchgfx_offline_validation.md'
        require('42/42' in p.read_text(encoding='utf-8-sig'),'Missing HMI test record')
        base=root/'hmi/AcousticSense_RT_HMI/gui'
        require((base/'include/gui/model/SimulationEngine.hpp').is_file() and (base/'src/model/Model.cpp').is_file(),'Missing HMI simulation source')
        return {'tests':'42/42 user-reported in document, not rerun','documentation_sha256':sha(p),'scope':'simulator only'}
    def palette():
        p=root/'config/research_palette.json'; r=read(p)
        require(len(r['colors'])==28 and r['colors']['dusty_rose']=='#F2B0AF' and r['colors']['soft_cyan']=='#67BFCF','Palette mismatch')
        return {'colors':28,'sha256':sha(p)}
    check('30-run benchmark plan',lambda: {'runs':len(read_plan(root)['runs'])})
    check('RTOS source and ELF evidence',rtos)
    check('Benchmark regression evidence',benchmark)
    check('Mock capture and analysis integrity',mock)
    check('TFLite artifact fingerprints (not inference)',models)
    check('TouchGFX simulator documentation and source',hmi)
    check('Research palette',palette)

def interpreter(path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            try:
                from tensorflow.lite import Interpreter
            except ImportError as exc:
                raise RuntimeError('No local LiteRT/TFLite interpreter; use existing training environment or postpone --predict') from exc
    return Interpreter(model_path=str(path),num_threads=1)

def quant_params(detail):
    q=detail['quantization_parameters']; scales=q['scales']; zeros=q['zero_points']
    require(len(scales)==len(zeros)==1 and np.isfinite(scales[0]) and scales[0]>0,'Expected per-tensor quantization')
    require(-128<=int(zeros[0])<=127,'Invalid INT8 zero point')
    return float(scales[0]),int(zeros[0])

def predict(root,out,data,info):
    results={}; preds={}
    for model,rel in MODELS.items():
        p=root/rel; it=interpreter(p); it.allocate_tensors(); ins=it.get_input_details(); outs=it.get_output_details()
        require(len(ins)==len(outs)==1,'Expected single input and output')
        a,b=ins[0],outs[0]; dtype=np.float32 if model=='fp32' else np.int8
        require(tuple(a['shape'])==(1,*SHAPE) and tuple(b['shape'])==(1,2) and a['dtype']==b['dtype']==dtype,f'{model}: incompatible model I/O')
        if model=='int8':
            scale,z=quant_params(a); oscale,oz=quant_params(b)
            unclipped=np.rint(data.astype(np.float64)/scale)+z
            qdata=np.ascontiguousarray(np.clip(unclipped,-128,127),dtype=np.int8)
            results[model]={'input_scale':scale,'input_zero_point':z,'output_scale':oscale,'output_zero_point':oz,'clipped_input_values':int(np.count_nonzero((unclipped< -128)|(unclipped>127)))}
        else: qdata=data; results[model]={}
        values=[]
        for x in qdata:
            it.set_tensor(a['index'],x[None,...]); it.invoke(); raw=it.get_tensor(b['index'])[0]
            v=(raw.astype(np.float64)-oz)*oscale if model=='int8' else raw.astype(np.float64)
            require(np.isfinite(v).all() and np.all(v>=-.02) and np.all(v<=1.02) and abs(float(v.sum())-1)<.05,'Unexpected model output; expected two softmax scores')
            values.append(v.tolist())
        preds[model]=values; results[model].update(model_sha256=sha(p),input_dtype=str(np.dtype(dtype)),output_dtype=str(np.dtype(dtype)))
        if model=='int8':
            target=out/'features_int8.bin'; payload=qdata.tobytes(); require(not target.exists() or target.read_bytes()==payload,'INT8 replay changed; use a new replay directory'); target.write_bytes(payload)
            results[model]['binary_sha256']=sha(target); results[model]['binary_bytes']=target.stat().st_size
    rows=[]
    for i,r in enumerate(info['samples']):
        rows.append(dict(sample_index=i,label=r['label'],fp32_anomaly_score=preds['fp32'][i][1],int8_anomaly_score=preds['int8'][i][1],fp32_argmax=int(np.argmax(preds['fp32'][i])),int8_argmax=int(np.argmax(preds['int8'][i]))))
    with (out/'pc_reference_predictions.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result=dict(scope='PC model execution on balanced timing subset; not full-test accuracy, MCU performance or calibrated operating threshold',feature_manifest_sha256=sha(out/'feature_manifest.json'),models=results,samples=N,argmax_agreement=sum(r['fp32_argmax']==r['int8_argmax'] for r in rows),predictions_sha256=sha(out/'pc_reference_predictions.csv'),rounding='nearest, ties-to-even then saturate; verify generated ST input convention')
    write(out/'pc_reference_summary.json',result)
    return result

def self_test():
    X=np.arange(60*61*32,dtype=np.float32).reshape(60,*SHAPE); y=np.repeat([0,1],30); rec=np.array([f'fan/{i}.wav' for i in range(60)]); w=np.zeros(60,dtype=np.int32); allowed=dict(zip(rec,y))
    a,r=select_features(X,y,rec,w,allowed); b,s=select_features(X,y,rec,w,allowed)
    assert a.shape==(50,61,32) and a.nbytes==390400 and np.array_equal(a,b) and r==s
    assert sum(x['label']==1 for x in r)==25 and len({x['recording'] for x in r})==50
    tests=2
    for args in [(X[:,:,:31],y,rec,w,allowed),(X,y,rec,w,{}),(X,np.zeros_like(y),rec,w,allowed),(np.full_like(X,np.nan),y,rec,w,allowed),(np.zeros_like(X),y,rec,w,allowed)]:
        try: select_features(*args)
        except ValueError: tests+=1
        else: raise AssertionError('Invalid fixture accepted')
    with tempfile.TemporaryDirectory() as t:
        p=Path(t); (p/'a').write_bytes(b'abc'); verify_hashes(p,{'a':sha(p/'a')}); tests+=1
        try: verify_hashes(p,{'a':'bad'})
        except ValueError: tests+=1
        else: raise AssertionError('Tamper accepted')
    assert tests==9; print('Integration self-tests: 9/9 PASS (synthetic only)')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--self-test',action='store_true'); ap.add_argument('--predict',action='store_true'); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--replay-out',type=Path); args=ap.parse_args()
    if args.self_test: self_test(); return 0
    root=args.root.resolve(); out=(args.replay_out or root/'dataset/processed/benchmark_replay').resolve(); report=dict(schema_version=1,generated_utc=datetime.now(timezone.utc).isoformat(),scope='offline handoff only; hardware and live HMI integration pending')
    audit(root,report)
    try:
        read_plan(root); info,data=freeze(root,out); report['replay']={'status':'PASS','samples':N,'feature_bytes':info['binary_bytes'],'manifest_sha256':sha(out/'feature_manifest.json'),'binary_sha256':info['binary_sha256'],'source_sha256':info['source_sha256']}; print(f'PASS | Frozen replay | {N} samples / {info["binary_bytes"]} bytes')
    except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
        report['replay']={'status':'FAIL','error':str(exc)}; print(f'FAIL | Frozen replay | {exc}')
    report['pc_prediction']={'status':'NOT_REQUESTED'}
    if args.predict and report['replay']['status']=='PASS':
        try:
            report['pc_prediction']={'status':'PASS','summary':predict(root,out,data,info)}; print('PASS | PC model reference predictions')
        except (OSError,ValueError,RuntimeError,ImportError,TypeError,KeyError) as exc:
            report['pc_prediction']={'status':'FAIL','error':str(exc)}; print(f'FAIL | PC model reference | {exc}')
    passed=sum(c['status']=='PASS' for c in report['checks']); report['audit_pass']=passed==7 and report['replay']['status']=='PASS' and (not args.predict or report['pc_prediction']['status']=='PASS')
    dest=root/'results/integration/offline_integration.json'; write(dest,report)
    print(f'Offline integration audit: {passed}/7 | Replay: {report["replay"]["status"]} | PC prediction: {report["pc_prediction"]["status"]}')
    print(f'Evidence: {dest}\nPhysical hardware and live HMI integration: PENDING')
    return 0 if report['audit_pass'] else 1
if __name__=='__main__': raise SystemExit(main())
