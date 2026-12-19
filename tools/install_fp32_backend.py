"""Switch the active, working INT8 STAI project to a separate FP32 build.
Run only after the INT8 experiment has been captured and debug terminated.
"""
import argparse, hashlib, json, math, re, shutil, struct, tempfile
from pathlib import Path
from datetime import datetime
N,D=50,1952
NAMES=('network.c','network_data.c','network.h','network_data.h','network_details.h')
LIB='Lib/NetworkRuntime1210_CM4_GCC.a'
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def verify(raw,m):
    require(len(raw)==N*D*4 and m['shape']==[N,61,32], 'Unexpected replay size/shape')
    require(sha(raw)==m['binary_sha256'], 'Replay hash mismatch')
    require(len(m['samples'])==N, 'Sample count mismatch')
    labels=[]
    for i,s in enumerate(m['samples']):
        require(s['sample_index']==i and s['feature_sha256']==sha(raw[i*D*4:(i+1)*D*4]), f'Sample {i} hash/index mismatch')
        labels.append(s['label'])
    require(labels.count(0)==labels.count(1)==25, 'Replay not balanced')
    require(all(math.isfinite(x) for (x,) in struct.iter_unpack('<f',raw)), 'Nonfinite feature')
def render(raw):
    vals=[x for (x,) in struct.iter_unpack('<f',raw)]
    lines=['/* Local frozen replay; do not publish dataset-derived values. */','const float ac_replay_fp32[50][1952] __attribute__((aligned(4))) = {']
    for i in range(N):
        lines.append('  {')
        for j in range(0,D,16): lines.append('    '+','.join(x.hex()+'f' for x in vals[i*D+j:i*D+j+16])+',')
        lines.append('  },')
    return '\n'.join(lines+['};',''])
def macro(h,name):
    m=re.search(r'^\s*#define\s+'+re.escape(name)+r'\s+([^\r\n]+)',h,re.M)
    require(m is not None, 'Missing macro '+name); return m.group(1).strip()
def check_header(h):
    require('"fp32_cnn_v1"' in macro(h,'STAI_NETWORK_ORIGIN_MODEL_NAME'),'Unexpected model name')
    for name in ('STAI_NETWORK_IN_1_FORMAT','STAI_NETWORK_OUT_1_FORMAT'):
        actual=macro(h,name).strip('() ')
        require(actual in ('STAI_FORMAT_FLOAT32','STAI_FORMAT_F32'),
                f'Unexpected {name}: {actual}; expected a 32-bit floating-point format')
    for name,value in [('STAI_NETWORK_IN_1_SIZE_BYTES',7808),('STAI_NETWORK_OUT_1_SIZE_BYTES',8),('STAI_NETWORK_IN_NUM',1),('STAI_NETWORK_OUT_NUM',1),('STAI_NETWORK_ACTIVATIONS_NUM',1)]:
        require(macro(h,name).strip('() ')==str(value),'Unexpected '+name)
    for name,shape in [('STAI_NETWORK_IN_1_SHAPE','{1,61,32}'),('STAI_NETWORK_OUT_1_SHAPE','{1,2}')]:
        require(re.sub(r'\s','',macro(h,name))==shape,'Unexpected '+name)
    for name in ('STAI_NETWORK_IN_1_FLAGS','STAI_NETWORK_OUT_1_FLAGS','STAI_NETWORK_WEIGHT_1_FLAGS'):
        require('STAI_FLAG_PREALLOCATED' in macro(h,name),'Not preallocated: '+name)
    for name in ('stai_network_init','stai_network_set_activations','stai_network_get_inputs','stai_network_get_outputs','stai_network_run'):
        require(name in h,'Missing STAI API: '+name)
HEADER='''#ifndef ACOUSTIC_INFERENCE_H
#define ACOUSTIC_INFERENCE_H
#include "acoustic_types.h"
#define AC_INFERENCE_IS_MOCK 0U
bool AcousticInference_Init(void);
AcousticModel_t AcousticInference_GetModel(void);
bool AcousticInference_Run(uint32_t sample_index, float *anomaly_score, AcousticClass_t *classification);
#endif
'''
BACKEND='''#include "acoustic_inference.h"
#include "network.h"
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#define REPLAY_COUNT 50U
#define REPLAY_WIDTH 1952U
_Static_assert(sizeof(float)==4, "Expected binary32");
_Static_assert(STAI_NETWORK_IN_NUM==1 && STAI_NETWORK_OUT_NUM==1, "Unexpected I/O count");
_Static_assert(STAI_NETWORK_IN_1_SIZE_BYTES==REPLAY_WIDTH*sizeof(float) && STAI_NETWORK_OUT_1_SIZE_BYTES==2*sizeof(float), "Unexpected FP32 I/O sizes");
_Static_assert(STAI_NETWORK_ACTIVATIONS_NUM==1, "Unexpected activation count");
extern const float ac_replay_fp32[REPLAY_COUNT][REPLAY_WIDTH];
STAI_NETWORK_CONTEXT_DECLARE(ac_network, STAI_NETWORK_CONTEXT_SIZE)
static uint8_t activations[STAI_NETWORK_ACTIVATION_1_SIZE_BYTES] __attribute__((aligned(32)));
static stai_ptr acts[1]={(stai_ptr)activations};
static stai_ptr inputs[STAI_NETWORK_IN_NUM], outputs[STAI_NETWORK_OUT_NUM];
static bool initialized=false;
volatile uint32_t ac_ai_stage=0, ac_ai_success=0, ac_ai_failures=0;
volatile int32_t ac_ai_rc=0;
volatile float ac_ai_raw_scores[REPLAY_COUNT][2];
volatile uint8_t ac_ai_valid[REPLAY_COUNT];
volatile float ac_ai_last_score=0.0f;
static bool check(stai_return_code rc) {
    ac_ai_rc=(int32_t)rc;
    if(rc!=STAI_SUCCESS){ac_ai_failures++;return false;}return true;
}
bool AcousticInference_Init(void){
    if(initialized)return true;
    stai_size ni=0,no=0;
    ac_ai_stage=1;if(!check(stai_runtime_init()))return false;
    ac_ai_stage=2;if(!check(stai_network_init(ac_network)))return false;
    ac_ai_stage=3;if(!check(stai_network_set_activations(ac_network,acts,STAI_NETWORK_ACTIVATIONS_NUM)))return false;
    ac_ai_stage=4;if(!check(stai_network_get_inputs(ac_network,inputs,&ni)))return false;
    if(ni!=1 || !inputs[0]){ac_ai_failures++;return false;}
    ac_ai_stage=5;if(!check(stai_network_get_outputs(ac_network,outputs,&no)))return false;
    if(no!=1 || !outputs[0]){ac_ai_failures++;return false;}
    ac_ai_stage=6;initialized=true;return true;
}
AcousticModel_t AcousticInference_GetModel(void){return AC_MODEL_FP32;}
bool AcousticInference_Run(uint32_t sample_index,float *anomaly_score,AcousticClass_t *classification){
    if(!initialized || sample_index>=REPLAY_COUNT || !anomaly_score || !classification){ac_ai_failures++;return false;}
    ac_ai_valid[sample_index]=0;ac_ai_stage=7;
    memcpy(inputs[0],ac_replay_fp32[sample_index],REPLAY_WIDTH*sizeof(float));
    if(!check(stai_network_run(ac_network,STAI_MODE_SYNC)))return false;
    float q[2];memcpy(q,outputs[0],sizeof(q));
    if(!isfinite(q[0]) || !isfinite(q[1]) || q[0]<0.0f || q[0]>1.0f || q[1]<0.0f || q[1]>1.0f){ac_ai_failures++;return false;}
    *anomaly_score=q[1];*classification=q[1]>q[0]?AC_CLASS_ANOMALY:AC_CLASS_NORMAL;
    ac_ai_raw_scores[sample_index][0]=q[0];ac_ai_raw_scores[sample_index][1]=q[1];
    ac_ai_last_score=q[1];ac_ai_valid[sample_index]=1;ac_ai_success++;ac_ai_stage=8;return true;
}
'''
def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:
        raw=b''.join(struct.pack('<f',i/100)*D for i in range(N));m={'shape':[N,61,32],'binary_sha256':sha(raw),'samples':[{'sample_index':i,'label':i%2,'feature_sha256':sha(raw[i*D*4:(i+1)*D*4])} for i in range(N)]}
        verify(raw,m); text=render(raw);assert text.count('  },')==50
        # Verify exact binary32 roundtrip of every emitted hex literal.
        nums=re.findall(r'-?0x[0-9a-f.]+p[+-]\d+f',text);assert len(nums)==N*D
        assert b''.join(struct.pack('<f',float.fromhex(s[:-1])) for s in nums)==raw
        try:verify(raw[:-1]+b'X',m)
        except ValueError:pass
        else:raise AssertionError('corrupted corpus accepted')
        # Exercise header validation with both known float format spellings.
        macros={'STAI_NETWORK_ORIGIN_MODEL_NAME':'"fp32_cnn_v1"',
                'STAI_NETWORK_IN_1_SIZE_BYTES':'(7808)', 'STAI_NETWORK_OUT_1_SIZE_BYTES':'(8)',
                'STAI_NETWORK_IN_NUM':'(1)', 'STAI_NETWORK_OUT_NUM':'(1)',
                'STAI_NETWORK_ACTIVATIONS_NUM':'(1)', 'STAI_NETWORK_IN_1_SHAPE':'{1,61,32}',
                'STAI_NETWORK_OUT_1_SHAPE':'{1,2}',
                'STAI_NETWORK_IN_1_FLAGS':'(STAI_FLAG_INPUTS|STAI_FLAG_PREALLOCATED)',
                'STAI_NETWORK_OUT_1_FLAGS':'(STAI_FLAG_OUTPUTS|STAI_FLAG_PREALLOCATED)',
                'STAI_NETWORK_WEIGHT_1_FLAGS':'(STAI_FLAG_PREALLOCATED)'}
        for fmt in ('STAI_FORMAT_FLOAT32','STAI_FORMAT_F32','STAI_FORMAT_S8'):
            h='\n'.join(f'#define {k} {v}' for k,v in macros.items())
            h+=f'\n#define STAI_NETWORK_IN_1_FORMAT ({fmt})\n#define STAI_NETWORK_OUT_1_FORMAT ({fmt})\n'
            h+='stai_network_init stai_network_set_activations stai_network_get_inputs stai_network_get_outputs stai_network_run'
            if fmt=='STAI_FORMAT_S8':
                try: check_header(h)
                except ValueError: pass
                else: raise AssertionError('INT8 format accepted as FP32')
            else: check_header(h)
        print('FP32 installer self-test PASS (synthetic replay and format checks)');return
    require(a.project is not None,'Specify --project');root=Path(__file__).resolve().parents[1];dst=a.project.resolve();src=root/'ai_studio/FP32';app=src/'AI/App';runtime=src/'Middlewares/ST/AI'
    base=root/'dataset/processed/benchmark_replay';raw=(base/'features_fp32.bin').read_bytes();m=json.loads((base/'feature_manifest.json').read_text(encoding='utf-8-sig'));verify(raw,m)
    check_header((app/'network.h').read_text(encoding='utf-8-sig'))
    for n in NAMES:require((app/n).is_file(),'Missing '+n)
    require((runtime/LIB).is_file() and (runtime/'Inc/stai.h').is_file(),'FP32 runtime missing')
    require((dst/'Core/Inc/network.h').is_file() and '"int8_cnn_v1"' in (dst/'Core/Inc/network.h').read_text(),'Active project is not the working INT8 model')
    require((dst/'Core/Src/acoustic_replay_int8.c').is_file(),'Missing INT8 replay')
    require((dst/'Core/Src/acoustic_inference.c').is_file() and (dst/'Core/Inc/acoustic_inference.h').is_file(),'Missing inference backend')
    require((dst/'AI_Runtime'/LIB).is_file(),'Missing active runtime')
    require('q[1] > q[0]' in (dst/'Core/Src/acoustic_inference.c').read_text(),'INT8 decision rule differs from diagnostic argmax; do not compare inconsistent rules')
    data=render(raw)
    backup=root/'workspace'/'int8_hardware_backups'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');backup.mkdir(parents=True)
    # Save complete core, build configuration, generated runtime and actual linked build evidence.
    for name in ('Core','AI_Runtime'):
        shutil.copytree(dst/name,backup/name)
    for f in dst.iterdir():
        if f.is_file() and (f.name in ('.project','.cproject') or f.suffix in ('.ld','.ioc')):shutil.copy2(f,backup/f.name)
    for f in (dst/'Debug').glob('*'):
        if f.is_file() and f.suffix in ('.elf','.map','.list','.hex','.bin'):shutil.copy2(f,backup/f.name)
    for n in NAMES:shutil.copy2(app/n,dst/'Core'/('Src' if n.endswith('.c') else 'Inc')/n)
    # Exact runtime for selected model; preserve prior runtime in backup.
    for name in ('Inc','Lib'):
        shutil.copytree(runtime/name,dst/'AI_Runtime'/name,dirs_exist_ok=True)
    (dst/'Core/Src/acoustic_replay_fp32.c').write_text(data,encoding='utf-8')
    (dst/'Core/Src/acoustic_inference.c').write_text(BACKEND,encoding='utf-8')
    (dst/'Core/Inc/acoustic_inference.h').write_text(HEADER,encoding='utf-8')
    (dst/'Core/Src/acoustic_replay_int8.c').unlink()
    report={'scope':'prepared FP32 backend, not MCU validation','sample_count':N,'replay_bytes':len(raw),'replay_sha256':sha(raw),'decision':'diagnostic argmax, ties normal','model_header_sha256':sha((app/'network.h').read_bytes()),'runtime_sha256':sha((runtime/LIB).read_bytes()),'int8_backup':str(backup)}
    (base/'fp32_stai_export.json').write_text(json.dumps(report,indent=2)+'\n')
    print('FP32 backend installed | 50 samples | 390400 bytes');print('INT8 backup:',backup);print('Refresh, clean, build. Hardware execution not yet verified.')
if __name__=='__main__':
    try:main()
    except (ValueError,KeyError,OSError) as e:raise SystemExit('ERROR: '+str(e))
