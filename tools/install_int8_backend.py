"""Install an INT8 smoke-test backend from locally generated STAI artifacts."""
import argparse, hashlib, json, math, re, shutil, struct
from pathlib import Path
from datetime import datetime
N, D = 50, 1952
SCALE, ZERO = 0.053478434681892395, -19

def sha(b): return hashlib.sha256(b).hexdigest()
def require(ok, msg):
    if not ok: raise ValueError(msg)
def quantize(x):
    require(math.isfinite(x), 'Non-finite feature')
    q = round(x / SCALE) + ZERO
    return max(-128, min(127, q)), not -128 <= q <= 127

def replay(raw, m):
    require(len(raw)==N*D*4 and m['shape']==[N,61,32], 'Replay size/shape mismatch')
    require(m['binary_sha256']==sha(raw), 'Replay SHA256 mismatch')
    require(len(m['samples'])==N, 'Incorrect sample count')
    labels=[]
    for i,r in enumerate(m['samples']):
        require(r['sample_index']==i and r['feature_sha256']==sha(raw[i*D*4:(i+1)*D*4]), f'Invalid sample {i}')
        require(r['label'] in (0,1), 'Unexpected label')
        labels.append(r['label'])
    require(labels.count(0)==labels.count(1)==25, 'Replay not balanced')
    q=bytearray(); clipped=0
    for (x,) in struct.iter_unpack('<f',raw):
        v,c=quantize(x); q.append(v & 255); clipped+=c
    return bytes(q), clipped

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

#define REPLAY_COUNT 50U
#define REPLAY_WIDTH 1952U
_Static_assert(STAI_NETWORK_IN_NUM == 1 && STAI_NETWORK_OUT_NUM == 1, "Unexpected model I/O");
_Static_assert(STAI_NETWORK_IN_1_SIZE_BYTES == REPLAY_WIDTH && STAI_NETWORK_OUT_1_SIZE_BYTES == 2, "Not the expected INT8 model");
_Static_assert(STAI_NETWORK_ACTIVATIONS_NUM == 1, "Unexpected activation count");
extern const int8_t ac_replay_int8[REPLAY_COUNT][REPLAY_WIDTH];
STAI_NETWORK_CONTEXT_DECLARE(ac_network, STAI_NETWORK_CONTEXT_SIZE)
static uint8_t activations[STAI_NETWORK_ACTIVATION_1_SIZE_BYTES] __attribute__((aligned(32)));
static stai_ptr acts[1] = { (stai_ptr)activations };
static stai_ptr inputs[STAI_NETWORK_IN_NUM], outputs[STAI_NETWORK_OUT_NUM];
static bool initialized = false;
/* Debugger evidence; stage 6 is ready, 7 is running, 8 is successful. */
volatile uint32_t ac_ai_stage = 0, ac_ai_success = 0, ac_ai_failures = 0;
volatile int32_t ac_ai_rc = 0;
volatile int8_t ac_ai_raw_scores[REPLAY_COUNT][2];
volatile uint8_t ac_ai_valid[REPLAY_COUNT];
volatile float ac_ai_last_score = 0.0f;
static bool check(stai_return_code rc) {
    ac_ai_rc = (int32_t)rc;
    if (rc != STAI_SUCCESS) { ac_ai_failures++; return false; }
    return true;
}
bool AcousticInference_Init(void) {
    if (initialized) return true;
    stai_size ni = 0, no = 0;
    ac_ai_stage = 1;
    if (!check(stai_runtime_init())) return false;
    ac_ai_stage = 2;
    if (!check(stai_network_init(ac_network))) return false;
    ac_ai_stage = 3;
    if (!check(stai_network_set_activations(ac_network, acts, STAI_NETWORK_ACTIVATIONS_NUM))) return false;
    ac_ai_stage = 4;
    if (!check(stai_network_get_inputs(ac_network, inputs, &ni))) return false;
    if (ni != 1 || inputs[0] == NULL) { ac_ai_failures++; return false; }
    ac_ai_stage = 5;
    if (!check(stai_network_get_outputs(ac_network, outputs, &no))) return false;
    if (no != 1 || outputs[0] == NULL) { ac_ai_failures++; return false; }
    ac_ai_stage = 6;
    initialized = true;
    return true;
}
AcousticModel_t AcousticInference_GetModel(void) { return AC_MODEL_INT8; }
bool AcousticInference_Run(uint32_t sample_index, float *anomaly_score, AcousticClass_t *classification) {
    if (!initialized || sample_index >= REPLAY_COUNT || !anomaly_score || !classification) { ac_ai_failures++; return false; }
    ac_ai_valid[sample_index] = 0;
    ac_ai_stage = 7;
    memcpy(inputs[0], ac_replay_int8[sample_index], REPLAY_WIDTH);
    if (!check(stai_network_run(ac_network, STAI_MODE_SYNC))) return false;
    const int8_t *q = (const int8_t *)outputs[0];
    float score = ((int32_t)q[1] - STAI_NETWORK_OUT_1_ZERO_POINT) * STAI_NETWORK_OUT_1_SCALE;
    *anomaly_score = score;
    *classification = DECISION ? AC_CLASS_ANOMALY : AC_CLASS_NORMAL;
    ac_ai_raw_scores[sample_index][0] = q[0];
    ac_ai_raw_scores[sample_index][1] = q[1];
    ac_ai_last_score = score;
    ac_ai_valid[sample_index] = 1;
    ac_ai_success++;
    ac_ai_stage = 8;
    return true;
}
'''

def render_data(q):
    lines=['#include <stdint.h>', 'const int8_t ac_replay_int8[50][1952] __attribute__((aligned(4))) = {']
    for i in range(N):
        vals=[b if b<128 else b-256 for b in q[i*D:(i+1)*D]]
        lines.append('  {')
        for j in range(0,D,32): lines.append('    '+','.join(map(str,vals[j:j+32]))+',')
        lines.append('  },')
    lines.append('};'); return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--project', type=Path); p.add_argument('--self-test', action='store_true'); p.add_argument('--threshold', type=float); a=p.parse_args()
    if a.self_test:
        assert quantize(0)==(-19,False)
        assert quantize(100)==(127,True) and quantize(-100)==(-128,True)
        raw=b''.join(struct.pack('<f',i/100)*D for i in range(N))
        m={'shape':[N,61,32],'binary_sha256':sha(raw),'samples':[{'sample_index':i,'label':i%2,'feature_sha256':sha(raw[i*D*4:(i+1)*D*4])} for i in range(N)]}
        q,c=replay(raw,m); assert len(q)==97600 and not c
        try: replay(raw[:-1]+b'X',m)
        except ValueError: pass
        else: raise AssertionError('corruption accepted')
        assert render_data(q).count('  },')==50
        print('Installer self-test PASS (synthetic replay only)'); return
    require(a.project is not None,'Specify --project with active CubeIDE location')
    root=Path(__file__).resolve().parents[1]; dst=a.project.resolve(); src=root/'ai_studio/INT8'
    base=root/'dataset/processed/benchmark_replay'; raw=(base/'features_fp32.bin').read_bytes(); m=json.loads((base/'feature_manifest.json').read_text(encoding='utf-8-sig'))
    q,clipped=replay(raw,m)
    for name in ('network.c','network_data.c','network.h','network_data.h','network_details.h'):
        target=dst/'Core'/('Src' if name.endswith('.c') else 'Inc')/name
        require(target.is_file() and target.read_bytes()==(src/'AI/App'/name).read_bytes(), f'Active generated file missing/different: {target}')
    lib=Path('Lib/NetworkRuntime1210_CM4_GCC.a'); require((dst/'AI_Runtime'/lib).is_file() and (dst/'AI_Runtime'/lib).read_bytes()==(src/'Middlewares/ST/AI'/lib).read_bytes(), 'Active runtime missing/different')
    h=(dst/'Core/Inc/network.h').read_text(); require('"int8_cnn_v1"' in h and '0.053478434681892395f' in h and re.search(r'STAI_NETWORK_IN_1_ZERO_POINT\s+\(-19\)',h), 'Unexpected INT8 model signature or quantization')
    require((dst/'AI_Runtime/Inc/stai.h').is_file(),'Missing STAI include files')
    c=dst/'Core/Src/acoustic_inference.c'; hdr=dst/'Core/Inc/acoustic_inference.h'; data=dst/'Core/Src/acoustic_replay_int8.c'
    require(c.is_file() and hdr.is_file(),'Missing original inference files')
    require(a.threshold is None or (math.isfinite(a.threshold) and 0<=a.threshold<=1),'Threshold must be in [0,1]')
    rule='q[1] > q[0]' if a.threshold is None else f'score >= {format(a.threshold,".17g")}f' if a.threshold not in (0,1) else f'score >= {a.threshold:.1f}f'
    # Backup outside compiled sources; never overwrite earlier evidence.
    backup=root/'workspace'/'int8_backend_backups'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); backup.mkdir(parents=True)
    for f in (c,hdr,data):
        if f.exists(): shutil.copy2(f,backup/f.name)
    c.write_text(BACKEND.replace('DECISION',rule),encoding='utf-8'); hdr.write_text(HEADER,encoding='utf-8'); data.write_text(render_data(q),encoding='utf-8')
    out=base/'features_int8_stai.bin'; out.write_bytes(q)
    report={'scope':'prepared INT8 backend, not MCU validation','project':str(dst),'source_sha256':sha(raw),'int8_sha256':sha(q),'sample_count':N,'size_bytes':len(q),'clipped_values':clipped,'rounding':'nearest ties-to-even then saturate','decision':'diagnostic argmax' if a.threshold is None else 'explicit score threshold','threshold':a.threshold,'backup':str(backup)}
    (base/'int8_stai_export.json').write_text(json.dumps(report,indent=2)+'\n')
    print('INT8 backend installed | 50 samples | 97600 bytes')
    print('Clipped values:',clipped,'| Decision:',report['decision'])
    print('Backup:',backup); print('Refresh, clean and build in CubeIDE. Hardware execution not yet verified.')

if __name__=='__main__':
    try: main()
    except (ValueError,OSError,KeyError) as e: raise SystemExit(f'ERROR: {e}')
