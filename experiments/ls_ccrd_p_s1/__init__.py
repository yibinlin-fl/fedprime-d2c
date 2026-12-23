"""Independent LS-CCRD P arm. The original M2 implementation stays read-only."""
from pathlib import Path
import json
import hashlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = ROOT/'experiments/tf_saci'
ARM = 'ls_ccrd_p_s1'
PREFIX = 'cle_'+ARM
CANDIDATE = HERE/'candidate.json'
SPEC = HERE/'formal.json'
LOCK = HERE/'source_lock.json'
JTT = 'jtt5_s1'
DEV = ROOT/'docs/research/status/CLE_HFL_EVALUATION_V1_ZH.md'

def require(condition, why):
    if not condition:
        raise ValueError(why)

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
        return h.hexdigest()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def lf(path):
    return digest(path.read_bytes().replace(b'\r\n', b'\n'))

def save(path, obj):
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist())
        f.write('\n')

def contract():
    p=read(SPEC)
    require(p['status']=='FROZEN' and p['rules']==read(HERE/'rules.json') and p['rules']['status']=='FROZEN'
            and lf(CANDIDATE)==p['reviewed_candidate_lf'] and p['arm']==ARM and p['bias']['definition']['anchor']=='gamma09_A2_20_P'
            and p['method']==dict(name='ssa_poe_cached',strength=.5,poe_weight=1)
            and p['training']['gamma']==.9 and p['training']['rounds']==40 and len(p['pairing'])==9
            and p['evaluation_v1']==lf(DEV),'arm drift')
    return p
