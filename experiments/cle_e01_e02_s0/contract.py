"""Pure metadata gates. No platform, torch, or training imports."""
import argparse
import os
from pathlib import Path
from experiments.ls_ccrd_p_s0 import contract as t0, ROOT, T, read, digest, lf, sha, save, require

HERE = Path(__file__).resolve().parent
ERM='erm_s0'
ARMS=(ERM,)


def spec(arm):
    require(arm in ARMS, 'unknown arm')
    return HERE/(arm+'.json')


def lock(arm):
    return spec(arm).with_name(arm+'_lock.json')


def checkpoint_keys(r):
    folder = {20:'round_020/',30:'round_030/',40:''}[r]
    return {f'client_{c}.pt':f'checkpoints/{folder}client_{c}.pt' for c in range(4)}


def r20_core(p, steps):
    require(isinstance(steps,list) and len(steps)==4 and 240<=sum(steps)<=320 and
            all(type(v) is int and 0<=v<=80 and v%4==0 for v in steps),'R20 public counts')
    return 2*sum(81920*(s['full']+s['logits_grad'])+20*(1024+n)*s['full']+
                 k*128*s['logits_grad'] for s,n,k in zip(p['cost']['shapes'],p['cost']['audit'],steps))


def policy(arm, ready=False):
    p=read(spec(arm))
    ref=t0()
    require(p['arm']==arm and p['reference_lf']==lf(ROOT/'experiments/ls_ccrd_p_s0/formal.json')
            and p['auto_retry'] is False and p['primary_round']==40 and p['diagnostics_only']==[20,30]
            and all(p[k]==ref[k] for k in ('training','schedule','pairing'))
            and len(p['pairing'])==9,'T0 pairing')
    for k in ('initial_tensors','environment_except_uuid','expected_compute','delivery','cost','resources'):
        p[k]=ref[k]
    for k,v in ref['evaluation'].items():
        if k in ('batch','model_views','total','dev_sha256','manifest_sha256','row_order','source_ids',
                 'bootstrap','matrix_hash_u16_le','interval','metrics','fp32','tf32','deterministic','provenance'):
            require(p['evaluation'][k]==v,'evaluation '+k)
    for c,v in ref['fit'].items():
        require(all(p['fit'][c][k]==v[k] for k in ('identity','rows')), 'fit '+c)
    require(set(p['fit'])==set(ref['fit']), 'clients')
    if arm==ERM:
        require(p['method']=={'name':'ce'} and p['identification'] is None and
                p['auxiliary']==dict(stage1_core=0,identification_core=0)
                and p['expected_error_exposures']==[0]*4,'ERM')
    return p


def authorize(argv=None, *, admission=False):
    ap=argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--arm',choices=ARMS,required=True)
    ap.add_argument('--source_lock_sha256',required=True)
    ap.add_argument('--confirm_full',choices=['true'],required=True)
    a=ap.parse_args(argv)
    arm=a.arm
    require(lf(lock(arm))==a.source_lock_sha256,'lock hash')
    v=read(lock(arm))
    require(v['arm']==arm and v['launch_authorized'] is True and v['authorized_runs']==1
            and v['retry'] is False and (admission or os.name=='posix'),'LOCKED')
    files=v['files']
    required=[spec(arm),HERE/'__init__.py',T/'JTT5_S1_LOCK.json',
              ROOT/'experiments/ls_ccrd_p_s0/source_lock.json',HERE/'openi.py',HERE/'contract.py',HERE/'train.py',HERE/'accept.py',
              ROOT/'scripts/openi_ls_ccrd_p_s0.py',T/'PHASE3B_SOURCE_LOCK.json']
    require(all(q.relative_to(ROOT).as_posix() in files for q in required),'incomplete source lock')
    for k,h in files.items():
        q=(ROOT/k).resolve()
        require(q.is_relative_to(ROOT.resolve()) and lf(q)==h,'source drift '+k)
    for r in (T/'PHASE3B_SOURCE_LOCK.json',T/'JTT5_S1_LOCK.json',ROOT/'experiments/ls_ccrd_p_s0/source_lock.json'):
        for k,h in read(r)['files'].items():
            require(lf(ROOT/k)==h,'historical drift '+k)
    p=policy(arm,True)
    require(p['status']=='FROZEN','DRAFT')
    return p,a.source_lock_sha256
