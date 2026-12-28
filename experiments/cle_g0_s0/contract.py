"""Frozen S0 contracts. One planned manual run per arm, no automatic retry."""
import argparse
import os
from pathlib import Path
from experiments.cle_e01_e02_s0.contract import (
    ROOT,T,require,read,digest,sha,lf,save,checkpoint_keys,r20_core,policy as reference
)
HERE=Path(__file__).resolve().parent
ERM='erm_g0_s0'
CCRD='ccrd_g0_s0'
PRODUCER='ccrd_g0_s1'
ARMS=(ERM,CCRD)

def spec(arm):
    require(arm in ARMS,'unknown arm')
    return HERE/(arm+'.json')

def lock(arm):
    return spec(arm).with_name(arm+'_lock.json')

def identity(p):
    arm=p['arm']
    require(arm in ARMS and p['identification'] is None and 'mask' not in p,'arm/mask')
    tr=p['training']
    for k,n in dict(partition_seed=0,training_seed=0,binding_seed=2,alpha=1,rho=.5,gamma=0,
                    fit_loader_seed=20260909,rounds=40).items():
        require(tr[k]==n and type(tr[k]) in (int,float),'scenario '+k)
    require(tr['artificial_binding'] is False and tr['map']=='Moderate Map2 diagnostic only','binding')
    require(set(p['inputs'])==({'gate','train','dev'} | ({'bias'} if arm==CCRD else set())),'input scope')
    if arm==ERM:
        require(p['method']=={'name':'ce'} and p['producer'] is None and p['bias'] is None,'ERM isolation')
    else:
        require(p['producer']==PRODUCER and p['bias'] is not None
                and p['method']==dict(name='ssa_poe_cached',strength=.5,poe_weight=1),'M2 identity')

def policy(arm):
    p=read(spec(arm))
    require(p['arm']==arm and p['training_contract']=='FIXED_R40' and p['status']=='FROZEN'
            and p['launch_authorized'] is True and type(p['allowed_runs']) is int and p['allowed_runs']==1
            and p['auto_retry'] is False and p['review_required'] is False
            and p['technical_hold_on_mismatch'] is True,'release policy')
    identity(p)
    ref=reference('erm_s0')
    v=read(T/'v012_next_s1.json')
    g=v['gamma0']
    require(p['training']==dict(ref['training'],gamma=0,artificial_binding=False,
           map='Moderate Map2 diagnostic only',initialization='Gate1 only four whitelist initial_states members, never use .9 train or cache',
           train_manifest_sha256=g['manifest_sha256'],input_archive_sha256=g['sha256']),'S0 training')
    for k in ('schedule','initial_tensors','fit','evaluation','environment_except_uuid',
              'resources','delivery','expected_compute','cost','expected_error_exposures','auxiliary'):
        require(p[k]==ref[k],k)
    require(p['primary_round']==40 and p['diagnostics_only']==[20,30] and
            p['inputs']['gate']['sha256']==ref['training']['input_archive_sha256'] and
            p['inputs']['train']['sha256']==g['sha256'] and
            p['inputs']['dev']['sha256']==ref['evaluation']['dev_sha256'],'artifacts')
    require(set(p['i0_files'])=={f'initial_states/client_{c}.pt' for c in range(4)},'I0')
    if arm==CCRD:
        require(p['bias']==v['arms'][PRODUCER]['bias'] and p['inputs']['bias']['sha256']==p['bias']['sha256']
                and p['fallback']==[3,0,12,0],'producer pins')
    expected=ref['pairing'].copy()
    expected.update({k:h for k,h in g['pixel_traces'].items() if k.startswith('audit_trace_')})
    expected['local_batch_trace.jsonl']=p['replay_private']
    require(len(expected)==9 and p['pairing']==expected and all(len(h)==64 for h in expected.values()),'traces')
    return p

def verify(arm):
    p=policy(arm)
    record=read(lock(arm))
    require(record['arm']==arm and record['launch_authorized'] is True
            and record['base']=='71abd7a134bbf47577c5e0477a53ce249ad7ecbf'
            and type(record['authorized_runs']) is int and record['authorized_runs']==1
            and record['retry'] is False,'release lock')
    parent=ROOT/'experiments/cle_e01_e02_s0/erm_s0_lock.json'
    require(lf(parent)=='ce9fece9d522843b15b4a90041462475e0841ada1351b19f70c228492d78dec8','E01 reference')
    needed=set(read(parent)['files'])|{parent.relative_to(ROOT).as_posix()}
    needed.update((HERE/f).relative_to(ROOT).as_posix() for f in
                  ('__init__.py','contract.py','inputs.py','train.py','openi.py','accept.py',arm+'.json'))
    require(set(record['files'])==needed,'source inventory')
    for path,h in record['files'].items():
        f=(ROOT/path).resolve()
        require(f.is_relative_to(ROOT.resolve()) and lf(f)==h,'source drift '+path)
    return p

class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace,self.dest,None) is not None:
            parser.error('duplicate '+option_string)
        setattr(namespace,self.dest,values)

def authorize(argv=None,*,admission=False):
    ap=argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--arm',required=True,action=Once,choices=ARMS)
    ap.add_argument('--source_lock_sha256',required=True,action=Once)
    ap.add_argument('--confirm_full',choices=['true'],required=True,action=Once)
    a=ap.parse_args(argv)
    require(lf(lock(a.arm))==a.source_lock_sha256,'lock hash')
    require(admission or os.name=='posix','cloud platform required')
    return verify(a.arm),a.source_lock_sha256
