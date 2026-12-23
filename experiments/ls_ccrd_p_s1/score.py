"""Offline CPU only. Future usage: python -B -m experiments.ls_ccrd_p_s1.score HOME NEW_DIR"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import sys
import tarfile
import re
import numpy as np

from fedprime.utils.eval_resume import EvaluationGuard
from . import (ROOT, ARM, JTT, SPEC, LOCK, PREFIX, Path, sha, lf, read, save, require, digest, json)
from .decision import decide, competition, cells, LEVELS, FIELDS, validate_counts
from ..tf_saci import v012_next_stats as stats
from ..tf_saci.cr_btd import core_cost
from ..tf_saci.external_s1_stats import history, tr, KEYS, active_scores
from scripts.openi_ls_ccrd_p_s1 import verify_sources


def references(d,p):
    require(__debug__,'assertions required')
    ev=p['evaluation']
    for k in ('source_ids','manifest_sha256','row_order','bootstrap','metrics','draws_file_sha256',
              'training_acceptance','phase3a_receipt','results_sha256','history_bundle_sha256'):
        require(ev[k]==tr.EV[k],k)
    hist=d.parent/'phase3a_cloud_eval_20261212'
    prev,raw=history(ROOT.parents[1],hist)
    w=raw['source_multiplicities']
    h=stats.validate_draws(w)
    old=read(tr.PRIOR/'GRID_DSA_DIAGNOSTIC.json')
    y,binding=tr.dev(ROOT.parent/'tf_saci_cc_mix_stage1_20261201/internal_dev',old)
    home=d.parent/'cle_v012_next_20261221/results_2'
    path=home/'V012_RESULTS.json'
    require(sha(path)==p['jtt5_results'],'reference report')
    v=read(path)
    require(v['technical']=='PASS' and v['bootstrap_sha256']==h==ev['matrix_hash_u16_le']
            and v['draws_sha256']==sha(home/'DRAWS.npz') and v['response_keys']==KEYS,'reference draws')
    inf=v['prediction_receipts']['recovery_dev']['inference']
    folder=home/'recovery_dev'
    require(inf==read(folder/'INFERENCE_RUN.json') and inf['row_order']==ev['row_order']
            and inf['model_pins'][JTT]['endpoints']==v['training'][JTT]['endpoints']
            and inf['dev_manifest_sha256']==ev['manifest_sha256'] and inf['round']==40,'JTT5')
    for key,pin in inf['outputs'][JTT].items():
        require(sha(folder/JTT/key)==pin,'JTT-5 file')
    with np.load(home/'DRAWS.npz',allow_pickle=False) as a:
        require(np.array_equal(w,a['source_multiplicities']),'draw order')
        for name in ('m2','m0'):
            for k in ev['metrics']:
                for suffix in ('','_clients'):
                    key=name+'_'+k+suffix
                    require(np.array_equal(a[key],raw[key]),key)
    return hist,prev,home,v,w,y,binding,old['operator_order']


def archived(hist,prev,home,v,y,binding,ev):
    methods={}
    with np.load(home/'DRAWS.npz',allow_pickle=False) as a:
        for n in ev['references']:
            folder=home/'recovery_dev' if n==JTT else hist/'analysis_seed1/predictions'
            grid,_,_=active_scores(folder,n,read(folder/'INFERENCE_RUN.json'))
            pred=grid.argmax(-1)
            hit=pred==y[None,:,None]
            counts=a[n+'_ABC_net']
            require(np.array_equal(counts,tr.counts(pred,y,binding,hit)),'historic pairing')
            methods[n]=dict(arm=n,levels=v['methods'][n],point=prev[n][0] if n in prev else None,
                            counts=counts,correct=hit,pred=pred,response=a[n+'_responses'],
                            draws={k:a[n+'_'+k] for k in ev['metrics']},
                            clients=[{k:a[n+'_'+k+'_clients'][c] for k in ev['metrics']} for c in range(4)])
    return methods


def train_status(r,p):
    require(r['status']=='training_complete_dev_pending' and r['rounds']==40 and r['paired'] and r['fresh_adam']
            and r['training_seed']==1 and r['partition_seed']==0 and r['source_lock_sha256']==lf(LOCK)
            and r['protocol_lf_sha256']==lf(SPEC) and r['bias_sha256']==p['bias']['sha256']
            and all(r[k]==p[k] for k in ('arm','training','fit','method','pairing'))
            and r['actual_compute']==p['expected_compute'] and r['environment']['gpu_uuid']
            and {k:v for k,v in r['environment'].items() if k!='gpu_uuid'}==p['environment_except_uuid']
            and 0<r['training_seconds']<=r['elapsed_before_pack_seconds']<p['delivery']['training_cutoff']
            and np.shape(r['routing'])==(40,4) and np.isfinite(r['routing']).all(),'training')
    a=r['artifacts_sha256']
    require(all(a[k]==h for k,h in p['pairing'].items()) and len(r['checkpoints'])==12,'pairing')
    for rnd,prefix in ((20,'round_020/'),(30,'round_030/'),(40,'')):
        for c,arch in enumerate(p['training']['architectures']):
            name=f'client_{c}.pt'
            key='checkpoints/'+prefix+name
            require(r['checkpoints'][key]==dict(round=rnd,client=c,arch=arch,sha256=a[key],
                    strict=True,finite=True,fp32=True) and re.fullmatch('[a-f0-9]{64}',a[key]),key)
            if rnd==40:
                require(a[key]==r['endpoints'][name],'endpoint')
    steps=r['public_steps']
    require(len(steps)==4 and 480<=sum(steps)<=640 and r['public_upload_bytes']==3276800
            and r['merged_download_bytes']==sum(steps)*5120 and r['core_proxy_flops']==core_cost(steps)
            and r['main_core']==sum(core_cost(steps).values()),'budget')
    rec={k:z for k,z in r.items() if k not in ('training_complete_sha256','recovery_bytes','recovery_sha256','recovery_verified')}
    require(digest((json.dumps(rec,indent=2,allow_nan=False)+'\n').encode())==r['training_complete_sha256']
            and r['recovery_verified'] and r['recovery_bytes']>0 and re.fullmatch('[a-f0-9]{64}',r['recovery_sha256']),'Recovery')


def receive(d,out,p):
    def src(s):
        return d/'returns'/(PREFIX+'_'+s)
    require(not src('HOLD.json').exists(),'HOLD received')
    r,end=read(src('STATUS.json')),read(src('INFER.json'))
    train_status(r,p)
    bundle=src('predictions.tar.gz')
    require(end['status']=='pending_cpu' and end['predictions_sha256']==sha(bundle)
            and end['training_status_sha256']==sha(src('STATUS.json')) and end['log_sha256']==sha(src('TRAIN.log'))
            and 0<end['before_final_upload']<p['delivery']['final_guard']
            and all(z['pid']==r['pid'] and z['uuid']==r['environment']['gpu_uuid'] and z['device']==0
                    for z in (end['before'],end['after'])),'handoff')
    expected={'INFERENCE_RUN.json'}|{f'{ARM}/client_{c}.npz' for c in range(4)}
    with tarfile.open(bundle,'r|gz') as t:
        for m in t:
            require(m.isfile() and m.name in expected and 0<m.size<4*2**20,'prediction member')
            expected.remove(m.name)
            path=out/m.name
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:
                f.write(t.extractfile(m).read())
    require(not expected,'inventory')
    ev=p['evaluation']
    inf=read(out/'INFERENCE_RUN.json')
    require(inf['row_order']==ev['row_order'] and inf['dev_manifest_sha256']==ev['manifest_sha256']
            and inf['batch_size']==64 and inf['fp32_tf32_disabled'] and inf['deterministic']
            and inf['round']==40 and inf['training_seed']==1 and set(inf['outputs'])=={ARM}
            and inf['model_pins']=={ARM:{'endpoints':r['endpoints']}}
            and all(inf[k]==r[k] for k in ('training_complete_sha256','source_lock_sha256','environment')),'Dev')
    g,c,b=active_scores(out,ARM,inf)
    require(g.shape==(4,1000,15,10) and c.shape==(4,1000) and b.shape==(4,1000,15)
            and g.size//10+c.size+b.size==ev['total']==124000,'views')
    return r,end,inf


def validated_pair(left,right,y,binding,w,raw):
    pair=stats.compare(left,right,y,binding,w)
    sides=(left,right)
    pair['reference_A']=[m['levels']['overall']['A'] for m in sides]
    pair['reference_counts']=[{level:{k:m['levels'][level][k] for k in FIELDS}
                               for level in LEVELS} for m in sides]
    validate_counts(pair)
    both=left['correct'] & right['correct']
    source=[]
    for i,m in enumerate(sides):
        common=tr.counts(m['pred'],y,binding,both)[:,:,:3]
        raw[right['arm']+'_common_'+m['arm']]=common
        for cube,levels in ((m['counts'][:,:,:3],pair['reference_counts'][i]),(common,pair['common_correct'][i])):
            require(cube.shape==(4,1000,3) and cube.dtype.kind in 'iu' and
                    (cube>=0).all() and (cube<=126).all() and
                    (cube[:,:,2]<=cube[:,:,1]).all() and (cube[:,:,1]<=cube[:,:,0]).all(),'source A/B/C')
            for j,level in enumerate(LEVELS):
                totals=cube[j].sum(0) if j<4 else cube.sum((0,1))
                require(totals.tolist()==[levels[level][k] for k in FIELDS[:3]],'source totals')
            source.append(cube[:,:,0].astype(np.int64))
    a,k,b,h=source
    require(np.array_equal(k,h) and (np.maximum(0,a+b-126)<=k).all() and (k<=np.minimum(a,b)).all(),
            'source intersection')
    return pair


def run(d,out):
    lock,p=verify_sources(lf(LOCK))
    require(lock['launch_authorized'] and p['status']=='FROZEN','unapproved execution')
    guard=EvaluationGuard(out/'CPU.jsonl',gpu=False)
    guard.set_phase('admit')
    r,end,inf=receive(d,out,p)
    hist,prev,home,v,w,y,binding,names=references(d,p)
    ev=p['evaluation']
    methods=archived(hist,prev,home,v,y,binding,ev)
    guard.set_phase('V1 paired')
    left=stats.score_accepted(out,ARM,inf,y,names,binding,w,guard)
    pairs={}
    raw=dict(source_multiplicities=w,counts=left['counts'],responses=left['response'])
    for k in ev['metrics']:
        raw[k]=left['draws'][k]
        raw[k+'_clients']=np.stack([c[k] for c in left['clients']])
    for n,right in methods.items():
        guard.observe()
        pairs[n]=validated_pair(left,right,y,binding,w,raw)
    detail=cells(left['point'],methods['m2']['point'],binding,names,pairs['m2']['delta']['overall']['dsa']['delta'])
    cost=v['training'][JTT].get('complete_core')
    comp=competition(pairs[JTT],r.get('main_core'),cost)
    verdict=decide(pairs['m2'],pairs['m0'],technical_ok=True)
    methods[ARM]=left
    np.savez_compressed(out/'DRAWS.npz',**raw)
    save(out/'RESULTS.json',dict(technical='HOLD' if verdict['status']=='TECHNICAL_HOLD' else 'PASS',
         evidence=[r,end,inf],levels={n:m['levels'] for n,m in methods.items()},point=left['point'],
         pairs=pairs,decision=verdict,cells=detail,competition=comp,jtt_complete_core=cost,
         historical_core=v['historical_core'],reference_sha256=p['jtt5_results'],reference_draws=v['draws_sha256'],
         response_keys=KEYS,dev=ev,draws_sha256=sha(out/'DRAWS.npz'),resources=guard.summary()))


if __name__=='__main__':
    d,out=map(Path,sys.argv[1:])
    out.mkdir(parents=True,exist_ok=False)
    try:
        run(d,out)
    except Exception as e:
        save(out/'HOLD.json',dict(status='TECHNICAL_HOLD',error=repr(e)))
        raise
