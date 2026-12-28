"""CPU receipt admission, with no evaluation, checkpoint execution or automatic follow-up."""
import argparse
import io
import json
import tarfile
from pathlib import Path
import numpy as np
from .contract import (ARMS, require, read, lf, spec, sha, save, authorize, digest,
                       checkpoint_keys, r20_core)


def recovery(path, rec, p, *, validate_states=True):
    arm=p['arm']
    require(path.stat().st_size==rec['recovery_bytes'] and sha(path)==rec['recovery_sha256'],'Recovery hash')
    pins=dict(rec['artifacts_sha256'],**{'TRAINING_COMPLETE.json':rec['training_complete_sha256']})
    needed=set(p['pairing'])|{'TRAINING_COMPLETE.json','RUN_STARTED.json','config.resolved.json',
                             'metrics.csv','PHASE2B_ACTUAL_COMPUTE.json'}|set(rec['checkpoints'])
    require(needed<=set(pins),'missing artifacts')
    seen=set()
    with tarfile.open(path,'r|gz') as tar:
        for member in tar:
            require(member.name not in seen and (member.isfile() or member.isdir())
                    and '..' not in member.name.split('/') and not member.name.startswith('/'),'member')
            seen.add(member.name)
            if member.isdir():
                continue
            prefix='outputs/'+arm+'/'
            name=member.name.removeprefix(prefix)
            require(member.name.startswith(prefix) and member.size<128*2**20,'scope')
            raw=tar.extractfile(member).read()
            require(digest(raw)==pins.pop(name),name)
            if name=='TRAINING_COMPLETE.json':
                require(json.loads(raw)=={k:v for k,v in rec.items() if k not in
                    ('recovery_bytes','recovery_sha256','training_complete_sha256','recovery_verified')},'receipt')
            if name=='PHASE2B_ACTUAL_COMPUTE.json':
                require(json.loads(raw)==p['expected_compute'],'compute')
            if name=='LOADED_INITIALIZATION.json':
                require(json.loads(raw)==p['initial_tensors'],'I0')
            if name=='config.resolved.json':
                cfg=json.loads(raw)
                require(cfg['seed']==0 and cfg['train']==p['schedule'] and
                    cfg['stage5a']['arm']==arm and cfg['stage5a']['local_objective']==p['method']['name']
                    and cfg['method']['strict_fit_audit']['loader_seed']==20260909
                    and cfg['checkpoints']['load_dir'].endswith('/training_input/initial_states')
                    and cfg['checkpoints']['save_rounds']==[20,30] and cfg['checkpoints']['save_final']
                    and cfg['method']['communication']=='asymhfl_val' and
                    cfg['models']['names']==p['training']['architectures'],'runtime config')
            if name in rec['checkpoints'] and validate_states:
                import torch
                from experiments.tf_saci.stage5a_dev_inference import model_factory
                st=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
                with torch.device('meta'):
                    net=model_factory(rec['checkpoints'][name]['arch'])(num_classes=10)
                net.load_state_dict(st,strict=True,assign=True)
                require(all(t.dtype==torch.float32 and torch.isfinite(t).all().item()
                            for t in st.values() if t.is_floating_point()),'checkpoint')
                del net,st
    require(not pins,'Recovery incomplete')


def check_training(rec,p,key):
    from experiments.tf_saci.cr_btd import core_cost
    require(rec['status']=='training_complete_dev_pending' and rec['arm']==p['arm'] and
            rec['training_seed']==rec['partition_seed']==0 and rec['rounds']==40 and
            rec['source_lock_sha256']==key and rec['protocol_lf_sha256']==lf(spec(p['arm'])) and
            rec['input_pins']==p['inputs'] and rec['paired'] is True and rec['fresh_adam'] is True and rec['recovery_verified'] is True and
            all(rec[k]==p[k] for k in ('training','pairing','method','fit','identification','auxiliary','producer','bias','i0_files')) and
            rec['error_exposures']==p['expected_error_exposures'] and rec['actual_compute']==p['expected_compute']
            and 0<rec['training_seconds']<=rec['elapsed_before_pack_seconds']<p['delivery']['training_cutoff']
            and {k:v for k,v in rec['environment'].items() if k!='gpu_uuid'}==p['environment_except_uuid']
            and rec['environment']['gpu_uuid'] and all(rec['artifacts_sha256'][k]==h for k,h in p['pairing'].items()),
            'training identity')
    steps=rec['public_steps']
    first=rec['public_steps_r20']
    r20_core(p,first)
    r20_core(p,[n-b for n,b in zip(steps,first)])
    require(len(steps)==4 and rec['core_proxy_flops']==core_cost(steps)
            and rec['main_core']==sum(rec['core_proxy_flops'].values())
            and rec['complete_core']==rec['main_core']+sum(p['auxiliary'].values())
            and rec['public_upload_bytes']==3276800 and rec['merged_download_bytes']==5120*sum(steps),'cost')
    expected={}
    for r in (20,30,40):
        for c,name in enumerate(checkpoint_keys(r).values()):
            expected[name]=dict(round=r,client=c,arch=p['training']['architectures'][c],
                    sha256=rec['artifacts_sha256'][name],strict=True,finite=True,fp32=True)
    require(rec['checkpoints']==expected and rec['endpoints']=={
        f:expected[k]['sha256'] for f,k in checkpoint_keys(40).items()},'checkpoint identity')


def predictions(path,p,rec):
    arm=p['arm']
    ev=p['evaluation']
    with tarfile.open(path,'r:gz') as tar:
        names=['INFERENCE_RUN.json']+[f'{arm}/client_{i}.npz' for i in range(4)]
        require(sorted(tar.getnames())==sorted(names) and all(x.isfile() and x.size<8*2**20
                for x in tar.getmembers()),'prediction scope')
        m=json.load(tar.extractfile(names[0]))
        require(m['training_seed']==0 and m['round']==40 and m['environment']==rec['environment']
                and m['source_lock_sha256']==rec['source_lock_sha256']
                and m['training_complete_sha256']==rec['training_complete_sha256']
                and m['model_pins']=={arm:{'endpoints':rec['endpoints']}} and m['batch_size']==64
                and m['deterministic'] and m['fp32_tf32_disabled'] and m['row_order']==ev['row_order']
                and m['dev_manifest_sha256']==ev['manifest_sha256'],'Dev identity')
        for name in names[1:]:
            raw=tar.extractfile(name).read()
            require(digest(raw)==m['outputs'][arm][Path(name).name],'prediction hash')
            with np.load(io.BytesIO(raw),allow_pickle=False) as z:
                for k,shape in [('clean',(1000,1)),('corrupted',(1000,15))]:
                    require(z[k].shape==shape and z[k].dtype==np.bool_,k)
                grid=z['grid']
                require(grid.shape==(1000,15,10) and grid.dtype==np.float32 and
                    np.isfinite(grid).all() and grid.min()>=0 and grid.max()<=1 and
                    np.allclose(grid.sum(-1),1,rtol=0,atol=1e-5),'grid')


def admit(folder,p,key):
    arm=p['arm']
    prefix='cle_'+arm+'_'
    status,log,archive,dev,proof=[folder/(prefix+x) for x in
        ('STATUS.json','TRAIN.log','recovery_outputs.tar.gz','predictions.tar.gz','INFER.json')]
    require(not (folder/(prefix+'HOLD.json')).exists(),'HOLD')
    rec=read(status)
    check_training(rec,p,key)
    recovery(archive,rec,p)
    inf=read(proof)
    require(inf['status']=='pending_cpu' and inf['training_status_sha256']==sha(status)
            and inf['log_sha256']==sha(log) and inf['predictions_sha256']==sha(dev)
            and all(inf[k]['pid']==rec['pid'] and inf[k]['device']==0 and
                inf[k]['uuid']==rec['environment']['gpu_uuid'] for k in ('before','after'))
            and inf['before_final_upload']<p['delivery']['final_guard'],'handoff')
    predictions(dev,p,rec)
    return dict(status='RECEIPTS_VERIFIED',arm=arm,training_seed=0,round=40,
                archive=sha(archive),source_lock=key,training_complete=rec['training_complete_sha256'],
                checkpoints={f:rec['artifacts_sha256'][k] for f,k in checkpoint_keys(40).items()},
                public_steps=rec['public_steps_r20'],returns={x.name:sha(x) for x in (status,log,archive,dev,proof)},
                scientific_evidence=False)


if __name__=='__main__':
    import os,sys
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    # No train entry is called by local admission.
    folder=Path(sys.argv[1])
    p,key=authorize(sys.argv[2:],admission=True)
    save(folder.parent/(p['arm']+'_ACCEPTANCE.json'),admit(folder,p,key))
