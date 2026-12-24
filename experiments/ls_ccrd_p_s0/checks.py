"""Read existing assets. CPU-only synthetic logits, sampler replay, mocked uploads."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import json
import sys
import time
import tempfile
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from . import ARM, PREFIX, SPEC, LOCK, T, ROOT, Path, lf, sha, digest, read, save, require
from . import train
from ..ls_ccrd_p_s1.replay import objective
from ..ls_ccrd_p_s1.train import load
from fedprime.methods.rahfl_asymhfl import AsymHFLExperiment
from fedprime.utils.env import seed_everything
from scripts import openi_ls_ccrd_p_s0 as cloud


def check(d):
    require(__debug__, 'enable assertions')
    torch.set_num_threads(1)
    lock,p = cloud.verify_sources(lf(LOCK))
    assert lock['launch_authorized'] is False and lock['authorized_runs']==0
    for h,reason in [(lf(LOCK),'LOCKED'),('0'*64,'lock identity')]:
        try:
            cloud.authorize(['--arm',ARM,'--source_lock_sha256',h,'--confirm_full','true'])
        except ValueError as exc:
            assert str(exc)==reason
        else:
            raise AssertionError('unexpected authorization')
    local = ROOT.parent
    t0 = local/'tf_saci_cross_client_phase2b_20261211'
    acc = t0/'PHASE2B_TRAINING_ACCEPTANCE.json'
    assert sha(acc)==p['phase2b_acceptance']
    a = read(acc)
    m = a['training_arms']['m2']
    assert a['status']=='TRAINING_PAIR_ACCEPTED'
    assert m['pairing_sha256']==a['training_arms']['m1']['pairing_sha256']==p['pairing']
    assert m['archive_sha256']==p['historical_m2'] and a['post_load_initialization']==p['initial_tensors']
    assert {k:v for k,v in m['runtime']['environment'].items() if k!='gpu_uuid'}==p['environment_except_uuid']
    assert m['runtime']['actual_compute']==p['expected_compute']
    checks=d/'checks'
    checks.mkdir(exist_ok=True)
    work=Path(tempfile.mkdtemp(dir=checks,prefix='cpu_'))
    base=local/'tf_saci_gate1_pilot_20261125'
    inp=base/'openi_input_verified'
    s1=d.parent/'ls_ccrd_p_s1_20261223'
    files=[(base/cloud.job.TRAIN_ARCHIVE,p['training']['input_archive_sha256']),
           (d.parent/'phase3a_cloud_eval_20261212/inputs'/cloud.dev.DEV,p['evaluation']['dev_sha256']),
           (s1/'inputs'/p['bias']['file'],p['bias']['sha256'])]
    assets=[]
    for path,h in files:
        assert sha(path)==h,path
        assets.append(dict(path=str(path),bytes=path.stat().st_size,sha256=h))
    assert read(next((s1/'returns').glob('*STATUS.json')))['bias_sha256']==files[2][1]
    side=work/'side'
    cloud.job.unpack_sidecar(files[-1][0],side,[f'client_{c}.npz' for c in range(4)],files[-1][1])
    cfg=train.verified_config(inp,work,'cpu',p)
    # Compare against the exact T0 input configuration before resolving run paths.
    from ..tf_saci.cross_client_phase2a_train import prepare_experiment
    cache=local/'tf_saci_cross_client_phase2a_20261210/full_acceptance_20261210'
    receipt=cache/'PHASE2A_CACHE_RECEIPT.json'
    assert sha(receipt)==read(T/'cross_client_phase2b_protocol.json')['frozen']['cache_receipt_sha256']
    with patch('experiments.tf_saci.cross_client_phase2a_train.Phase2Experiment',
               side_effect=lambda config,data,milestone:config):
        expected=prepare_experiment(inp,cache,sha(receipt),'m2',work,'cpu')
    expected['stage5a']['arm']=ARM
    assert cfg==expected
    init=read(local/'tf_saci_stage5a_20261208/ASSET_MANIFEST.json')['seed0_regenerated_initialization']
    for key,item in init.items():
        assert sha(inp/'initial_states'/f'client_{key}.pt')==item['file_sha256']
        assert item['original']==item['generated']==p['initial_tensors'][key]
    audit25=read(s1/'checks/BIAS.json')
    original=d.parent/'ls_ccrd_cpu_20261223'
    assert sha(d.parent/'ls_ccrd_postprocess_20261223/summary.json')==p['bias']['definition']['post']
    assert lf(T/'cross_client_phase2a_bias.py')==p['bias']['definition']['implementation']
    origin=dict(lock=sha(original/'scores.lock.json'),graphs=sha(original/'graphs.json'),
                inputs=sha(original/'inputs.json'),scores=[sha(original/f'score_gamma09_25_{c}.npz') for c in range(4)])
    assert origin==audit25['origins']
    for obj,key in [(origin,'input_sha256'),(p['bias']['definition'],'contract_sha256')]:
        assert digest(json.dumps(obj,sort_keys=True,separators=(',',':')).encode())==p['bias'][key]
    adapter=train.ReplicationData(inp,side,p,work)
    private,audit,_=adapter.loaders(cfg)
    clients=[]
    for c,loader in enumerate(private):
        view=adapter.views[c]
        args=(c,np.asarray(loader.dataset.indices),view.sources,view.labels)
        old=cache/f'm2/client_{c}.npz'
        assert sha(old)==read(receipt)['caches']['m2/'+old.name]['sha256']
        try:
            load(old,*args,p)
        except ValueError as exc:
            assert str(exc)=='cache hash'
        else:
            raise AssertionError('accepted 20D cache')
        tab=adapter.tables[c]
        ce=objective(adapter,c,tab)
        with np.load(old,allow_pickle=False) as u,np.load(side/old.name,allow_pickle=False) as v:
            for field in ('sample_ids','source_ids','labels','fold','active','target_rms'):
                np.testing.assert_array_equal(u[field],v[field],err_msg=field)
            z=v['bias']
            rec=audit25['clients'][c]
            assert z.dtype==np.float64 and digest(z.astype('<f8').tobytes())==rec['raw_fp64']
            assert np.isfinite(z).all() and np.abs(z).max()<=3 and ce==rec['ce']
            assert abs(np.sqrt(np.mean(z*z))-float(u['target_rms']))<1e-10
            clients.append(dict(client=c,n=len(z),fallback=ce,target=rec['target'],
                                raw_fp64=rec['raw_fp64'],producer=str(v['arm'].item())))
    assert sum(x['n'] for x in clients)==33995 and sum(x['fallback'] for x in clients)==15
    traces={}
    for c,loader in audit.items():
        for _ in loader:
            pass
        name=f'audit_trace_c{c}.jsonl'
        one=(work/name).read_bytes().replace(b'\r\n',b'\n')
        assert len(one.splitlines())==6
        traces[name]=digest(one*40)
    ident=[]
    for rnd in range(40):
        for c,loader in enumerate(private):
            torch.empty((),dtype=torch.int64).random_(generator=loader.generator)
            it=iter(loader.batch_sampler)
            rows=np.asarray([next(it) for _ in range(65)])
            allrows=np.asarray(loader.dataset.indices,dtype='<i8')[rows]
            used=allrows[:64]
            first,view=used[0],adapter.views[c]
            seed_everything(20260909+10007*rnd+101*c)
            imgs=torch.stack([view[int(i)][0] for i in first])
            yy=torch.tensor(view.labels[first].astype('int64'))
            writer=AsymHFLExperiment._build_local_batch_trace_fn(SimpleNamespace(output_dir=work),round_idx=rnd,client_id=c)
            writer(batch_idx=0,images=imgs,labels=yy)
            assert view.rows==first.tolist()
            view.rows.extend(allrows[1:].reshape(-1).tolist())
            sums=[digest(x.tobytes()) for x in (used,first,np.stack([first,view.sources[first],view.labels[first]]).astype('<i8'))]
            ident.append(dict(zip(('rows_sha256','first_rows_sha256','first_row_source_label_sha256'),sums)))
            hook=adapter.task_loss(c,rnd)
            for batch,idx in enumerate(used):
                z=torch.zeros((64,10),requires_grad=True)
                ids=(torch.from_numpy(idx),torch.tensor(view.sources[idx].astype('int64')))
                hook(z,torch.tensor(view.labels[idx].astype('int64')),ids,batch,None).backward()
        adapter.finish_round(rnd,cfg['train'])
    for k in ('local_batch_trace.jsonl','exposure_trace.jsonl','phase2a_private_backward.jsonl'):
        traces[k]=lf(work/k)
    assert all(p['pairing'][k]==h for k,h in traces.items()),traces
    assert adapter.exposures==[163840]*4 and adapter.backward_totals==[2560]*4
    ev=p['evaluation']
    prev=d.parent/'m2_convergence_v11_20261216/analysis/cloud_s0'
    run=prev/'predictions/INFERENCE_RUN.json'
    assert sha(run)==ev['history_run_sha256']
    meta=read(run)
    assert meta['source_ids']==ev['source_ids'] and meta['manifest']==ev['manifest_sha256']
    assert meta['row_order']==ev['row_order'] and meta['outputs']==ev['history_outputs']
    assert meta['training_seed']==0 and meta['round']==40 and meta['batch']==64
    assert meta['fp32'] and not meta['tf32'] and meta['deterministic']
    assert meta['models']['m2']['endpoints']==m['checkpoints_sha256']['40']
    for arm,outs in ev['history_outputs'].items():
        assert meta['models'][arm]['endpoints']==ev['history_endpoints'][arm] and len(outs)==4
        for n,h in outs.items():
            assert sha(run.parent/arm/n)==h
    for fp,key in [(prev/'PAIRED_DRAWS.npz','draws_file_sha256'),
                   (t0/'internal_dev/PHASE2B_SOURCE_BOOTSTRAP_DRAWS.npz','phase2b_draws_sha256')]:
        assert sha(fp)==ev[key]
        with np.load(fp,allow_pickle=False) as f:
            w=f['source_multiplicities']
            assert w.shape==(2000,1000) and (w>=0).all() and (w.sum(1)==1000).all()
            assert np.array_equal(w,w.astype('<u2'))
            assert digest(w.astype('<u2').tobytes())==ev['matrix_hash_u16_le']
    result=dict(status='CPU_PREP_PASS',authorized=False,assets=assets,clients=clients,torch=str(torch.__version__),
                lock_lf=lf(LOCK),candidate_lf=lf(SPEC),T0=sha(acc),init_files=4,config_except_arm=True,
                synthetic_poe_loss_gradient=True,rejected_wrong_source_and_cache=True,lock_and_bad_sha_rejected=True,
                first_batches=160,exposure=adapter.exposures,synthetic_callbacks=adapter.backward_totals,
                replayed=traces,pending_runtime={k:h for k,h in p['pairing'].items() if k not in traces},
                matrix_u16=ev['matrix_hash_u16_le'],historical_prediction_files=8,
                mock_delivery=handoff(d,p,False),mock_failure=handoff(d,p,True),
                scope='No model, inference, training, GPU or fitting. One deterministic audit cycle repeated x40. Actual nine traces required in cloud.')
    save(checks/'CPU.json',result)
    print(result['status'],list(traces),list(result['pending_runtime']))


def handoff(d,p,fail):
    work=Path(tempfile.mkdtemp(dir=d/'checks',prefix='mock_'))
    out=work/'results'/ARM
    out.mkdir(parents=True)
    log=work/'log'
    log.write_bytes(b'mock')
    (out/'TRAINING_COMPLETE.json').write_bytes(b'mock')
    (out/'receipt').write_bytes(b'x')
    rec=dict(paired=True,pid=os.getpid(),environment={'gpu_uuid':'mock'},artifacts_sha256={'receipt':digest(b'x')})
    events=[]
    def upload(ctx,files):
        events.append('publish'+str(len(files)))
        if len(files)==3:
            assert read(files[1])['recovery_verified']
        else:
            assert read(files[1])['predictions_sha256']==sha(files[0])
    def infer(root,roots,r,dest,policy):
        assert (root/'recovery_upload_returned').is_file()
        events.append('mock_infer')
        if fail:
            raise ValueError('simulated')
        dest.write_bytes(b'mock')
    with patch.object(cloud.job,'upload',upload),patch.object(cloud,'infer',infer),patch.object(
            cloud,'snapshot',return_value=dict(uuid='mock',pid=os.getpid(),device=0)):
        try:
            cloud.deliver(None,work,[],rec,log,time.monotonic(),p,events.append)
            assert not fail
        except ValueError as e:
            assert fail and str(e)=='simulated'
    assert events==['recovery_cutoff','publish3','final_guard','mock_infer']+([] if fail else ['publish2'])
    assert (work/(PREFIX+'_STATUS.json')).is_file()
    return events


if __name__=='__main__':
    check(Path(sys.argv[1]))
