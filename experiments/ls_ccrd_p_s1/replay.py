"""CPU engineering replay, never instantiate a network or call a probe."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import tempfile
import sys
from types import SimpleNamespace
import numpy as np
import torch
from . import ROOT, ARM, HERE, T, contract, read, sha, lf, digest, save, require, Path
from . import train
from ..tf_saci.cross_client_phase2a_train import Phase2Data
from ..tf_saci.cross_client_phase3a_preflight import digest_identity
from fedprime.methods.rahfl_asymhfl import AsymHFLExperiment
from fedprime.utils.env import seed_everything
from scripts.openi_external_s1 import job, dev


def objective(adapter,c,table):
    yy=torch.tensor(table['labels'].astype('int64'))
    ids=tuple(torch.tensor(table[k].astype('int64')) for k in ('sample_ids','source_ids'))
    z=torch.linspace(-1,1,len(yy)*10).reshape(-1,10).requires_grad_()
    b=torch.tensor(table['bias'],dtype=torch.float32)
    zero=(b==0).all(1)
    def compare(z,yy,ids,b):
        got=adapter.objective(c,z,yy,ids)
        ref=torch.nn.functional.cross_entropy(z+.5*b,yy)
        torch.testing.assert_close(got,ref)
        g=torch.autograd.grad(got,z)[0]
        torch.testing.assert_close(g,torch.autograd.grad(ref,z)[0])
        assert torch.isfinite(g).all()
    compare(z,yy,ids,b)
    if zero.any():
        compare(z[zero],yy[zero],tuple(i[zero] for i in ids),torch.zeros_like(b[zero]))
    try:
        adapter.objective(c,z,yy,(ids[0],ids[1]+1))
    except ValueError:
        return int(zero.sum())
    raise AssertionError('bad source accepted')


def run(d):
    assert __debug__
    torch.set_num_threads(1)
    p=contract()
    local=ROOT.parent
    work=Path(tempfile.mkdtemp(dir=d/'checks',prefix='sampler_'))
    base=local/'tf_saci_gate1_pilot_20261125'
    inp=base/'openi_input_verified'
    stage=local/'tf_saci_stage5a_20261208'
    files=[(base/job.TRAIN_ARCHIVE,p['training']['input_archive_sha256']),
           (stage/job.INIT_ARCHIVE,p['training']['initialization_archive_sha256']),
           (d.parent/'phase3a_cloud_eval_20261212/inputs'/dev.DEV,p['evaluation']['dev_sha256']),
           (d/'inputs'/p['bias']['file'],p['bias']['sha256'])]
    assets=[]
    for path,h in files:
        assert sha(path)==h,path
        assets.append(dict(path=str(path),bytes=path.stat().st_size,sha256=h))
    assert sha(inp/'TRAINING_INPUT.json')==p['training']['train_manifest_sha256']
    for k,h in read(inp/'TRAINING_INPUT.json')['files'].items():
        assert sha(inp/k)==h,k
    side=work/'side'
    job.unpack_sidecar(files[-1][0],side,[f'client_{c}.npz' for c in range(4)],files[-1][1])
    init=Path('unused')
    cfg=train.config(inp,work,init,'cpu',p)
    original=train.phase3_config(inp,work,'m2',init,'cpu')
    original['stage5a']['arm']=ARM
    assert original==cfg
    adapter=train.LSData(inp,side,p,work)
    private,audit,_=adapter.loaders(cfg)
    cache=local/'tf_saci_cross_client_phase2a_20261210/full_acceptance_20261210'
    receipt=cache/'PHASE2A_CACHE_RECEIPT.json'
    r=read(receipt)
    legacy=dict(contract_sha256=r['contract_sha256'],input_sha256=r['input_fingerprints_sha256'],
                clients={str(c):r['caches'][f'm2/client_{c}.npz']['sha256'] for c in range(4)})
    old=Phase2Data(inp,cache,sha(receipt),'m2',work)
    fallback=[]
    for c,loader in enumerate(private):
        view=adapter.views[c]
        args=(c,np.asarray(loader.dataset.indices),view.sources,view.labels)
        path=cache/f'm2/client_{c}.npz'
        old.load_bias(*args)
        replay=train.load(path,*args,p,legacy=legacy)
        for k in replay:
            np.testing.assert_array_equal(replay[k],old.tables[c][k])
        try:
            train.load(path,*args,p)
        except ValueError:
            pass
        else:
            raise AssertionError('production accepted 20D')
        fallback.append(objective(adapter,c,adapter.tables[c]))
        assert fallback[-1]==objective(old,c,replay)
    assert sum(fallback)==15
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
            seed_everything(20260909+1000003+10007*rnd+101*c)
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
    plan=read(stage/'cpu_full_dataflow_plan/PLAN.json')
    assert digest_identity(ident)==plan['identity_digests']
    assert adapter.exposures==[163840]*4 and adapter.backward_totals==[2560]*4
    t=local/'tf_saci_cross_client_phase3a_20261211/PHASE3A_TRAINING_ACCEPTANCE.json'
    assert sha(t)==p['evaluation']['training_acceptance']
    arms=read(t)['training_arms']
    assert arms['m0']['pairing_sha256']==arms['m2']['pairing_sha256']==p['pairing']
    save(d/'checks/REPLAY.json',dict(assets=assets,receipt20=sha(receipt),legacy=legacy,protocol=lf(HERE/'candidate.json'),
         implementation=lf(Path(__file__)),train=lf(HERE/'train.py'),status='PASS',torch=str(torch.__version__),
         old_and_new_loss_gradient_all_fit=True,fallback_by_client=fallback,wrong_source_and_wrong_cache_rejected=True,
         private_samples=adapter.exposures,synthetic_logit_backwards=adapter.backward_totals,client_rounds=len(ident),
         replayed=traces,history_only={k:h for k,h in p['pairing'].items() if k not in traces},
         identity=digest_identity(ident),scope='samplers, 160 pixel batches, deterministic audit once x40, no main model'))
    print('REPLAY PASS',len(ident),fallback)

if __name__=='__main__':
    require(__debug__,'assertions required')
    run(Path(sys.argv[1]))
