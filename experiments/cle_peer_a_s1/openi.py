"""Single-arm, closed by default. No training retries or spawned CUDA processes."""
import argparse
import csv
import gc
import math
import os
import signal
import sys
import tarfile
import time
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.cle_peer_a_s1 import ARM, PREFIX, SPEC, LOCK, policy, lf, digest, require
from scripts.openi_external_s1 import job, dev, environment, validate_models, infer
T=ROOT/'experiments/tf_saci'
sha=job.sha


def verify_sources(expected):
    require(lf(LOCK)==expected, 'lock identity')
    lock=json.loads(LOCK.read_bytes())
    require(lock['arm']==ARM and lock['retry'] is False, 'wrong lock')
    required={f'experiments/cle_peer_a_s1/{name}' for name in
              ['__init__.py','train.py','policy.json','openi.py']}
    require(required.issubset(lock['files']), 'incomplete lock')
    for name,h in lock['files'].items():
        file=ROOT/name
        require(file.resolve().is_relative_to(ROOT) and not file.is_symlink() and lf(file)==h,name)
    job.check_sources(json.loads((T/'PHASE3B_SOURCE_LOCK.json').read_bytes()),ROOT)
    return lock,policy()


def permission(expected):
    lock,p=verify_sources(expected)
    require(lock['launch_authorized'] is True and type(lock['authorized_runs']) is int
            and lock['authorized_runs']==1 and p['status']=='FROZEN' and os.name=='posix','LOCKED')
    return p


def authorize(argv=None):
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--arm',required=True,choices=[ARM])
    parser.add_argument('--source_lock_sha256',required=True)
    parser.add_argument('--confirm_full',required=True,choices=['true'])
    args=parser.parse_args(argv)
    tokens=sys.argv[1:] if argv is None else argv
    for key in ('--arm','--source_lock_sha256','--confirm_full'):
        require(sum(t.split('=',1)[0]==key for t in tokens)==1,'duplicate flag')
    return permission(args.source_lock_sha256),args.source_lock_sha256


def train(root,roots,lock,started,p):
    require(p==permission(lock),'authorization drift')
    from experiments.cle_peer_a_s1.train import prepare
    from experiments.tf_saci.ssa_mixstyle_data import extract
    env=environment(p)
    conf=p['training']
    dev.verify(job.locate(roots,dev.DEV),p['evaluation']['dev_sha256'])
    inp,init=root/'training_input',root/'initialization'
    extract(job.locate(roots,job.TRAIN_ARCHIVE),inp,conf['input_archive_sha256'],conf['train_manifest_sha256'])
    job.unpack_sidecar(job.locate(roots,job.INIT_ARCHIVE),init,
                       ['manifest.json',*(f'client_{c}.pt' for c in range(4))],conf['initialization_archive_sha256'])
    bias=p['bias']
    side=job.locate(roots,bias['file'])
    first=snapshot(p)
    out=root/'results'/ARM
    exp=prepare(inp,init,side,out,'cuda',p)
    rec=dict(name=PREFIX,arm=ARM,partition_seed=0,training_seed=1,training=conf,method=p['method'],
             start_device=first,bias_sha256=bias['archive']['sha256'],fit=p['fit'],environment=env,pid=os.getpid(),
             source_lock_sha256=lock,protocol_lf_sha256=lf(SPEC),scientific_evidence=False,start_unix=time.time())
    job.write(out/'RUN_STARTED.json',rec)
    print(f'[{ARM}] verified inputs, Seed 1 and V100S; peer A phi_tex',flush=True)
    start=time.monotonic()
    exp.run()
    rec=job.finish(out,dict(rec,training_seconds=time.monotonic()-start,elapsed_before_pack_seconds=time.monotonic()-started))
    rec.update(exp.extra_receipt())
    with (out/'metrics.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    require([int(r['round']) for r in rows]==list(range(40)) and
            all(math.isfinite(float(r[k])) for r in rows for k in ('local_loss','col_loss')),'metrics')
    rec['routing']=[[float(r[f'routing_acc_c{c}']) for c in range(4)] for r in rows]
    a=rec['artifacts_sha256']
    if (out/'teacher_edges.csv').is_file():
        a['teacher_edges.csv']=sha(out/'teacher_edges.csv')
    rec['checkpoints']=validate_models(out,a)
    rec['endpoints']={f'client_{c}.pt':a[f'checkpoints/client_{c}.pt'] for c in range(4)}
    rec['pairing']={k:a[k] for k in p['pairing']}
    rec['paired']=(rec['pairing']==p['pairing'] and rec['fresh_adam'] is True
                   and rec['actual_compute']==p['expected_compute'])
    job.write(out/'TRAINING_COMPLETE.json',rec)
    return rec


def verify_recovery(path,rec,complete):
    needed={'outputs/'+ARM+'/'+k:v for k,v in dict(rec['artifacts_sha256'],**{'TRAINING_COMPLETE.json':complete}).items()}
    seen=set()
    with tarfile.open(path,'r|gz') as t:
        for m in t:
            require(m.name not in seen and (m.isfile() or m.isdir()),'Recovery member')
            seen.add(m.name)
            if m.name in needed:
                require(m.isfile() and m.size<128*2**20 and digest(t.extractfile(m).read())==needed.pop(m.name),m.name)
    require(not needed,'incomplete Recovery')


def snapshot(p):
    import torch
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    env=environment(p)
    return dict(pid=os.getpid(),device=torch.cuda.current_device(),uuid=env['gpu_uuid'],
                free_bytes=torch.cuda.mem_get_info()[0],allocated=torch.cuda.memory_allocated())


def deliver(ctx,root,roots,rec,log,started,p,phase):
    recovery,status,bundle,evidence=[root/(PREFIX+'_'+x) for x in
        ('recovery_outputs.tar.gz','STATUS.json','predictions.tar.gz','INFER.json')]
    phase('recovery_cutoff')
    job.package_recovery_outputs(root/'results',root/'no_configs',recovery)
    h=sha(root/'results'/ARM/'TRAINING_COMPLETE.json')
    verify_recovery(recovery,rec,h)
    job.write(status,dict(rec,recovery_sha256=sha(recovery),recovery_bytes=recovery.stat().st_size,
                          training_complete_sha256=h,recovery_verified=True))
    job.upload(ctx,[recovery,status,log])
    (root/'recovery_upload_returned').touch(exist_ok=False)
    require(rec['paired'],'Phase 3A pairing drift')
    phase('final_guard')
    print(f'[{ARM}] Recovery verified, upload returned; same-process Dev',flush=True)
    start=time.monotonic()
    before=snapshot(p)
    require(all(before[k]==rec['start_device'][k] for k in ('pid','device','uuid'))
            and before['pid']==rec['pid'] and before['uuid']==rec['environment']['gpu_uuid'],'device handoff')
    infer(root,roots,rec,bundle,p)
    after=snapshot(p)
    require(all(before[k]==after[k] for k in ('pid','device','uuid')),'device changed')
    job.write(evidence,dict(status='pending_cpu',scientific_evidence=False,log_sha256=sha(log),
              predictions_sha256=sha(bundle),training_status_sha256=sha(status),before=before,after=after,
              inference_seconds=time.monotonic()-start,before_final_upload=time.monotonic()-started))
    job.upload(ctx,[bundle,evidence])
    print(f'[{ARM}] predictions pending CPU verification',flush=True)


def record_hold(ctx,root,log,failed,started,exc):
    hold=root/(PREFIX+'_HOLD.json')
    posted=(root/'recovery_upload_returned').exists()
    job.write(hold,dict(status='TECHNICAL_HOLD',stage=failed,arm=ARM,pid=os.getpid(),
                        recovery_returned=posted,elapsed=time.monotonic()-started,
                        error=type(exc).__name__,message=str(exc)[:512]))
    files=[hold]+([log] if log.is_file() and not posted else [])
    if failed=='training_cutoff' and (root/'results').is_dir():
        files.append(job.package_recovery_outputs(root/'results',root/'no_configs',
                                                  root/(PREFIX+'_partial.tar.gz')))
    job.upload(ctx,files)


def main():
    started=time.monotonic()
    p,lock=authorize()
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    def timeout(*_):
        raise TimeoutError('A deadline')
    signal.signal(signal.SIGALRM,timeout)
    stage='initial'
    def phase(key):
        nonlocal stage
        stage=key
        remaining=p['delivery'][key]-(time.monotonic()-started)
        require(remaining>0,'deadline')
        signal.setitimer(signal.ITIMER_REAL,remaining)
    phase('training_cutoff')
    ctx=job.prepare_c2net()
    job.require_upload_context(ctx)
    from c2net.context import upload_output
    require(callable(upload_output) and ctx.dataset_path and not any(Path(ctx.output_path).glob(PREFIX+'_*')),'context')
    roots=[Path(ctx.dataset_path)]
    root=ROOT/'local_runs'/PREFIX
    root.mkdir(parents=True,exist_ok=False)
    log=root/(PREFIX+'_TRAIN.log')
    try:
        with log.open('x',encoding='utf8',buffering=1) as f, redirect_stdout(job.Tee(sys.stdout,f)), redirect_stderr(job.Tee(sys.stderr,f)):
            rec=train(root,roots,lock,started,p)
        deliver(ctx,root,roots,rec,log,started,p,phase)
    except Exception as exc:
        failed=stage
        phase('hold_guard')
        record_hold(ctx,root,log,failed,started,exc)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    main()
