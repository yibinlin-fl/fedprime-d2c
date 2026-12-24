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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.ls_ccrd_p_s0 import (ROOT, T, ARM, PREFIX, SPEC, LOCK, contract, lf, read,
                                     sha, digest, require)
from scripts.openi_external_s1 import job, dev, environment, validate_models, check_order


def verify_sources(expected):
    require(lf(LOCK)==expected, "lock identity")
    lock=read(LOCK)
    require(lock['arm']==ARM and lock['retry'] is False, "wrong lock")
    for name,h in lock['files'].items():
        require(lf(ROOT/name)==h,name)
    job.check_sources(read(T/'PHASE3B_SOURCE_LOCK.json'),ROOT)
    return lock,contract()


def authorize(argv=None):
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--arm',required=True,choices=[ARM])
    parser.add_argument('--source_lock_sha256',required=True)
    parser.add_argument('--confirm_full',required=True,choices=['true'])
    args=parser.parse_args(argv)
    lock,p=verify_sources(args.source_lock_sha256)
    require(lock['launch_authorized'] is True and lock['authorized_runs']==1
            and p['status']=='FROZEN' and p['rules']['status']=='FROZEN' and os.name=='posix','LOCKED')
    return p,args.source_lock_sha256


def train(root,roots,lock,started,p):
    from experiments.ls_ccrd_p_s0.train import prepare
    from experiments.tf_saci.ssa_mixstyle_data import extract
    env=environment(p)
    conf=p['training']
    dev.verify(job.locate(roots,dev.DEV),p['evaluation']['dev_sha256'])
    inp,side=root/'training_input',root/'side'
    extract(job.locate(roots,job.TRAIN_ARCHIVE),inp,conf['input_archive_sha256'],conf['train_manifest_sha256'])
    bias=p['bias']
    job.unpack_sidecar(job.locate(roots,bias['file']),side,[f'client_{c}.npz' for c in range(4)],bias['sha256'])
    out=root/'results'/ARM
    exp=prepare(inp,side,out,p)
    rec=dict(name=PREFIX,arm=ARM,partition_seed=0,training_seed=0,training=conf,method=p['method'],
             bias_origin_arm=p["bias_origin_arm"],bias_sha256=bias['sha256'],fit=p['fit'],environment=env,pid=os.getpid(),
             source_lock_sha256=lock,protocol_lf_sha256=lf(SPEC),scientific_evidence=False,start_unix=time.time())
    job.write(out/'RUN_STARTED.json',rec)
    print(f'[{ARM}] verified inputs, Seed 0 and V100S; phi_full P',flush=True)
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
    rec['paired']=rec['pairing']==p['pairing']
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


def infer(root, roots, receipt, bundle, policy):
    arm = policy["arm"]
    from scripts.openi_tf_saci_phase3b_entry import CheckpointRoot
    env = environment(policy)
    require(env == receipt["environment"], "device changed")
    ev = policy["evaluation"]
    out = root/"results"/arm
    pins = dict(dev_sha256=ev["dev_sha256"], dev_manifest_sha256=ev["manifest_sha256"],
                formal={"models":{arm:{"endpoints":receipt["endpoints"]}}})
    views = dev.prepare_views(roots, root/"evaluation", pins)
    order = check_order(views, ev)
    require([len(views[k].labels) for k in ("clean","corrupted","grid")] == ev["model_views"], "Dev coverage")
    dest = root/"predictions"
    dest.mkdir()
    outputs = dev.predict(CheckpointRoot({arm:out/"checkpoints"}), views, pins, "formal", dest)
    require(set(outputs[arm]) == set(f"client_{i}.npz" for i in range(4)), "prediction inventory")
    dev.package(dest, bundle, dict(outputs=outputs, environment=env, row_order=order, round=40,
                dev_manifest_sha256=ev["manifest_sha256"], model_pins=pins["formal"]["models"],
                batch_size=64, fp32_tf32_disabled=True, deterministic=True, training_seed=0,
                source_lock_sha256=receipt["source_lock_sha256"],
                training_complete_sha256=job.sha(out/"TRAINING_COMPLETE.json")))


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
    require(rec['paired'],'Phase 2B pairing drift')
    phase('final_guard')
    print(f'[{ARM}] Recovery verified, upload returned; same-process Dev',flush=True)
    start=time.monotonic()
    before=snapshot(p)
    require(before['pid']==rec['pid'] and before['uuid']==rec['environment']['gpu_uuid'],'device handoff')
    infer(root,roots,rec,bundle,p)
    after=snapshot(p)
    require(all(before[k]==after[k] for k in ('pid','device','uuid')),'device changed')
    job.write(evidence,dict(status='pending_cpu',scientific_evidence=False,log_sha256=sha(log),
              predictions_sha256=sha(bundle),training_status_sha256=sha(status),before=before,after=after,
              inference_seconds=time.monotonic()-start,before_final_upload=time.monotonic()-started))
    job.upload(ctx,[bundle,evidence])
    print(f'[{ARM}] predictions pending CPU verification',flush=True)


def main():
    started=time.monotonic()
    p,lock=authorize()
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    def timeout(*_):
        raise TimeoutError('LS deadline')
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
        hold=root/(PREFIX+'_HOLD.json')
        posted=(root/'recovery_upload_returned').exists()
        job.write(hold,dict(status='TECHNICAL_HOLD',stage=failed,arm=ARM,pid=os.getpid(),recovery_returned=posted,
                            elapsed=time.monotonic()-started,error=type(exc).__name__,message=str(exc)[:512]))
        files=[hold]+([log] if log.is_file() else [])
        if not posted and (root/'results').is_dir():
            status=root/(PREFIX+'_STATUS.json')
            if status.is_file():
                files.extend([status,root/(PREFIX+'_recovery_outputs.tar.gz')])
            else:
                files.append(job.package_recovery_outputs(root/'results',root/'no_configs',root/(PREFIX+'_partial.tar.gz')))
        job.upload(ctx,files)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    main()
