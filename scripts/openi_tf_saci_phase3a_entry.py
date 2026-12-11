"""One author-submitted Phase 3A Seed 1 CloudBrain replication arm."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import signal
import sys
import tarfile
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.openi_tf_saci_phase2b_entry import (
    BIAS_ARCHIVE, TRAIN_ARCHIVE, Tee, candidate_roots, check_sources, environment, extract_bias, finish,
    locate, package_recovery_outputs, prepare_c2net, require_upload_context, sha, upload, verify, write,
)
from scripts.openi_tf_saci_stage5a_entry import INIT_ARCHIVE, unpack_sidecar


PROTO = ROOT / "experiments/tf_saci/cross_client_phase3a_protocol.json"
LOCK = ROOT / "experiments/tf_saci/PHASE3A_SOURCE_LOCK.json"
ARMS = ("m0", "m1", "m2")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--confirm_full", choices=("true","false"), required=True)
    for key in ("input_sha256","bias_sha256","initialization_sha256","source_lock_sha256"):
        p.add_argument(f"--{key}", required=True)
    p.set_defaults(data_source="")
    return p


def check_launch(args):
    policy=json.loads(PROTO.read_bytes())
    frozen=policy["frozen"]
    expected={"input_sha256":"input_archive_sha256","bias_sha256":"bias_archive_sha256",
              "initialization_sha256":"initialization_archive_sha256"}
    if (policy["status"]!="FROZEN_AUTHOR_AUTHORIZED" or policy["phase"]!="phase3a"
            or any(getattr(args,key)!=frozen[field] for key,field in expected.items())):
        raise ValueError("Phase 3A protocol or input pin differs")
    # Normalize Git checkout line endings, consistent with the pinned training sources.
    from hashlib import sha256
    if sha256(LOCK.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=args.source_lock_sha256:
        raise ValueError("Phase 3A source lock differs")
    check_sources(json.loads(LOCK.read_bytes()),ROOT)
    return policy


def main():
    p=parser()
    args=p.parse_args()
    if args.confirm_full!="true" or os.name!="posix":
        p.error("Formal training requires author confirmation and the OpenI Linux GPU image")
    started=time.monotonic()

    def deadline(signum, frame):
        raise TimeoutError("Phase 3A recovery boundary before six-hour hard limit")

    signal.signal(signal.SIGALRM,deadline)
    signal.alarm(5*3600+50*60)
    ctx=prepare_c2net()
    require_upload_context(ctx)
    from experiments.tf_saci.cross_client_phase3a_train import prepare_experiment
    from experiments.tf_saci.ssa_mixstyle_data import extract

    prefix=f"tf_saci_phase3a_{args.arm}_s1"
    root=ROOT/"local_runs"/prefix
    root.mkdir(parents=True,exist_ok=False)
    train,sidecar,initial,results=(root/name for name in ("training_input","sidecar","initialization","results"))
    run=results/args.arm
    status,log=(root/f"{prefix}_{suffix}" for suffix in ("STATUS.json","TRAIN.log"))

    def milestone(folder,name):
        dest=root/f"{prefix}_{name}_weights.tar.gz"
        with tarfile.open(dest,"x:gz",compresslevel=2) as f:
            f.add(folder/"checkpoints"/name,arcname="checkpoints")
            for key in ("RUN_STARTED.json","config.resolved.json","metrics.csv","local_batch_trace.jsonl",
                        "exposure_trace.jsonl","public_trace.jsonl","phase2a_private_backward.jsonl"):
                f.add(folder/key,arcname=key)
        upload(ctx,[dest])

    try:
        with log.open("x",encoding="utf-8",buffering=1) as handle:
            with redirect_stdout(Tee(sys.stdout,handle)),redirect_stderr(Tee(sys.stderr,handle)):
                try:
                    policy=check_launch(args)
                    roots=candidate_roots(args,ctx)
                    extract(locate(roots,TRAIN_ARCHIVE),train,args.input_sha256,policy["frozen"]["train_manifest_sha256"])
                    extract_bias(locate(roots,BIAS_ARCHIVE),sidecar,args.bias_sha256)
                    unpack_sidecar(locate(roots,INIT_ARCHIVE),initial,
                                   ["manifest.json",*(f"client_{c}.pt" for c in range(4))],args.initialization_sha256)
                    runtime=environment(policy["resources"])
                    exp=prepare_experiment(train,sidecar,policy["frozen"]["cache_receipt_sha256"],args.arm,
                                           initial,run,"cuda",milestone)
                    record={k:getattr(args,k) for k in ("arm","input_sha256","bias_sha256","initialization_sha256","source_lock_sha256")}
                    record["bias_archive_sha256"]=record.pop("bias_sha256")
                    record.update(name=prefix,training_seed=1,partition_seed=0,environment=runtime,start_unix=time.time(),
                                  loaded_bias_sha256={k:v for k,v in exp.isolated_training.receipt["caches"].items()
                                                      if k.startswith(args.arm+"/")})
                    write(run/"RUN_STARTED.json",record)
                    print(f"[phase3a] verified {args.arm}, V100S, Seed 1 initialization, inputs and source hashes",flush=True)
                    exp.run()
                    receipt=finish(run,{**record,"elapsed_before_pack_seconds":time.monotonic()-started})
                except Exception:
                    traceback.print_exc()
                    raise
        write(run/"TRAINING_COMPLETE.json",receipt)
        archive=root/f"{prefix}_recovery_outputs.tar.gz"
        package_recovery_outputs(results,root/"no_configs",archive)
        write(status,{**receipt,"recovery_sha256":sha(archive)})
        upload(ctx,[archive,status,log])
    except Exception as exc:
        if not status.exists():
            write(status,{"arm":args.arm,"status":"training_incomplete","scientific_evidence":False,
                          "error_type":type(exc).__name__})
        artifacts=[status,log]
        if run.exists() and not (run/"TRAINING_COMPLETE.json").exists():
            partial=root/f"{prefix}_partial_outputs.tar.gz"
            package_recovery_outputs(results,root/"no_configs",partial)
            artifacts.append(partial)
        upload(ctx,[p for p in artifacts if p.exists()])
        raise
    finally:
        signal.alarm(0)


if __name__=="__main__":
    main()
