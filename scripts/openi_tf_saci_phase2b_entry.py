"""One authorized CloudBrain Phase 2B arm, with a six-hour GPU lease."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.openi_cle_v2_cross_scenario_entry import upload
from scripts.openi_cle_v2_factorial_entry import candidate_roots, prepare_c2net
from scripts.openi_cle_v2_moderate_entry import package_recovery_outputs, require_upload_context
from scripts.openi_tf_saci_pilot_entry import Tee
from scripts.openi_tf_saci_stage5a_entry import locate


TRAIN_ARCHIVE = "tf_saci_gate1_pilot_training_input.tar.gz"
BIAS_ARCHIVE = "tf_saci_phase2b_frozen_bias.tar.gz"
SOURCE_LOCK = "PHASE2B_SOURCE_LOCK.json"
PROTO = "experiments/tf_saci/cross_client_phase2b_protocol.json"
BUDGET = {"private":10240,"public":1280,"routing":960,"other":0}


def write(path, obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write("\n")


def sha(path):
    # hashlib.file_digest is unavailable in the pinned Python 3.10 image.
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    if sha(path)!=expected.lower():
        raise ValueError(f"Unexpected SHA-256 for {path.name}")


def check_sources(lock, root):
    if lock["baseline"]!="28ef53b":
        raise ValueError("Wrong frozen Phase 2A baseline")
    for relative, expected in lock["files"].items():
        path=(root/relative).resolve()
        if not path.is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=expected:
            raise ValueError(f"Frozen Phase 2B source changed: {relative}")


def extract_bias(archive, directory, expected):
    verify(archive,expected)
    expected_files={"PHASE2A_CACHE_RECEIPT.json","PHASE2A_INPUT_FINGERPRINTS.json",SOURCE_LOCK} | {
        f"{arm}/client_{client}.npz" for arm in ("m1","m2") for client in range(4)}
    with tarfile.open(archive,"r:gz") as f:
        members=f.getmembers()
        if {m.name for m in members}!=expected_files or len(members)!=len(expected_files) or not all(m.isfile() for m in members):
            raise ValueError("Unexpected frozen bias sidecar inventory")
        directory.mkdir(parents=True,exist_ok=False)
        for m in members:
            target=directory/m.name
            target.parent.mkdir(exist_ok=True)
            with f.extractfile(m) as src, target.open("xb") as dest:
                shutil.copyfileobj(src,dest)


def environment(policy):
    import numpy
    import PIL
    import scipy
    import torch
    import torchvision
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise ValueError("Phase 2B requires exactly one visible V100S")
    gpu=torch.cuda.get_device_properties(0)
    actual={"gpu_name":gpu.name,"gpu_memory":gpu.total_memory,
            "compute_capability":list(torch.cuda.get_device_capability(0)),
            "torch":str(torch.__version__),"torchvision":str(torchvision.__version__),
            "cuda":torch.version.cuda,"cudnn":torch.backends.cudnn.version(),
            "python":platform.python_version(),"os":platform.freedesktop_os_release().get("VERSION_ID"),
            "numpy":numpy.__version__,"scipy":scipy.__version__,"pillow":PIL.__version__}
    result=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version,uuid","--format=csv,noheader"],text=True)
    devices=[line.split(", ",1) for line in result.strip().splitlines()]
    if (len(devices)!=1 or "V100S" not in gpu.name or gpu.total_memory < 31*2**30
            or actual["torch"]!=policy["expected_torch"] or actual["torchvision"]!=policy["expected_torchvision"]
            or not actual["python"].startswith("3.10.") or actual["os"]!="22.04"):
        raise ValueError(f"Hardware or cloud software contract differs: {actual}")
    actual["nvidia_driver"],actual["gpu_uuid"]=devices[0]
    actual["python_packages"]=subprocess.check_output([sys.executable,"-m","pip","freeze","--all"],text=True).splitlines()
    # Record a digest of the full list, without placing editable project URLs in recovery logs.
    actual["python_packages_sha256"]=hashlib.sha256("\n".join(sorted(actual.pop("python_packages"))).encode()).hexdigest()
    return actual


def finish(run, started):
    receipts=json.loads((run/"PHASE2B_ACTUAL_COMPUTE.json").read_bytes())
    if (receipts["backbone_forwards"] != BUDGET or receipts["private_exposure_by_client"] != [163840]*4
            or receipts["private_backwards_by_client"] != [2560]*4):
        raise ValueError("Actual compute drift")
    with (run/"metrics.csv").open(encoding="utf-8",newline="") as f:
        metrics=list(csv.DictReader(f))
    if len(metrics)!=40 or any(m["avg_acc"] for m in metrics):
        raise ValueError("Expected exactly 40 training-only metric records")
    trace_counts={"local_batch_trace.jsonl":160,"exposure_trace.jsonl":160,"public_trace.jsonl":160,
                  "phase2a_private_backward.jsonl":160,**{f"audit_trace_c{k}.jsonl":240 for k in range(4)}}
    for name,n in trace_counts.items():
        with (run/name).open(encoding="utf-8") as f:
            if sum(1 for line in f if line.strip())!=n:
                raise ValueError(f"Wrong trace length: {name}")
    names=("RUN_STARTED.json","PHASE2B_ACTUAL_COMPUTE.json","LOADED_INITIALIZATION.json",
           "config.resolved.json","metrics.csv", *trace_counts,
           *(f"checkpoints/{prefix}client_{k}.pt" for prefix in ("round_020/","round_030/","") for k in range(4)))
    return {**started,"status":"training_complete_dev_pending","scientific_evidence":False,"rounds":40,
            "actual_compute":receipts,"artifacts_sha256":{key:sha(run/key) for key in names}}


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",required=True,choices=("m1","m2"))
    p.add_argument("--confirm_full",choices=("true","false"),required=True)
    p.add_argument("--input_sha256",required=True)
    p.add_argument("--bias_sha256",required=True)
    p.add_argument("--source_lock_sha256",required=True)
    p.set_defaults(data_source="")
    return p


def main():
    p=parser()
    args=p.parse_args()
    if args.confirm_full!="true":
        p.error("Explicit authorization and confirm_full=true required")
    if os.name!="posix":
        raise ValueError("Formal training runs only on the pinned OpenI Linux environment")
    start=time.monotonic()

    def deadline(signum, frame):
        raise TimeoutError("Phase 2B reserved GPU wall time reached recovery boundary")

    # Cloud card also caps the lease at six hours. Leave time for partial recovery.
    signal.signal(signal.SIGALRM,deadline)
    signal.alarm(5*3600+50*60)
    ctx=prepare_c2net()
    require_upload_context(ctx)
    from experiments.tf_saci.cross_client_phase2a_train import prepare_experiment
    from experiments.tf_saci.ssa_mixstyle_data import extract

    prefix=f"tf_saci_phase2b_{args.arm}_s0"
    root=ROOT/"local_runs"/prefix
    root.mkdir(parents=True,exist_ok=False)
    train, sidecar, results=root/"training_input",root/"sidecar",root/"results"
    run=results/args.arm
    status=root/f"{prefix}_STATUS.json"
    log=root/f"{prefix}_TRAIN.log"
    policy=json.loads((ROOT/PROTO).read_bytes())
    if policy["status"]!="FROZEN_AUTHOR_AUTHORIZED":
        raise ValueError("Phase 2B formal protocol is missing")

    def milestone(folder, name):
        output=root/f"{prefix}_{name}_weights.tar.gz"
        with tarfile.open(output,"x:gz",compresslevel=2) as f:
            f.add(folder/"checkpoints"/name,arcname="checkpoints")
            for k in ("RUN_STARTED.json","config.resolved.json","metrics.csv","local_batch_trace.jsonl","exposure_trace.jsonl"):
                f.add(folder/k,arcname=k)
        upload(ctx,[output])

    try:
        with log.open("x",encoding="utf-8",buffering=1) as handle:
            with redirect_stdout(Tee(sys.stdout,handle)), redirect_stderr(Tee(sys.stderr,handle)):
                try:
                    roots=candidate_roots(args,ctx)
                    extract_bias(locate(roots,BIAS_ARCHIVE),sidecar,args.bias_sha256)
                    verify(sidecar/SOURCE_LOCK,args.source_lock_sha256)
                    lock=json.loads((sidecar/SOURCE_LOCK).read_bytes())
                    check_sources(lock,ROOT)
                    if args.input_sha256.lower()!=lock["train_archive_sha256"]:
                        raise ValueError("Unexpected frozen input archive")
                    extract(locate(roots,TRAIN_ARCHIVE),train,args.input_sha256,policy["frozen"]["train_manifest_sha256"])
                    actual_environment=environment(policy["resources"])
                    exp=prepare_experiment(train,sidecar,policy["frozen"]["cache_receipt_sha256"],args.arm,run,"cuda",milestone)
                    run.mkdir(parents=True,exist_ok=True)
                    record={"arm":args.arm,"name":prefix,"training_seed":0,"partition_seed":0,"source_lock_sha256":args.source_lock_sha256,
                            "input_sha256":args.input_sha256,"bias_archive_sha256":args.bias_sha256,
                            "loaded_bias_sha256":exp.isolated_training.receipt["caches"],
                            "environment":actual_environment,"start_unix":time.time()}
                    write(run/"RUN_STARTED.json",record)
                    print(f"[phase2b] verified {args.arm}, V100S, input and source hashes before any training",flush=True)
                    exp.run()
                    receipt=finish(run,{**record,"elapsed_before_pack_seconds":time.monotonic()-start})
                except Exception:
                    traceback.print_exc()
                    raise
        write(run/"TRAINING_COMPLETE.json",receipt)
        dest=root/f"{prefix}_recovery_outputs.tar.gz"
        package_recovery_outputs(results,root/"no_configs",dest)
        write(status,{**receipt,"recovery_sha256":sha(dest)})
        upload(ctx,[dest,status,log])
    except Exception as exc:
        if not status.exists():
            write(status,{"arm":args.arm,"status":"training_incomplete","scientific_evidence":False,"error_type":type(exc).__name__})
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
