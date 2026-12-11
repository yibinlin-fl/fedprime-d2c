"""CPU-only preflight on the existing training, bias and Seed 1 initialization assets."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from scripts.openi_tf_saci_phase3a_entry import (
    ARMS, BIAS_ARCHIVE, INIT_ARCHIVE, LOCK, PROTO, ROOT, TRAIN_ARCHIVE,
    check_launch, extract_bias, unpack_sidecar, verify, write,
)


def source_lock():
    sources=set(subprocess.check_output(["git","ls-files","--","fedprime","experiments/tf_saci","scripts",
                                         "RAHFL-master","PRIME-augmentations-main"],cwd=ROOT,text=True).splitlines())
    sources.update(str(p.relative_to(ROOT)).replace("\\","/") for p in PROTO.parent.glob("cross_client_phase3a_*.py"))
    sources.update({PROTO.relative_to(ROOT).as_posix(),"scripts/openi_tf_saci_phase3a_entry.py"})
    entries={p:hashlib.sha256((ROOT/p).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
             for p in sorted(sources) if p.endswith((".py",".json")) and p!=LOCK.relative_to(ROOT).as_posix()}
    return {"baseline":"28ef53b","phase":"phase3a","files":entries}


def digest_identity(records):
    return {k:hashlib.sha256("".join(row[k] for row in records).encode()).hexdigest()
            for k in ("rows_sha256","first_rows_sha256","first_row_source_label_sha256")}


def phase3_arm(workspace, output, arm):
    import torch
    import numpy as np
    from fedprime.methods.rahfl_asymhfl import AsymHFLExperiment
    from fedprime.utils.env import seed_everything
    from .cross_client_phase3a_train import prepare_experiment
    from .pilot_train import tensor_hash
    from .stage5a_preflight import file_guard
    from .stage5a_train import fixed_public_loader

    torch.set_num_threads(1)
    root=workspace/"local_runs/tf_saci_gate1_pilot_20261125/openi_input_verified"
    history=workspace/"local_runs/tf_saci_stage5a_20261208"
    frozen=json.loads(PROTO.read_bytes())["frozen"]
    into=output/arm
    with file_guard(forbid_true_ids=True):
        exp=prepare_experiment(root,output/"sidecar",frozen["cache_receipt_sha256"],arm,
                               output/"initialization",into,"cpu")
        cfg=exp.config
        assert cfg["seed"]==1
        assert cfg["method"]["strict_fit_audit"]["loader_seed"]==frozen["fit_loader_seed"]
        assert cfg["checkpoints"]["save_rounds"]==[20,30]
        assert (cfg["train"]["rounds"],cfg["train"]["max_local_batches"],cfg["train"]["batch_size"],
                cfg["train"]["public_batches_per_round"],cfg["train"]["public_batch_size"])==(40,64,64,4,128)
        assert not cfg["stage5a"]["assign_test_loader"]
        data=exp.isolated_training
        private,audit,_=data.loaders(cfg)
        public=fixed_public_loader(public_dataset="cifar100",public_views="tensor",download=False,num_workers=0,
                                   cifar100_root=cfg["data"]["public_root"],public_size=5000,batch_size=128)
        public_iter=iter(public)
        models=exp._build_seed_matched_models(cfg["models"]["names"],10)
        exp._load_models_if_configured(models)
        del models
        gc.collect()
        for loader in audit.values():
            next(iter(loader))
        public_hash=[tensor_hash(*next(public_iter)) for _ in range(4)]
        del public_iter, public
        gc.collect()
        # Verify all sampled row identities from the real sampler without replaying image transforms
        # for 655,360 training rows. Run the actual transforms on the first batch of every round.
        identity=[]
        for round_ in range(40):
            for c,loader in enumerate(private):
                generator=loader.generator
                # DataLoader's iterator base seed advances the same generator as RandomSampler.
                torch.empty((),dtype=torch.int64).random_(generator=generator)
                itr=iter(loader.batch_sampler)
                rows=np.asarray([next(itr) for _ in range(64)])
                sampler_extra=next(itr)
                assert len(sampler_extra)==64
                actual=np.asarray([loader.dataset.indices[i] for i in rows.reshape(-1)],dtype="<i8").reshape(64,64)
                first=actual[0]
                view=data.views[c]
                seed_everything(20260909+1000003+10007*round_+101*c)
                batch=torch.stack([view[int(i)][0] for i in first])
                y=torch.as_tensor(view.labels[first],dtype=torch.long)
                writer=AsymHFLExperiment._build_local_batch_trace_fn(SimpleNamespace(output_dir=into),
                                                                      round_idx=round_,client_id=c)
                writer(batch_idx=0,images=batch,labels=y)
                if round_==0:
                    logits=torch.zeros((64,10),requires_grad=True)
                    sources=torch.as_tensor(view.sources[first].astype(np.int64))
                    result=data.objective(c,logits,y,(torch.as_tensor(first),sources))
                    result.backward()
                    assert torch.isfinite(logits.grad).all()
                    if arm=="m0":
                        torch.testing.assert_close(result,torch.nn.functional.cross_entropy(logits,y),rtol=0,atol=0)
                view.rows.clear()
                sums=[hashlib.sha256(x.tobytes()).hexdigest() for x in
                      (actual,first,np.stack((first,view.sources[first],view.labels[first])).astype("<i8"))]
                identity.append(dict(zip(("rows_sha256","first_rows_sha256","first_row_source_label_sha256"),sums,strict=True)))
    old=json.loads((history/"cpu_full_dataflow_plan/PLAN.json").read_bytes())
    trace=hashlib.sha256((into/"local_batch_trace.jsonl").read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    assert digest_identity(identity)==old["identity_digests"] and trace==old["local_first_trace_sha256"]
    write(into/"CPU_ARM.json",{"initial":json.loads((into/"LOADED_INITIALIZATION.json").read_bytes()),
         "private_identities":digest_identity(identity),"first_private_trace":trace,
         "public_first_four_batches":public_hash,"audit_first_batches":[(into/f"audit_trace_c{c}.jsonl").read_text().strip() for c in range(4)],
         "bias_clients_verified":len(data.tables)})


def run(workspace, output):
    local=workspace/"local_runs"
    a=local/"tf_saci_gate1_pilot_20261125"/TRAIN_ARCHIVE
    b=local/"tf_saci_cross_client_phase2b_20261211"/BIAS_ARCHIVE
    c=local/"tf_saci_stage5a_20261208"/INIT_ARCHIVE
    f=json.loads(PROTO.read_bytes())["frozen"]
    pins={"input_sha256":f["input_archive_sha256"],"bias_archive_sha256":f["bias_archive_sha256"],
          "initialization_sha256":f["initialization_archive_sha256"],
          "source_lock_sha256":hashlib.sha256(LOCK.read_bytes().replace(b"\r\n",b"\n")).hexdigest()}
    check_launch(SimpleNamespace(**{**pins,"bias_sha256":pins["bias_archive_sha256"]}))
    verify(a,pins["input_sha256"])
    extract_bias(b,output/"sidecar",pins["bias_archive_sha256"])
    unpack_sidecar(c,output/"initialization",["manifest.json",*(f"client_{i}.pt" for i in range(4))],
                   pins["initialization_sha256"])
    for arm in ARMS:
        subprocess.run([sys.executable,"-B","-m",__spec__.name,"--workspace",str(workspace),
                        "--output",str(output),"--arm",arm],cwd=ROOT,check=True)
    rows={arm:json.loads((output/arm/"CPU_ARM.json").read_bytes()) for arm in ARMS}
    shared=[{k:v for k,v in row.items() if k!="bias_clients_verified"} for row in rows.values()]
    assert shared[0]==shared[1]==shared[2]
    assert [row["bias_clients_verified"] for row in rows.values()]==[0,4,4]
    manifest=json.loads((output/"initialization/manifest.json").read_bytes())
    initial={k:v["tensor_sha256"] for k,v in manifest["clients"].items()}
    assert initial==shared[0]["initial"]
    cache=json.loads((output/"sidecar/PHASE2A_CACHE_RECEIPT.json").read_bytes())
    write(output/"PHASE3A_CPU_PREFLIGHT.json",{"status":"CPU_LAUNCH_CHECK_PASSED","runtime_pins":pins,
          "initialization_tensor_sha256":initial,"bias_cache_receipt":cache["caches"],"arms":rows,
          "historical_seed1_match":"All 160 private first batches and full sampled-row identity trajectory",
          "isolated_cpu_and_training_only":True})
    print("CPU LAUNCH CHECK PASSED: all three arms match historical Seed 1 identities and each other.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--write-source-lock",action="store_true")
    args=parser.parse_args()
    if args.write_source_lock:
        write(LOCK,source_lock())
    elif args.arm:
        phase3_arm(args.workspace.resolve(),args.output.resolve(),args.arm)
    else:
        run(args.workspace.resolve(),args.output.resolve())
