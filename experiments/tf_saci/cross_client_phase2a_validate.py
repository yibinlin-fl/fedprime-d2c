"""Independently validate frozen Phase 2A outputs and audit historical M0 provenance."""
import argparse
import io
import json
from pathlib import Path
import tarfile
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from .cross_client_phase2a_bias import ARMS, CONTRACT, verify_cache
from .cross_client_phase2a_generate import pin, read, write
from .cross_client_phase2a_audit import sha
from .cross_client_phase2a_train import TRAIN_INPUT_SHA256
from .gate0 import SPLIT
from .stage5a_train import make_config


REPO = Path(__file__).resolve().parents[2]
A0_PIN = "47514880bb0838b28a78bf11bd4decb4970f553bee28727807f301b4c515c4bd"
REPLAY_PIN = "3e52bbf6a20f96df517869dc4836facaa72fd397b16533e0629703cbebfb3c76"
A0_SNAPSHOT = "moderate_asymhfl_erm_formal_s0_20261025"
A2_SNAPSHOT = "tf_saci_gate1_pilot_20261125/recovery_verified_ssa_poe_655958058862"


def audit_m0(workspace, out, training):
    historical=workspace/"outputs/openi_downloads"/A0_SNAPSHOT
    source=historical/"cle_v2_moderate_asymhfl_erm_formal_recovery_outputs.tar.gz"
    sha(source,A0_PIN)
    allowed={"config.resolved.json","local_batch_trace.jsonl","CONTRACT_asymhfl_erm.json","COMPLETION_asymhfl_erm.json",
             "asymhfl_erm.json"}
    raw={}
    terminal_models=[]
    with tarfile.open(source,"r|gz") as archive:
        for member in archive:
            n=Path(member.name).name
            if member.isfile() and n in allowed:
                if n in raw or member.size>100_000:
                    raise ValueError("Unexpected repeated/oversized A0 metadata")
                raw[n]=archive.extractfile(member).read()
            elif member.isfile() and "/checkpoints/" in member.name:
                terminal_models.append(n)
    assert set(raw)==allowed
    a0=json.loads(raw["config.resolved.json"])
    declared=json.loads(raw["CONTRACT_asymhfl_erm.json"])
    import hashlib
    if hashlib.sha256(raw["asymhfl_erm.json"]).hexdigest()!=declared["records"]["asymhfl_erm"]["sha256"].lower():
        raise ValueError("A0 launch contract does not hash to its config")
    timely=read(historical/"RUN_TIMING.json")
    old_trace=[json.loads(line) for line in raw["local_batch_trace.jsonl"].splitlines()]
    a2=workspace/"local_runs"/A2_SNAPSHOT
    new_trace=[json.loads(line) for line in (a2/"local_batch_trace.jsonl").read_bytes().splitlines()]
    replay_path=workspace/"local_runs/tf_saci_stage5a_20261208/engineering_acceptance/SEED0_REPLAY_ERM.json"
    replay=read(replay_path,REPLAY_PIN)
    planned=make_config(training,out/"check_only","erm",0,training/"initial_states",None,"cuda")
    legdat={k:v for k,v in a0["data"].items() if k not in ("private_root","public_root")}
    newdat={k:v for k,v in planned["data"].items() if k not in ("private_root","public_root")}
    old_method=json.loads(json.dumps(a0["method"]))
    new_method=json.loads(json.dumps(planned["method"]))
    for method in (old_method,new_method):
        del method["strict_fit_audit"]["split_path"]
    checkpoints_match=all(a0["checkpoints"][k]==planned["checkpoints"][k] for k in ("strict","require_all","save_final"))
    log_path=historical/"cle-moderate-ast411474266-log.txt"
    log=log_path.read_text(encoding="utf-8-sig")
    launch_evidence={
        "completion_manifest":json.loads(raw["COMPLETION_asymhfl_erm.json"])["complete"],
        "terminal_four_model_members":sorted(terminal_models)==[f"client_{c}.pt" for c in range(4)],
        "training_seed_and_model_architectures_exact":a0["seed"]==planned["seed"]==0 and a0["models"]==planned["models"],
        "training_and_optimizer_fields_exact":a0["train"]==planned["train"],
        "method_and_routing_fields_exact_modulo_split_path":old_method==new_method,
        "data_config_exact_modulo_mounts":legdat==newdat,
        "init_load_policy_exact":checkpoints_match,
        "a0_and_a2_private_first_batches":len(old_trace)==160 and old_trace==new_trace,
        "a0_seed0_cpu_two_round_replay":replay["status"]=="PASS",
        "a0_cloud_torch_cuda_torchvision_in_log": all(s in log for s in ("2.1.0+cu118","0.16.0+cu118","python3.10")),
    }
    if not all(launch_evidence.values()):
        print("A0 metadata checks with differences:",[k for k,v in launch_evidence.items() if not v],flush=True)
    return {
        "status":"HOLD_STRICT_M0_REUSE",
        "evidence":launch_evidence,
        "historical_recovery_archive":pin(source),"a0_config_resolved_sha256":hashlib.sha256(raw["config.resolved.json"]).hexdigest(),
        "a0_first_private_trace_sha256":hashlib.sha256(raw["local_batch_trace.jsonl"]).hexdigest(),
        "prior_a2_first_private_trace":pin(a2/"local_batch_trace.jsonl"),"seed0_cpu_replay":pin(replay_path),
        "historical_training_seconds_including_round_reports":timely["training_seconds"],
        "init_evidence":"Config and cloud log confirm strict four-client initialization. Frozen Gate 1 input and CPU replay pin the tensors; original A0 cloud log did not emit post-load tensor hashes.",
        "public_evidence":"5000 members at public seed 0 from the configuration and inherited loader; two-round CPU replay matched eight concrete batches. Historical forty-round cloud public batch hashes unavailable.",
        "private_evidence":"160 first-batch tensor records agree with original Seed 0 A2. Historical full private trajectories, optimization counts and exposure totals are unavailable as observed receipts.",
        "environment_evidence":"Cloud software packages are logged. Full runtime and launch hardware fingerprints are unavailable for historical A0.",
        "evaluation_evidence":"Stage 3 historical report evaluates round 40 on the frozen internal Dev. Phase 2A opened no Dev dataset or inference artifact.",
        "review_needed":"Author/reviewers must explicitly adjudicate historic M0 reuse under these coverage gaps. No third job is authorized.",
    }


def check_caches(workspace,out):
    training=workspace/"local_runs/tf_saci_gate1_pilot_20261125/openi_input_verified"
    inputs=read(training/"TRAINING_INPUT.json",TRAIN_INPUT_SHA256)
    receipt=read(out/"PHASE2A_CACHE_RECEIPT.json")
    actual=sha(out/"PHASE2A_INPUT_FINGERPRINTS.json",receipt["input_fingerprints_sha256"])
    stats=read(out/"PHASE2A_BIAS_STATISTICS.json")
    fp=read(out/"PHASE2A_INPUT_FINGERPRINTS.json")
    check={}
    split=training/SPLIT
    sha(split,inputs["files"][SPLIT])
    with np.load(split,allow_pickle=False) as s:
        for c in range(4):
            rows=s[f"client_{c}_fit"]
            root=training/"private"/f"client_{c}"
            y=np.load(root/"train_labels.npy",allow_pickle=False)[rows]
            sid=np.load(root/"train_source_indices.npy",allow_pickle=False)[rows]
            a2_path=Path(fp["clients"][str(c)]["a2_exact_training_cache"]["path"])
            sha(a2_path,inputs["files"][f"cache/client_{c}.npz"])
            with np.load(a2_path,allow_pickle=False) as a2:
                reference=float(np.sqrt(np.square(a2["bias"]).sum()/a2["bias"].size))
                folds=a2["fold"]
            record={}
            common=None
            for m in ARMS:
                key=f"{m}/client_{c}.npz"
                path=out/key
                sha(path,receipt["caches"][key]["sha256"])
                with np.load(path,allow_pickle=False) as a:
                    verify_cache(a,arm=m,client=c,sample_ids=rows,source_ids=sid,labels=y,
                                 contract_sha=sha(CONTRACT),input_fingerprints_sha=actual)
                    np.testing.assert_array_equal(a["fold"],folds)
                    active=a["active"]
                    for f in range(5):
                        nodes=stats["graph_by_fold"][str(f)][str(c)]["nodes"]
                        mask=np.isin(np.arange(10),nodes)
                        np.testing.assert_array_equal(active[folds==f],np.broadcast_to(mask,active[folds==f].shape))
                    if common is None:
                        common=active
                    else:
                        np.testing.assert_array_equal(common,active)
                    power=np.square(a["bias"]).sum()
                    rms=float(np.sqrt(power/a["bias"].size))
                    np.testing.assert_allclose(rms,reference,rtol=0,atol=1e-10)
                    zero=int(np.sum(~np.any(a["bias"]!=0.,axis=1)))
                    fallback=int((~active[np.arange(len(y)),y]).sum())
                    if zero!=fallback or power<=0:
                        raise ValueError("Bias signal degenerated or zero-row boundary shifted")
                    record[m]={"rms_independent":rms,"archived_target":reference,"fallback_rows":fallback,
                               "fit_rows":len(rows),"float32_max_abs_row_sum":float(np.max(np.abs(a["bias"].astype(np.float32).sum(1)))),
                               "strict_order_source_label_fold_support_verified":True}
            check[str(c)]=record
    return training,check


def verify(workspace,out):
    training,caches=check_caches(workspace,out)
    fairness=audit_m0(workspace,out,training)
    test_stream=io.StringIO()
    suite=unittest.defaultTestLoader.discover(str(REPO/"tests"),pattern="test_cross_client_phase2a*.py")
    report=unittest.TextTestRunner(stream=test_stream,verbosity=2).run(suite)
    status="PASS" if report.wasSuccessful() else "FAIL"
    results={"engineering_status":status,"phase2b_execution_status":"HOLD_AUTHOR_REVIEW",
             "gpu_or_actual_model_training_executed":False,"internal_dev_accessed":False,
             "test_suites":{"count":report.testsRun,"failures":len(report.failures),
                            "errors":len(report.errors),"complete_log":test_stream.getvalue()},
             "cache_independent_verification":caches,"historical_m0":fairness,
             "previous_graph_receipt":read(out/"PHASE2A_INPUT_FINGERPRINTS.json")["raw_projection_receipt"],
             "resolved_product_scope":"Partition Seed 0 gamma09; training adapter implemented, no launch entry",
             "history":"Phase 1 HOLD and historical STOP/HOLD judgments retained"}
    write(out/"PHASE2A_VALIDATION_RESULTS.json",results)
    print(test_stream.getvalue(),flush=True)
    if status!="PASS":
        raise SystemExit(1)


def artifact_manifest(out):
    names=("PHASE2A_VALIDATION_RESULTS.json","PHASE2A_BIAS_STATISTICS.json",
           "PHASE2A_INPUT_FINGERPRINTS.json","PHASE2A_CACHE_RECEIPT.json")
    files=[out/name for name in names]
    files.extend(out/arm/f"client_{c}.npz" for arm in ARMS for c in range(4))
    receipt=read(out/"PHASE2A_CACHE_RECEIPT.json")
    results=read(out/"PHASE2A_VALIDATION_RESULTS.json")
    for name,item in receipt["caches"].items():
        sha(out/name,item["sha256"])
    docs=("CLE_HFL_CROSS_CLIENT_PHASE2A_IMPLEMENTATION_ZH.md","CLE_HFL_CROSS_CLIENT_PHASE2A_VALIDATION_ZH.md",
          "CLE_HFL_CROSS_CLIENT_PHASE2B_PROTOCOL_DRAFT.md")
    versioned=list(Path(__file__).parent.glob("cross_client_phase2a*"))
    versioned += [Path(__file__).with_name("cross_client_phase2b_protocol_draft.json"),
                  *sorted((REPO/"tests").glob("test_cross_client_phase2a*.py")),
                  *(REPO/"docs/research/status"/doc for doc in docs)]
    write(out/"PHASE2A_ARTIFACT_MANIFEST.json",{"engineering_status":results["engineering_status"],
          "phase2b_execution_status":results["phase2b_execution_status"],"graph_core_commit":"319fd1b",
          "files":{p.relative_to(out).as_posix():pin(p) for p in files},
          "versioned_sha256":{p.relative_to(REPO).as_posix():sha(p) for p in sorted(versioned)}})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--manifest-only",action="store_true")
    a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.manifest_only:
            artifact_manifest(a.output)
        else:
            verify(a.workspace,a.output)
