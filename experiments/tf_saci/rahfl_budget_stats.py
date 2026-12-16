"""After separate approval only: one new arm, Phase 3A fixed historical paired draws."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile

import numpy as np

from .rahfl_budget import ARM, N, POLICY, PREFIX, SPEC, require, validate_work
from scripts.openi_rahfl_budget_s1 import LOCK, lf, verify_sources, job, check_order

EV = POLICY["evaluation"]
METRICS = EV["metrics"]


def history(workspace, history_dir):
    root = history_dir/"analysis_seed1"
    train = workspace/"local_runs/tf_saci_cross_client_phase3a_20261211/PHASE3A_TRAINING_ACCEPTANCE.json"
    receipt = root/"predictions/INFERENCE_RUN.json"
    path = root/"stats/PHASE3A_DEV_RESULTS.json"
    draws = root/"stats/PHASE3A_SOURCE_BOOTSTRAP_DRAWS.npz"
    bundle = history_dir/"returns/formal/phase3a_dev_formal_predictions.tar.gz"
    for file, key in [(train,"training_acceptance"),(receipt,"phase3a_receipt"),(path,"results_sha256"),
                      (draws,"draws_file_sha256"),(bundle,"history_bundle_sha256")]:
        require(job.sha(file)==EV[key], "Phase 3A asset mismatch " + key)
    inf, scores, ta = (json.loads(p.read_bytes()) for p in (receipt,path,train))
    require(inf == scores["inference"] and inf["acceptance_sha256"] == EV["training_acceptance"]
            and inf["round"] == 40 and inf["batch_size"] == 64 and inf["fp32_tf32_disabled"]
            and inf["deterministic"] and inf["dev_manifest_sha256"] == EV["manifest_sha256"]
            and {k:v for k,v in inf["environment"].items() if k!="gpu_uuid"} == POLICY["environment_except_uuid"]
            and scores["bootstrap"]["sha256"] == EV["draws_file_sha256"], "Phase 3A run identity")
    for arm in ("m0","m1","m2"):
        ref = ta["training_arms"][arm]
        pins = inf["model_pins"][arm]
        require(ref["archive_sha256"] == pins["sha256"] and ref["checkpoints_sha256"]["40"] == pins["endpoints"],
                "wrong historical endpoint")
        for c in range(4):
            name = f"client_{c}.npz"
            require(job.sha(root/"predictions"/arm/name)==inf["outputs"][arm][name], "historical prediction drift")
    with np.load(draws,allow_pickle=False) as z:
        raw = {k:z[k] for k in z.files}
    w = raw["source_multiplicities"]
    require(w.shape == (2000,1000) and (w.sum(1)==1000).all() and w.dtype==np.uint16, "draws")
    arms = {}
    for arm in ("m0","m1","m2"):
        arms[arm] = (scores["arms"][arm], {k:raw[f"{arm}_{k}"] for k in METRICS},
                     [{k:raw[f"{arm}_{k}_clients"][c] for k in METRICS} for c in range(4)])
    return arms, raw


def receive(folder, dest):
    def src(suffix):
        return folder/f"{PREFIX}_{suffix}"
    require(not src("HOLD.json").exists(), "cloud hold")
    s, final = [json.loads(src(k).read_bytes()) for k in ("STATUS.json","INFER.json")]
    for k, field in (("STATUS.json","training_status"),("TRAIN.log","log"),("predictions.tar.gz","predictions")):
        require(job.sha(src(k))==final[field+"_sha256"],"return drift " + k)
    complete = {k:v for k,v in s.items() if k not in ("training_complete_sha256","recovery_sha256","recovery_bytes")}
    require(hashlib.sha256((json.dumps(complete,indent=2,allow_nan=False)+"\n").encode()).hexdigest()
            == s["training_complete_sha256"],"training receipt")
    require(final["status"]=="pending_cpu" and final["before_final_upload"]<21600
            and s["status"]=="training_complete_dev_pending" and s["rounds"]==N and s["arm"]==ARM
            and s["training"]==POLICY["training"] and s["protocol_lf_sha256"]==lf(SPEC)
            and s["pairing"]==POLICY["pairing_sha256"] and s["exposure"]==[4096*N]*4
            and s["core_flops"]==validate_work(s["work"]) and s["recovery_bytes"]>0
            and len(s["recovery_sha256"])==64 and s["source_lock_sha256"]==lf(LOCK), "training contract")
    require(s["endpoints"]=={f"client_{c}.pt":s["artifacts"][f"checkpoints/client_{c}.pt"] for c in range(4)},
            "endpoint hashes")
    expected = {"INFERENCE_RUN.json"} | {f"{ARM}/client_{c}.npz" for c in range(4)}
    with tarfile.open(src("predictions.tar.gz"),"r|gz") as tar:
        for member in tar:
            require(member.isfile() and member.name in expected and 0 < member.size < (4<<20),"member")
            expected.remove(member.name)
            target = dest/member.name
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as handle:
                handle.write(tar.extractfile(member).read())
    require(not expected, "missing prediction")
    inf = json.loads((dest/"INFERENCE_RUN.json").read_bytes())
    require(inf["environment"]==s["environment"] and inf["environment"].get("gpu_uuid")
            and {k:v for k,v in inf["environment"].items() if k!="gpu_uuid"}==POLICY["environment_except_uuid"]
            and inf["training_complete_sha256"]==s["training_complete_sha256"]
            and inf["model_pins"]=={ARM:{"endpoints":s["endpoints"]}} and inf["source_lock_sha256"]==lf(LOCK)
            and inf["row_order"]==EV["row_order"] and inf["dev_manifest_sha256"]==EV["manifest_sha256"]
            and inf["training_seed"]==1 and inf["round"]==N and inf["batch_size"]==64
            and inf["fp32_tf32_disabled"] and inf["deterministic"], "inference contract")
    return inf, s


def analyze(workspace, history_dir, returns, out):
    require(verify_sources(lf(LOCK))["launch_authorized"] is True,"locked")
    from fedprime.utils.eval_resume import EvaluationGuard
    from .stage5a_dev_inference import load_dev
    from .stage5a_dev_metrics import compare, score
    from .m2_s0_dev_stats import load_scores
    out.mkdir(parents=True,exist_ok=False)
    guard = EvaluationGuard(out/"CPU.jsonl",gpu=False)
    guard.set_phase("history")
    arms, raw = history(workspace,history_dir)
    dest = out/"predictions"
    inf, train = receive(returns,dest)
    labels,names,binding,views,manifest = load_dev(workspace,verify_files=True)
    require(job.sha(manifest)==EV["manifest_sha256"],"wrong Dev")
    check_order(views, EV)
    del views
    guard.set_phase(ARM)
    w = raw["source_multiplicities"].astype(float)
    w.flags.writeable = False
    arms[ARM] = score(*load_scores(dest,ARM,inf),labels,names,binding,w,guard,draw_block=64)
    pair,_ = compare(arms,"m2",ARM)
    for k in METRICS:
        for suffix,values in [("",arms[ARM][1][k]),("_clients",np.stack([x[k] for x in arms[ARM][2]]))]:
            raw[f"{ARM}_{k}{suffix}"] = values
            raw[f"delta_{k}{suffix}"] = raw[f"m2_{k}{suffix}"] - values
    require(all(np.isfinite(x).all() for x in raw.values()),"nonfinite bootstrap")
    draws = out/"BUDGET_DRAWS.npz"
    with draws.open("xb") as stream:
        np.savez_compressed(stream,**raw)
    job.write(out/"BUDGET_RESULTS.json", dict(arms={k:v[0] for k,v in arms.items()},m2_minus_rahfl=pair,
              provenance=EV["provenance"],decision="AWAIT_JOINT_REVIEW",core_flops=train["core_flops"],
              training_complete_sha256=train["training_complete_sha256"],source_lock_sha256=lf(LOCK),
              archive_verification="cloud receipt only",source_draws_sha256=EV["draws_file_sha256"],
              draws_sha256=job.sha(draws),resource=guard.summary()))


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    parser = argparse.ArgumentParser()
    for key in ("workspace","history_dir","returns","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        analyze(**vars(parser.parse_args()))
