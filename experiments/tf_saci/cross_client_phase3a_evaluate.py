"""Resumable frozen Dev evaluation of an independently accepted Seed 1 triplet."""
import argparse
from pathlib import Path

import numpy as np

from fedprime.utils.eval_resume import EvaluationGuard
from scripts.openi_tf_saci_phase3a_entry import ARMS

from .cross_client_phase2b_evaluate import collision_groups, infer, stratified_dsa, validated_inference
from .cross_client_phase3a_decision import decide
from .stage5a_dev_metrics import active_scores, compare, score, summarize_delta
from .stage5a_recovery import digest, read_json, require, write_json


def run(workspace, accepted, output, cached):
    receipt=read_json(accepted)
    require(receipt["status"]=="TRAINING_TRIPLET_ACCEPTED" and receipt["strict_seed"]==1
            and set(receipt["training_arms"])==set(ARMS), "Accept the three Seed 1 archives first")
    for entry in receipt["training_arms"].values():
        require(digest(Path(entry["archive"]))==entry["archive_sha256"], "Accepted archive changed")
    output.mkdir(parents=True,exist_ok=True)
    require(not (output/"PHASE3A_DEV_RESULTS.json").exists(), "Keep the original output; choose a new result directory")
    source=cached or output
    if cached is None and not (source/"INFERENCE_RUN.json").is_file():
        import psutil
        require(psutil.virtual_memory().percent <= 75, "GPU startup blocked above 75% host memory")
        guard=EvaluationGuard(output/"GPU_TELEMETRY.jsonl",gpu=True)
        guard.observe(force=True)
        infer(workspace,accepted,output,64,receipt,guard,arms=ARMS)
        return  # CPU statistics run in a fresh process, without a GPU context.
    guard=EvaluationGuard(output/"SCORING_TELEMETRY.jsonl",gpu=False)
    guard.set_phase("accept frozen Dev predictions")
    labels,names,binding,manifest,inference=validated_inference(workspace,accepted,source)
    require(set(inference["outputs"])==set(ARMS), "Prediction arm set differs")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        evaluate(workspace,output,source,inference,labels,names,binding,manifest,guard)


def evaluate(workspace,output,source,inference,labels,names,binding,manifest,guard):
    rng=np.random.default_rng(20261201)
    weights=np.stack([np.bincount(rng.integers(len(labels),size=len(labels)),minlength=len(labels))
                      for _ in range(2000)]).astype(float)
    groups=collision_groups(workspace,labels,binding)
    arms,slices={},{}
    for a in ARMS:
        guard.set_phase(f"score {a}")
        pred=active_scores(source,a,inference)
        arms[a]=score(*pred,labels,names,binding,weights,guard,draw_block=64)
        slices[a]=stratified_dsa(pred[0],labels,binding,groups,weights)
        del pred
    comparisons,raw={},{}
    for base in ("m0","m1"):
        public,gate=compare(arms,"m2",base)
        public["dsa_collision_slices"]=[
            {"client":c,"collision":group,"cells":n,
             **(summarize_delta(point-slices[base][c,group][1],draws-slices[base][c,group][2]) if n else {})}
            for (c,group),(n,point,draws) in slices["m2"].items()]
        comparisons[f"m2_vs_{base}"]=public
        raw[base]=gate
    rows={a:row[0] for a,row in arms.items()}
    guard.set_phase("finish evidence")
    draws={"source_multiplicities":weights.astype(np.uint16)}
    for a,(_,pooled,clients) in arms.items():
        for key,values in pooled.items():
            draws[f"{a}_{key}"]=values
            draws[f"{a}_{key}_clients"]=np.stack([row[key] for row in clients])
    draw_path=output/"PHASE3A_SOURCE_BOOTSTRAP_DRAWS.npz"
    if draw_path.exists():
        from uuid import uuid4
        draw_path=output/f"PHASE3A_SOURCE_BOOTSTRAP_DRAWS.{uuid4().hex}.npz"
    with draw_path.open("xb") as handle:
        np.savez_compressed(handle,**draws)
    write_json(output/"PHASE3A_DEV_RESULTS.json",{"status":"INTERNAL_DEV_EVALUATION_COMPLETE",
        "dev_provenance":"HOLD_DEV_PROVENANCE","inference":inference,"manifest_sha256":digest(manifest),
        "arms":rows,"operators":names,"bootstrap":{"draws":2000,"seed":20261201,"source_count":len(labels),
        "unit":"shared source image with fixed weights","artifact":draw_path.name,"sha256":digest(draw_path)},"comparisons":comparisons,
        "decision":decide(rows,raw["m1"],raw["m0"],technical_pass=True),"resources":guard.summary()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("workspace","acceptance","output","cached_inference"):
        p.add_argument(f"--{arg.replace('_','-')}",type=Path,required=arg!="cached_inference")
    a=p.parse_args()
    run(a.workspace.resolve(),a.acceptance.resolve(),a.output.resolve(),
        a.cached_inference.resolve() if a.cached_inference else None)
