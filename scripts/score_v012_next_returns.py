"""CPU-only acceptance and paired V1 statistics for the original and recovery V0.12 returns.
Run python -B -m scripts.score_v012_next_returns <D:/.../cle_v012_next_20261221> <new output directory>.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json
import re
import sys
import tarfile
from pathlib import Path
import numpy as np

from fedprime.utils.eval_resume import EvaluationGuard
from experiments.tf_saci import v012_next_stats as stats
from experiments.tf_saci.v012_next import ARMS, SPEC, require
from experiments.tf_saci.cr_btd import core_cost
from experiments.tf_saci.external_s1_stats import KEYS, extra, history, active_scores
from scripts import analyze_cle_dsa_transitions as tr
from scripts import openi_v012_recovery_dev as recovery
from scripts.openi_v012_next_s1 import verify_sources, lf, ROOT, job

A, B, C = ARMS
R = "recovery_dev"
EXT = ROOT/"deliverables/cle_hfl_v012_external_results_20261220/EXTERNAL_S1_RESULTS.json"
TRAIN = "c6e2671820456296c1aee4123b0ee624fd841982"
RECOVER = "75397a5abe0f7192855db0f0d9def2590c00a56d"
read = tr.checked


def save(path, data):
    def native(x):
        if isinstance(x, (np.generic, np.ndarray)):
            return x.tolist()
        raise TypeError(type(x))
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, default=native, indent=2)
        f.write("\n")


def train_receipt(d, name, task, pins, hashes):
    folder = d/name/"returns"
    prefix = "cle_"+name+"_"
    r = read(folder/(prefix+"STATUS.json"))
    key = task["args"]["source_lock_sha256"]
    lock, p = verify_sources(name, key)
    require(lock["launch_authorized"] and p["status"] == "FROZEN" and r["source_lock_sha256"] == key
            and r["protocol_lf_sha256"] == lf(SPEC) and r["status"] == "training_complete_dev_pending"
            and r["training_seed"] == 1 and r["partition_seed"] == 0 and r["rounds"] == 40
            and r["paired"] and r["fresh_adam"] and r["gamma0_bias"] == p.get("bias")
            and all(r[k] == p[k] for k in ("arm","training","fit","pairing","method","auxiliary"))
            and r["actual_compute"] == p["expected_compute"]
            and r["error_exposures"] == p["expected_error_exposures"]
            and all(r["artifacts_sha256"][k] == v for k,v in p["pairing"].items())
            and 0 < r["training_seconds"] <= r["elapsed_before_pack_seconds"] < 21600
            and {k:v for k,v in r["environment"].items() if k != "gpu_uuid"} == p["environment_except_uuid"],
            name+" training or pairing")
    steps = r["public_steps"]
    require(len(steps) == 4 and 480 <= sum(steps) <= 640 and r["public_upload_bytes"] == 3276800
            and r["merged_download_bytes"] == sum(steps)*5120 and r["core_proxy_flops"] == core_cost(steps)
            and r["main_core"] == sum(r["core_proxy_flops"].values())
            and r["complete_core"] == r["main_core"]+sum(p["auxiliary"][k] for k in ("stage1_core","identification_core")),
            "compute")
    data = {k:v for k,v in r.items() if k not in ("training_complete_sha256","recovery_sha256","recovery_bytes")}
    require(tr.digest((json.dumps(data,indent=2,allow_nan=False)+"\n").encode()) == r["training_complete_sha256"],
            "training digest")
    for n, sub in ((20,"round_020/"),(30,"round_030/"),(40,"")):
        for i, arch in enumerate(r["training"]["architectures"]):
            f = f"client_{i}.pt"
            path = "checkpoints/"+sub+f
            h = r["artifacts_sha256"][path]
            require(r["checkpoints"][path] == dict(round=n,client=i,arch=arch,strict=True,
                    finite=True,fp32=True,sha256=h) and (n != 40 or r["endpoints"][f] == h), path)
    log = (folder/(prefix+"TRAIN.log")).read_text(encoding="utf8")
    rounds = re.findall(r"\[round (\d+)\] evaluation=sealed local_loss=(\S+) col_loss=(\S+)", log)
    require([int(x[0]) for x in rounds] == list(range(40))
            and np.isfinite(np.array([x[1:] for x in rounds],float)).all(), "training log")
    if name != A:
        pin = pins["models"][name]
        require(hashes[prefix+"STATUS.json"] == pin["status_sha256"]
                and hashes[prefix+"HOLD.json"] == pin["hold_sha256"]
                and r["recovery_sha256"] == hashes[pin["file"]] == pin["sha256"]
                and (folder/pin["file"]).stat().st_size == r["recovery_bytes"] == pin["bytes"]
                and all(r[k] == pin[k] for k in ("source_lock_sha256","training_complete_sha256","endpoints")),
                "Recovery link")
        with tarfile.open(folder/pin["file"], "r|gz") as tar:
            expected = dict(r["artifacts_sha256"], **{"TRAINING_COMPLETE.json":r["training_complete_sha256"]})
            for m in tar:
                rel = m.name.removeprefix("outputs/"+name+"/")
                if rel in expected:
                    require(m.isfile() and m.size < 128*2**20 and tr.digest(tar.extractfile(m).read()) == expected.pop(rel),rel)
            require(not expected, "missing Recovery evidence "+str(list(expected)[:2]))
    else:
        require(not (folder/(prefix+"HOLD.json")).exists() and r["recovery_bytes"]>0
                and len(r["recovery_sha256"])==64,"ERM status")
    return r


def predictions(d, dest, names, training, pins, p, hashes):
    direct = names == (A,)
    folder = d/(A if direct else R)/"returns"
    prefix = "cle_"+(A if direct else "v012_recovery_dev")+"_"
    end = read(folder/(prefix+("INFER.json" if direct else "STATUS.json")))
    require(end["predictions_sha256"] == hashes[prefix+"predictions.tar.gz"]
            and end["log_sha256"] == hashes[prefix+("TRAIN.log" if direct else "INFER.log")], "prediction digest")
    expected = {"INFERENCE_RUN.json"} | {f"{name}/client_{i}.npz" for name in names for i in range(4)}
    with tarfile.open(folder/(prefix+"predictions.tar.gz"),"r|gz") as t:
        for m in t:
            require(m.isfile() and m.name in expected and 0 < m.size < 4*2**20, m.name)
            expected.remove(m.name)
            target = dest/m.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(t.extractfile(m).read())
    require(not expected, "prediction inventory")
    inf = read(dest/"INFERENCE_RUN.json")
    ev = p["evaluation"]
    require(inf["row_order"] == ev["row_order"] and inf["dev_manifest_sha256"] == ev["manifest_sha256"]
            and inf["batch_size"] == 64 and inf["fp32_tf32_disabled"] and inf["deterministic"]
            and inf["round"] == 40 and inf["training_seed"] == 1 and set(inf["outputs"]) == set(names)
            and {k:v for k,v in inf["environment"].items() if k!="gpu_uuid"} == p["environment_except_uuid"],"Dev")
    if direct:
        r = training[A]
        require(end["status"]=="pending_cpu" and 0 < end["before_final_upload"] < 21600
                and end["training_status_sha256"] == hashes[prefix+"STATUS.json"]
                and inf["model_pins"] == {A:{"endpoints":r["endpoints"]}}
                and all(inf[k]==r[k] for k in ("training_complete_sha256","source_lock_sha256","environment")),"ERM")
    else:
        require(end["status"]=="predictions_pending_cpu" and 0 < end["before_upload"] < 3000
                and end["code_sha256"] == inf["code_sha256"] == recovery.fingerprint()
                and inf["mode"] == end["mode"] == "recover_s1" and inf["train"] is False
                and inf["model_views"] == ev["model_views"] and inf["model_pins"] == pins["models"]
                and all(inf[k] == pins[k] for k in ("dev_sha256","protocol_lf_sha256","training_commit")),"recovery")
    for name in names:
        grid,clean,corrupt = active_scores(dest,name,inf)
        require(grid.shape==(4,1000,15,10) and clean.shape==(4,1000) and corrupt.shape==(4,1000,15)
                and grid.dtype==np.float32 and clean.dtype==corrupt.dtype==np.bool_ and np.isfinite(grid).all()
                and grid.min() >= 0 and np.max(abs(grid.sum(-1)-1)) < 1e-5, "prediction arrays")
    return dict(inference=inf, final=end)


def accept(d, out, guard):
    base, rec = read(d/"EXECUTION.json"),read(d/R/"EXECUTION.json")
    require(base["remote"]==TRAIN and rec["remote"]==RECOVER and rec["previous"]==TRAIN
            and lf(SPEC)==base["formal_protocol_lf"] and lf(Path(stats.__file__))==base["stats_lf"]
            and lf(ROOT/"docs/research/status/CLE_HFL_EVALUATION_V1_ZH.md")==base["evaluation_lf"]
            and lf(ROOT/base["entry"])==base["entry_lf"] and lf(ROOT/rec["entry"])==rec["entry_lf"],"versions")
    pins, p = recovery.contract(rec["args"]["code_sha256"])
    require(pins["training_commit"]==TRAIN,"training version")
    files = {f.name:job.sha(f) for arm in (*ARMS,R) for f in (d/arm/"returns").glob("cle_*") if f.is_file()}
    training = {}
    for name in ARMS:
        guard.set_phase("training "+name)
        training[name] = train_receipt(d,name,base["tasks"][name],pins,files)
    require(training[A]["pairing"]==training[B]["pairing"],"gamma0 pair")
    pred = {key:predictions(d,out/key,names,training,pins,p,files)
            for key,names in ((A,(A,)),(R,(B,C)))}
    print("Training and recovery receipts, 36 checkpoint records and 372000 predictions verified",flush=True)
    return dict(training=training, returns_sha256=files, prediction_receipts=pred,
                scope="ERM checkpoint evidence via cloud strict receipts only. B/C entire Recovery archives and internal hashes checked; original inference HOLD retained.",
                protocol_lf=lf(SPEC),evaluation_lf=base["evaluation_lf"],stats_lf=base["stats_lf"],
                training_commit=TRAIN,recovery_commit=RECOVER)


def cached(folder, name, point, raw, y, binding, weights):
    """Validate history and reuse immutable utility and DSA draws; derive the V1 conditional contrasts."""
    inf = read(folder/"INFERENCE_RUN.json")
    grid, clean, corrupt = active_scores(folder,name,inf)
    metrics = tr.EV["metrics"]
    draws = {k:raw[name+"_"+k] for k in metrics}
    clients = [{k:raw[name+"_"+k+"_clients"][i] for k in metrics} for i in range(4)]
    w = np.vstack([np.ones(1000),weights])
    levels,resp,correct,counts = tr.describe(grid.astype(float),clean,corrupt,y,binding,point,w,
                                             (draws["dsa"],raw[name+"_dsa_clients"]))
    data,ext,_ = extra(counts,w)
    for level in data:
        levels[level].update(data[level])
    return dict(arm=name,levels=levels, response=np.concatenate([resp,ext],axis=-1), counts=counts,
                correct=correct, pred=grid.argmax(-1),point=point,draws=draws,clients=clients)


def run(d, out):
    require(__debug__, "enable assertions")
    out.mkdir(parents=True, exist_ok=False)
    guard = EvaluationGuard(out/"CPU.jsonl",gpu=False)
    guard.set_phase("accept")
    tech = accept(d,out,guard)
    save(out/"ACCEPTED.json",tech)
    guard.set_phase("historical references")
    workspace = ROOT.parents[1]
    hist = d.parent/"phase3a_cloud_eval_20261212"
    prev, raw = history(workspace,hist)
    weights = raw["source_multiplicities"]
    fingerprint = stats.validate_draws(weights)
    ev = stats.policy(C)["evaluation"]
    require(all(ev[k]==tr.EV[k] for k in ("source_ids","manifest_sha256","row_order","bootstrap","metrics",
            "draws_file_sha256","training_acceptance","phase3a_receipt","results_sha256","history_bundle_sha256")), "Dev pins")
    require(fingerprint==read(SPEC)["decision_candidates"]["specificity"]["matrix"],"matrix identity")
    old = read(tr.PRIOR/"GRID_DSA_DIAGNOSTIC.json")
    y,binding = tr.dev(workspace/"local_runs/tf_saci_cc_mix_stage1_20261201/internal_dev",old)
    ext = read(EXT)
    j = "jtt_s1"
    home = d.parent/"cle_v012_external_s1_20261219"
    folder = home/j/"analysis_v1"
    proof = ext["technical_arms"][j]
    for file,h in proof["scorer_outputs"].items():
        require(job.sha(home/file)==h,file)
    require(ext["technical"]=="PASS" and proof["inputs"]["cle_jtt_s1_predictions.tar.gz"]==
            job.sha(home/j/"returns/cle_jtt_s1_predictions.tar.gz"),"JTT20")
    with np.load(folder/"DRAWS.npz", allow_pickle=False) as z:
        require(np.array_equal(z["source_multiplicities"],weights),"JTT20 draws")
        raw.update({k:z[k] for k in z if k.startswith(j+"_")})
    methods = {n:cached(hist/"analysis_seed1/predictions",n,prev[n][0],raw,y,binding,weights) for n in ("m0","m2")}
    # The historical JTT scorer saved the V1 summary and source-wise counts, not an arm_scores point.
    inf = read(folder/"predictions/INFERENCE_RUN.json")
    grid,clean,corrupt = active_scores(folder/"predictions",j,inf)
    correct = grid.argmax(-1)==y[None,:,None]
    require(np.array_equal(tr.counts(grid.argmax(-1),y,binding,correct),raw[j+"_ABC_net"])
            and read(folder/"RESULTS.json")["response_keys"]==KEYS,"JTT20 pairing")
    methods[j] = dict(arm=j,levels=ext["methods"][j],response=raw[j+"_responses"],correct=correct,
                      pred=grid.argmax(-1),counts=raw[j+"_ABC_net"],
                      draws={k:raw[j+"_"+k] for k in ev["metrics"]},
                      clients=[{k:raw[j+"_"+k+"_clients"][i] for k in ev["metrics"]} for i in range(4)])
    for name,row in methods.items():
        for k in ev["metrics"]+KEYS:
            tr.close(row["levels"]["overall"][k],ext["methods"][name]["overall"][k])
    for n in ARMS:
        guard.set_phase("score "+n)
        key = A if n==A else R
        methods[n] = stats.score_accepted(out/key,n,tech["prediction_receipts"][key]["inference"],
                                          y,old["operator_order"],binding,weights,guard)
        print(n,methods[n]["levels"]["overall"],flush=True)
    guard.set_phase("contrasts")
    pairs = {left+"-"+right:stats.compare(methods[left],methods[right],y,binding,weights) for left,right in
             ((B,A),("m2",C),(C,"m0"),(C,j),("m2","m0"))}
    records = {k:dict(arm=k,gamma=0 if k in (A,B) else .9,source_ids=ev["source_ids"],row_order=ev["row_order"],
                      manifest=ev["manifest_sha256"],round=40,weights=weights,
                      dsa=row["levels"]["overall"]["dsa"],dsa_draws=row["draws"]["dsa"])
               for k,row in methods.items() if k in (A,B,"m0","m2")}
    did = stats.difference_in_differences(records)
    archive = {"source_multiplicities":weights}
    for k in ("draws","g0_draws","g09_draws"):
        archive["did_"+k] = did.pop(k)
    for n,row in methods.items():
        archive[n+"_ABC_net"] = row["counts"]
        archive[n+"_responses"] = row["response"]
        for k in ev["metrics"]:
            archive[n+"_"+k] = row["draws"][k]
            archive[n+"_"+k+"_clients"] = np.stack([cl[k] for cl in row["clients"]])
    for label,pair in pairs.items():
        left,right = [methods[pair[k]] for k in ("left","right")]
        both = left["correct"] & right["correct"]
        for arm in (left,right):
            archive[label+"_both_"+arm["arm"]] = tr.counts(arm["pred"],y,binding,both)[:,:,:3]
    safety = stats.safety(pairs[B+"-"+A])
    comp = stats.competitiveness(pairs["m2-"+C],m2_core=ext["budget"]["historical"]["m2s1"]["estimate_core_TFLOP"]*1e12,
                                 jtt5_complete_core=tech["training"][C]["complete_core"])
    guard.set_phase("write")
    np.savez_compressed(out/"DRAWS.npz",**archive)
    save(out/"V012_RESULTS.json",dict(technical="PASS",**tech,analysis_lf=lf(Path(__file__)),
         historical_sha256=job.sha(EXT),historical_core=ext["budget"]["historical"],jtt20_cost=proof["cost"],
         interpretation="HOLD_DEV_PROVENANCE. Fixed Seed 1 Dev models. Costs analytic, offline and runtime separate.",
         source_contract=ev,bootstrap_sha256=fingerprint,draws_sha256=job.sha(out/"DRAWS.npz"),
         response_keys=KEYS,response_axes="C0..C3, overall; point, 2000 draws; response_keys",
         methods={k:v["levels"] for k,v in methods.items()}, comparisons=pairs,
         safety=safety,specificity=did,competitiveness=comp,resources=guard.summary()))
    print(safety,did,comp)


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
