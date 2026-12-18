"""After separate approval only: one new arm, Phase 3A fixed historical paired draws."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile

import numpy as np

from .cr_btd import ARM, PREFIX, SPEC, require, core_cost
from .cross_client_phase3b_decision import severe, number, point, bounds
from .rahfl_budget_stats import history
from scripts.openi_cr_btd_s1 import LOCK, lf, verify_sources, job, check_order, POLICY, N

EV = POLICY["evaluation"]
METRICS = EV["metrics"]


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
    require(final["status"]=="pending_cpu" and 0 < final["before_final_upload"] < 21600
            and s["status"]=="training_complete_dev_pending" and s["rounds"]==40 and s["arm"]==ARM
            and s["training"]==POLICY["training"] and s["protocol_lf_sha256"]==lf(SPEC)
            and s["paired"] is True and s["pairing"] == POLICY["pairing"]
            and all(s["artifacts_sha256"][k]==v for k,v in POLICY["pairing"].items())
            and s["actual_compute"]==POLICY["expected_compute"] and s["fit"]==POLICY["fit"]
            and s["exposure"]==POLICY["exposure"] and s["core_proxy_flops"]==core_cost(s["public_steps"])
            and s["core_total"]==sum(s["core_proxy_flops"].values()) and s["recovery_bytes"]>0
            and len(s["recovery_sha256"])==64 and s["source_lock_sha256"]==lf(LOCK), "training contract")
    for r,sub in ((20,"round_020/"),(30,"round_030/"),(40,"")):
        for c,arch in enumerate(POLICY["training"]["architectures"]):
            key = f"checkpoints/{sub}client_{c}.pt"
            require(s["checkpoints"][key]==dict(round=r,client=c,arch=arch,strict=True,finite=True,
                    fp32=True,sha256=s["artifacts_sha256"][key]), "missing verified checkpoint")
    require(s["endpoints"]=={f"client_{c}.pt":s["artifacts_sha256"][f"checkpoints/client_{c}.pt"]
                             for c in range(4)}, "endpoint hashes")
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


def top1(prob, labels, binding, w):
    """Entry minus exit over all eligible pairs. All clients have 9*14 pairs per source."""
    pred = prob.argmax(-1)
    require(pred.shape == (4,1000,15) and binding.shape == (4,10), "Grid shape")
    net = np.zeros((4,1000), dtype=np.int64)
    rows = []
    for c in range(4):
        enter = leave = 0
        require(len(set(binding[c])) == 10, "Map2 binding")
        for k, op in enumerate(binding[c]):
            hit = pred[c] == k
            valid = labels != k
            target = hit[:,op]
            ref_count = hit.sum(1) - target
            plus = valid*target*(14-ref_count)
            minus = valid*(~target)*ref_count
            net[c] += plus - minus
            enter += int(plus.sum())
            leave += int(minus.sum())
        p = prob[c].astype(float)
        rows.append(dict(entry=enter, exit=leave, pairs=126000, net_pp=100*(enter-leave)/126000,
                         confidence=float(p.max(-1).mean()),
                         entropy_nats=float(-(p*np.log(np.maximum(p,1e-300))).sum(-1).mean())))
    require(w.shape == (2000,1000) and np.all(w.sum(1)==1000), "shared source multiplicities")
    draws = net @ w.T
    return dict(clients=rows, net_pp=int(net.sum())*100/504000, net_count=int(net.sum()),
                confidence=float(np.mean([v["confidence"] for v in rows])),
                entropy_nats=float(np.mean([v["entropy_nats"] for v in rows]))), draws


def screen(primary, vs_m0, *, technical_pass):
    if technical_pass is not True:
        return {"decision":"TECHNICAL_HOLD"}
    gates = POLICY["screen"]
    harm = severe(vs_m0)
    tests = dict(dsa=point(primary,"dsa") <= number(gates["dsa_max"])
                 and bounds(primary,"dsa")[1] < 0,
                 top1=point(primary,"top1_net_pp") <= gates["top1_net_max_pp"]
                 and bounds(primary,"top1_net_pp")[1] < 0,
                 mixed=point(primary,"mixed") >= number(gates["mixed_min_pp"]),
                 utility=not any(harm.values()))
    return dict(decision="SCREENING_PASS" if all(tests.values()) else "STOP",
                tests=tests, severe_vs_m0=harm, descriptive_severe_vs_m2=severe(primary))


def analyze(workspace, history_dir, returns, out):
    from fedprime.utils.eval_resume import EvaluationGuard
    from .stage5a_dev_inference import load_dev
    from .stage5a_dev_metrics import compare, score, summarize_delta
    from .m2_s0_dev_stats import load_scores

    require(verify_sources(lf(LOCK))["launch_authorized"] is True, "locked")
    out.mkdir(parents=True,exist_ok=False)
    guard = EvaluationGuard(out/"CPU.jsonl",gpu=False)
    guard.set_phase("history")
    arms, raw = history(workspace, history_dir)
    dest = out/"predictions"
    inf, train = receive(returns,dest)
    labels,names,binding,views,manifest = load_dev(workspace,verify_files=True)
    require(job.sha(manifest)==EV["manifest_sha256"],"wrong Dev")
    check_order(views, EV)
    del views
    guard.set_phase(ARM)
    w = raw["source_multiplicities"].astype(float)
    w.flags.writeable = False
    new = load_scores(dest,ARM,inf)
    arms[ARM] = score(*new,labels,names,binding,w,guard,draw_block=64)
    old = history_dir/"analysis_seed1/predictions"
    base = load_scores(old,"m2",json.loads((old/"INFERENCE_RUN.json").read_bytes()))[0]
    diag = {}
    for name, p in ((ARM,new[0]),("m2",base)):
        diag[name], counts = top1(p,labels,binding,w)
        raw[name+"_top1_clients_pp"] = counts*100/126000
        raw[name+"_top1_pp"] = counts.sum(0)*100/504000
        raw[name+"_top1_counts"] = counts.astype(np.int64)
    delta = raw[ARM+"_top1_counts"]-raw["m2_top1_counts"]
    raw["paired_top1_pp"] = delta.sum(0)*100/504000
    raw["paired_top1_clients_pp"] = delta*100/126000
    top = summarize_delta((diag[ARM]["net_count"]-diag["m2"]["net_count"])*100/504000,
                          raw["paired_top1_pp"])
    top["clients"] = [summarize_delta(a["net_pp"]-b["net_pp"], raw["paired_top1_clients_pp"][i])
                      for i,(a,b) in enumerate(zip(diag[ARM]["clients"],diag["m2"]["clients"]))]
    pairs = {}
    for base in ("m2","m0"):
        pairs[base], _ = compare(arms,ARM,base)
        for key in METRICS:
            raw[ARM+"_"+key] = arms[ARM][1][key]
            raw[ARM+"_"+key+"_clients"] = np.stack([row[key] for row in arms[ARM][2]])
            for suffix in ("","_clients"):
                raw["minus_"+base+"_"+key+suffix] = raw[ARM+"_"+key+suffix] - raw[base+"_"+key+suffix]
    pairs["m2"]["top1_net_pp"] = top
    require(all(np.isfinite(v).all() for v in raw.values()), "nonfinite statistics")
    draws = out/"BTD_DRAWS.npz"
    with draws.open("xb") as f:
        np.savez_compressed(f,**raw)
    job.write(out/"BTD_RESULTS.json",dict(arms={k:v[0] for k,v in arms.items()},
              candidate_minus=pairs, grid_diagnostics=diag, provenance=EV["provenance"],
              decision=screen(pairs["m2"],pairs["m0"],technical_pass=True),
              cost={k:train[k] for k in ("core_proxy_flops","weight_cpu_seconds","training_seconds")},
              training_complete_sha256=train["training_complete_sha256"], source_lock_sha256=lf(LOCK),
              source_draws_sha256=EV["draws_file_sha256"], draws_sha256=job.sha(draws),
              archive="task receipt only",resource=guard.summary()))


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    parser = argparse.ArgumentParser()
    for key in ("workspace","history_dir","returns","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        analyze(**vars(parser.parse_args()))
