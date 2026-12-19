"""Post-return CPU scoring. One external arm and its two contrasts per invocation."""
import argparse
import json
import os
from pathlib import Path
import tarfile

import numpy as np

from scripts import analyze_cle_dsa_transitions as tr
from scripts.openi_external_s1 import ARMS, paths, job, lf, require, verify_sources
from .cr_btd import core_cost
from .rahfl_budget_stats import history
from .stage5a_dev_metrics import active_scores, score

KEYS = tr.METRICS + ["unbound_pct", "coverage_pct"]
LEVELS = tr.LEVELS


def receive(folder, dest, arm):
    prefix = "cle_" + arm
    def item(suffix):
        return folder/f"{prefix}_{suffix}"
    require(not item("HOLD.json").exists(), "cloud HOLD")
    end = json.loads(item("INFER.json").read_bytes())
    for suffix, key in [("STATUS.json","training_status"), ("TRAIN.log","log"),
                        ("predictions.tar.gz","predictions")]:
        job.verify(item(suffix), end[key+"_sha256"])
    rec = json.loads(item("STATUS.json").read_bytes())
    lock, spec = verify_sources(arm, rec["source_lock_sha256"])
    require(lock["launch_authorized"] is True and rec["arm"] == arm and rec["paired"]
            and rec["protocol_lf_sha256"] == lf(paths(arm)[0]) and rec["fresh_adam"]
            and rec["status"] == "training_complete_dev_pending" and rec["rounds"] == 40
            and end["status"] == "pending_cpu" and 0 < end["before_final_upload"] < 21600
            and rec["actual_compute"] == spec["expected_compute"] and rec["pairing"] == spec["pairing"]
            and all(rec["artifacts_sha256"][k] == v for k,v in spec["pairing"].items())
            and rec["error_exposures"] == spec["expected_error_exposures"]
            and all(rec[key] == spec[key] for key in ("training","fit","method","auxiliary"))
            and rec["public_upload_bytes"] == 3276800
            and rec["merged_download_bytes"] == 5120*sum(rec["public_steps"])
            and sum(rec["public_steps"]) >= 480 and len(rec["public_steps"]) == 4
            and rec["core_proxy_flops"] == core_cost(rec["public_steps"])
            and rec["main_core"] == sum(rec["core_proxy_flops"].values())
            and rec["complete_core"] == rec["main_core"] + sum(spec["auxiliary"][k] for k in
                                                               ("stage1_core","identification_core"))
            and rec["recovery_bytes"] > 0 and len(rec["recovery_sha256"]) == 64, "training receipt")
    data = {k:v for k,v in rec.items() if k not in ("training_complete_sha256","recovery_sha256","recovery_bytes")}
    require(tr.digest((json.dumps(data,indent=2,allow_nan=False)+"\n").encode()) == rec["training_complete_sha256"],
            "training digest")
    for r, sub in ((20,"round_020/"),(30,"round_030/"),(40,"")):
        for c, arch in enumerate(rec["training"]["architectures"]):
            name = f"client_{c}.pt"
            key = f"checkpoints/{sub}{name}"
            pin = rec["artifacts_sha256"][key]
            require(rec["checkpoints"][key] == dict(round=r,client=c,arch=arch,strict=True,
                    finite=True,fp32=True,sha256=pin) and (r != 40 or rec["endpoints"][name] == pin),
                    "checkpoint identity")
    expected = {"INFERENCE_RUN.json"} | {f"{arm}/client_{c}.npz" for c in range(4)}
    with tarfile.open(item("predictions.tar.gz"), "r|gz") as tar:
        for m in tar:
            require(m.isfile() and m.name in expected and 0 < m.size < 4*2**20, "unexpected member")
            expected.remove(m.name)
            target = dest/m.name
            target.parent.mkdir(exist_ok=True, parents=True)
            with target.open("xb") as f:
                f.write(tar.extractfile(m).read())
    require(not expected, "incomplete return")
    inf = json.loads((dest/"INFERENCE_RUN.json").read_bytes())
    ev = spec["evaluation"]
    require(inf["row_order"] == ev["row_order"] and inf["dev_manifest_sha256"] == ev["manifest_sha256"]
            and inf["batch_size"] == 64 and inf["deterministic"] and inf["fp32_tf32_disabled"]
            and inf["training_seed"] == 1 and inf["round"] == 40
            and inf["model_pins"] == {arm:{"endpoints":rec["endpoints"]}}
            and inf["environment"] == rec["environment"]
            and {k:v for k,v in inf["environment"].items() if k!="gpu_uuid"} == spec["environment_except_uuid"]
            and all(inf[k] == rec[k] for k in ("training_complete_sha256","source_lock_sha256")),
            "evaluation receipt")
    return rec, inf, end


def extra(cube, w):
    data, rates, _ = tr.aggregate(cube, w)
    a = w @ cube[:, :, 0].T
    cov = np.column_stack([a, a.mean(1)]).T * (100/126000)
    bc = w @ (cube[:, :, 1]-cube[:, :, 2]).T
    num = np.column_stack([bc, bc.sum(1)]).T
    den = np.column_stack([a, a.sum(1)]).T
    unbound = np.divide(100*num, den, out=np.full(num.shape, np.nan), where=den != 0)
    valid = den > 0
    tr.close((rates[:, :, 0]-rates[:, :, 1])[valid], unbound[valid])
    for i, level in enumerate(LEVELS):
        data[level]["unbound_pct"] = tr.finite(unbound[i, 0])
        tr.close(cov[i, 0], data[level]["coverage_pct"])
        if data[level]["A"]:
            tr.close(unbound[i, 0], 100*(data[level]["B"]-data[level]["C"])/data[level]["A"])
    data["client_macro"].update({k: (float(np.mean(values)) if None not in values else None)
                                for k in ("coverage_pct","unbound_pct")
                                for values in [[data[level][k] for level in LEVELS[:4]]]})
    return data, np.stack([unbound, cov], -1), rates


def run(workspace, storage, arm, folder, dest):
    from fedprime.utils.eval_resume import EvaluationGuard
    if not __debug__:
        raise RuntimeError("Assertions required")
    dest.mkdir(parents=True, exist_ok=False)
    guard = EvaluationGuard(dest/"CPU.jsonl", gpu=False)
    guard.set_phase("receipts")
    rec, inf, end = receive(folder, dest/"predictions", arm)
    hist = storage/"phase3a_cloud_eval_20261212"
    arms, raw = history(workspace, hist)
    weights = raw["source_multiplicities"]
    spec = json.loads(paths(arm)[0].read_bytes())
    require(tr.digest(weights.astype("<u2").tobytes()) == spec["evaluation"]["matrix_hash_u16_le"], "draws")
    w = np.vstack([np.ones(1000), weights])
    old = json.loads((tr.PRIOR/"GRID_DSA_DIAGNOSTIC.json").read_bytes())
    y, binding = tr.dev(workspace/"local_runs/tf_saci_cc_mix_stage1_20261201/internal_dev", old)
    summaries, cubes, hits, matrices = {}, {}, {}, {}
    for k in ("m0","m2",arm):
        guard.set_phase("score "+k)
        new = k == arm
        src = dest/"predictions" if new else hist/"analysis_seed1/predictions"
        run_info = inf if new else json.loads((src/"INFERENCE_RUN.json").read_bytes())
        p, clean, corrupt = active_scores(src, k, run_info)
        require(p.shape == (4,1000,15,10) and p.dtype == np.float32 and np.isfinite(p).all() and p.min() >= 0
                and np.max(abs(p.sum(-1)-1)) < 1e-5 and clean.dtype == corrupt.dtype == np.bool_,
                "prediction contract")
        if new:
            arms[k] = score(p, clean, corrupt, y, old["operator_order"], binding, w[1:], guard, draw_block=64)
        point, draws, clients = arms[k]
        for metric in spec["evaluation"]["metrics"]:
            raw[k+"_"+metric] = draws[metric]
            raw[k+"_"+metric+"_clients"] = np.stack([c[metric] for c in clients])
        s, values, hits[k], counts = tr.describe(p.astype(float), clean, corrupt, y, binding, point, w,
                                                (draws["dsa"], raw[k+"_dsa_clients"]))
        additional, ratios, _ = extra(counts, w)
        for level in additional:
            s[level].update(additional[level])
        summaries[k] = s
        cubes[k] = p.argmax(-1)
        raw[k+"_ABC_net"] = counts
        matrices[k] = np.concatenate([values, ratios], axis=-1)
        raw[k+"_responses"] = matrices[k]
    pairs = {}
    for left, right in [("m2",arm),(arm,"m0")]:
        label = left+"-minus-"+right
        delta = tr.contrasts(matrices[left], matrices[right], KEYS)
        # Include accuracy and tail intervals, without invoking historical decision rules.
        for metric in spec["evaluation"]["metrics"][1:]:
            for i, level in enumerate(LEVELS):
                suffix = "_clients" if i < 4 else ""
                diff = raw[left+"_"+metric+suffix] - raw[right+"_"+metric+suffix]
                if i < 4:
                    diff = diff[i]
                delta[level][metric] = dict(delta=summaries[left][level][metric]-summaries[right][level][metric],
                                            ci95=np.quantile(diff,[.025,.975]).tolist(),valid_draws=len(diff))
        common = hits[left] & hits[right]
        selected, sub = {}, {}
        for k in (left,right):
            abc = tr.counts(cubes[k], y, binding, common)
            selected[k], ext, rates = extra(abc, w)
            sub[k] = np.concatenate([rates, ext], -1)
            raw[label+"_both_"+k] = abc[:, :, :3]
        pairs[label] = dict(differences=delta, common_correct=selected,
                            common_delta=tr.contrasts(sub[left],sub[right],tr.RATES+KEYS[-2:]))
    guard.set_phase("write")
    archive = dest/"DRAWS.npz"
    with archive.open("xb") as f:
        np.savez_compressed(f, **raw)
    job.write(dest/"RESULTS.json", dict(arm=arm, receipt=rec, inference=inf, final=end,
              scope="HOLD_DEV_PROVENANCE; descriptive only; independent cloud export not verified",
              bootstrap=spec["evaluation"]["bootstrap"], response_keys=KEYS,
              axis="client0-3 then pooled; point then 2000 shared draws", draws_sha256=job.sha(archive),
              methods=summaries, comparisons=pairs, resource=guard.summary()))


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    for name in ("workspace","storage","folder","dest"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
