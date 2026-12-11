"""Score Stage 5A paired internal Dev predictions with the frozen scientific rules."""

import argparse
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .stage5a_dev_inference import ResourceGuard, load_dev
from .stage5a_recovery import ARMS, digest, read_json, require, write_json


PAIRS = (("naive","erm"), ("naive","pew_ber"), ("static_prop","erm"),
         ("static_prop","pew_ber"), ("static_prop","naive"), ("pew_ber","erm"))
HISTORY_NAMES = {"erm":"asymhfl_erm", "pew_ber":"asymhfl_pew_ber",
                 "naive":"ssa_mixstyle_naive", "static_prop":"static_prop"}


def active_scores(root, arm, receipt):
    outputs = []
    for client in range(4):
        name = f"client_{client}.npz"
        path = root / arm / name
        require(digest(path) == receipt["outputs"][arm][name], f"Inference cache changed: {path}")
        with np.load(path, allow_pickle=False) as data:
            require(set(data.files) == {"grid","clean","corrupted"}, f"Missing cache arrays: {path}")
            outputs.append((data["grid"], data["clean"].reshape(-1), data["corrupted"]))
    return tuple(np.stack(items) for items in zip(*outputs, strict=True))


def seed0_caches(workspace, current_manifest_sha):
    local = workspace / "local_runs"
    hist3 = local / "tf_saci_stage3_20261203/stage3_internal_dev"
    hist4 = local / "tf_saci_stage4b_20261207/stage4b_internal_dev"
    from .stage4b_policy import freeze
    from .stage4b_evaluate import load_history
    from .ssa_mixstyle_data import frozen
    stage = frozen()
    require(stage["dev_manifest_sha256"] == current_manifest_sha, "Historical source membership")
    _, index = load_history(hist3, freeze(), stage)
    result = hist4 / "STAGE4B_DEV_RESULTS.json"
    require(digest(result) == "b6671a18cd6aa374c38dd0e93a9a27bdc54806250d79d9bcfec24c16278798f7",
            "Stage 4B historical report changed")
    verified = read_json(hist4 / "STAGE4B_DEV_VERIFICATION.json")
    require(verified["status"] == "verified", "Historical Stage 4B verification missing")
    index = {**index, "static_prop": verified["artifacts"]["static_prop"]}

    def load(arm):
        key = HISTORY_NAMES[arm]
        parent = hist4 if arm == "static_prop" else hist3
        paths = {}
        for kind in ("paired_probabilities", "source_correctness"):
            pin = index[key][kind]
            path = parent / Path(pin["path"]).name
            require(path.stat().st_size == pin["bytes"] and digest(path) == pin["sha256"], f"Unverified historical cache {key}")
            paths[kind] = path
        prob = np.load(paths["paired_probabilities"], allow_pickle=False)
        with np.load(paths["source_correctness"], allow_pickle=False) as cache:
            return prob, cache["clean"], cache["corrupted"]

    return load, read_json(result), read_json(hist3 / "DEV_RESULTS.json")


def score(prob, clean, corrupt, labels, names, binding, weights, guard, *, draw_block=None):
    from .stage4b_evaluate import arm_scores
    from .ssa_mixstyle_evaluate import bootstrap_scores
    from .stage5a_decision import wcca_cells
    require(prob.dtype == np.float32, "Expected FP32 prediction arrays")
    def draws_for(c, r, g, d):
        if draw_block is None:
            return bootstrap_scores(weights, labels, c, r, g, d)
        pieces = []
        for start in range(0, len(weights), draw_block):
            guard.observe()
            pieces.append(bootstrap_scores(weights[start:start+draw_block], labels, c, r, g, d))
        return {key: np.concatenate([part[key] for part in pieces]) for key in pieces[0]}

    stats, dsa, hit = arm_scores(prob, clean, corrupt, labels, names, binding)
    stats["mixed_by_class"] = {
        k: {"pooled": (row["pooled"] + stats["corrupt_by_class"][k]["pooled"]) / 2,
            "clients": [(a + b) / 2 for a,b in zip(
                row["clients"], stats["corrupt_by_class"][k]["clients"], strict=True)]}
        for k, row in stats["clean_by_class"].items()
    }
    stats["dsa_by_client_operator"] = [
        {name: float(value) if np.isfinite(value) else None for name, value in zip(names, client, strict=True)}
        for client in dsa.client_operator
    ]
    stats["correct_counts"] = {"clean": clean.sum(axis=1).tolist(), "corrupted": corrupt.sum(axis=(1,2)).tolist(),
                               "clean_n": len(labels), "corrupted_n": len(labels)*len(names)}
    # Cell rankings are fixed by point estimates. The streamed bootstrap independently
    # recomputes WCCA over every class/operator cell in each draw.
    tail = wcca_cells(weights if draw_block is None else weights[:1], labels, corrupt)
    draws = draws_for(clean, corrupt, hit, dsa)
    crosscheck = tail.pop("bootstrap_wcca")
    np.testing.assert_allclose(crosscheck, draws["wcca"][:len(crosscheck)], atol=1e-12, rtol=0)
    np.testing.assert_allclose(tail["point_wcca"], stats["wcca"], atol=1e-12, rtol=0)
    tail["point_wcca"] = stats["wcca"]
    for cell in tail["bottom5"]:
        index = cell["operator_index"]
        cell["operator"] = names[index]
        cell["accuracy_pp"] = stats["class_operator"][cell["class"]][index]["accuracy"]
    tail["bottom5_mean_pp"] = float(np.mean([cell["accuracy_pp"] for cell in tail["bottom5"]]))
    tail["worst_cell"] = tail["bottom5"][0]
    tail["all_tied_worst_cells"] = [
        {"class": int(c), "operator": names[int(op)], **cell}
        for c, group in stats["class_operator"].items() for op, cell in group.items()
        if cell["accuracy"] == stats["wcca"]
    ]
    stats["wcca_tail"] = tail
    client_draws = []
    for client in range(4):
        i = slice(client, client+1)
        client_draws.append(draws_for(clean[i], corrupt[i], hit[i],
                                             SimpleNamespace(source_effects=dsa.source_effects[i])))
        guard.observe()
    return stats, draws, client_draws


def exact_utilities(row):
    counts = row["correct_counts"]
    clean, corrupt = (tuple(Fraction(100*n, counts[f"{metric}_n"]) for n in counts[metric])
                      for metric in ("clean","corrupted"))
    mixed = tuple((a+b)/2 for a,b in zip(clean, corrupt, strict=True))
    return {"clean": clean, "mixed": mixed}


def summarize_delta(value, draws):
    return {"delta": float(value), "source_bootstrap_95": np.quantile(draws, [0.025,0.975]).tolist()}


def compare(arms, candidate, base):
    from .ssa_mixstyle_evaluate import METRICS, contrast, per_client
    cand, ref = arms[candidate], arms[base]
    all_rows, all_draws = {k: arms[k][0] for k in (candidate,base)}, {k: arms[k][1] for k in (candidate,base)}
    pair = contrast(all_rows, all_draws, {candidate: 1, base: -1})
    per_a, per_b = per_client(cand[0]), per_client(ref[0])
    acc_a, acc_b = exact_utilities(cand[0]), exact_utilities(ref[0])
    pair["per_client"] = {}
    pair["per_client_intervals"] = {}
    gate_pair = {k: {**value} for k,value in pair.items() if k in METRICS}
    gate_pair["per_client"] = {}
    for metric in METRICS:
        if metric in acc_a:
            delta = [a-b for a,b in zip(acc_a[metric], acc_b[metric], strict=True)]
            gate_pair[metric]["delta"] = sum(delta) / 4
            pair[metric]["delta"] = float(gate_pair[metric]["delta"])
        else:
            delta = list(np.asarray(per_a[metric]) - np.asarray(per_b[metric]))
        gate_pair["per_client"][metric] = delta
        pair["per_client"][metric] = [float(x) for x in delta]
        pair["per_client_intervals"][metric] = [
            summarize_delta(value, x[metric]-y[metric])
            for value,x,y in zip(delta, cand[2], ref[2], strict=True)
        ]
    a, b = cand[0]["wcca_tail"], ref[0]["wcca_tail"]
    a_keys = {(cell["class"], cell["operator"]) for cell in a["all_tied_worst_cells"]}
    b_keys = {(cell["class"], cell["operator"]) for cell in b["all_tied_worst_cells"]}
    pair["wcca_tail_migration"] = {
        "candidate_worst": a["all_tied_worst_cells"], "control_worst": b["all_tied_worst_cells"],
        "worst_cells_changed": a_keys != b_keys, "worst_cells_in_common": [list(x) for x in sorted(a_keys & b_keys)],
        "bottom5_mean_delta_pp": a["bottom5_mean_pp"] - b["bottom5_mean_pp"],
        "zero_cell_count_deltas_by_client": (np.asarray(a["zero_cell_counts_by_client"])
                                             - b["zero_cell_counts_by_client"]).tolist(),
    }
    return pair, gate_pair


def gate_checks(lookup):
    from .stage5a_decision import decide
    from .ssa_mixstyle_data import frozen
    from .stage4b_policy import freeze
    a6a0, a6a1, a8a0, a8a1, a8a6 = (lookup[edge] for edge in PAIRS[:5])
    result = decide(a6a0, a6a1, a8a0, a8a1, a8a6, technical_ok=True)
    require(result["a8"] != "TECHNICAL_HOLD", "Evaluation interval invalid")
    basic, fg = frozen()["gates"], freeze()["fg"]
    details = {}
    for arm, erm, ber in (("naive",a6a0,a6a1), ("static_prop",a8a0,a8a1)):
        details[arm] = {
            "A": {
                "pass": result["a6_gate_a" if arm == "naive" else "a8_gate_a"],
                "checks": {
                    "dsa_reduction": erm["dsa"]["delta"] <= -basic["a_min_dsa_reduction"],
                    "dsa_ci_upper": erm["dsa"]["source_bootstrap_95"][1] < 0,
                    "pooled_utility": {k: erm[k]["delta"] >= -basic["max_pooled_utility_drop_pp"] for k in ("clean","mixed")},
                    "per_client_utility": {k: [v >= -basic["max_client_utility_drop_pp"] for v in erm["per_client"][k]]
                                           for k in ("clean","mixed")},
                },
            },
            "C": {
                "pass": result["a6_gate_c" if arm == "naive" else "a8_gate_c"],
                "checks": {
                    "needs_A": result["a6_gate_a" if arm == "naive" else "a8_gate_a"],
                    "dsa_ci_upper": ber["dsa"]["source_bootstrap_95"][1] <= 0,
                    "pooled_utility_nonnegative": {k: ber[k]["delta"] >= 0 for k in ("clean","mixed")},
                    "one_utility_gain": max(ber[k]["delta"] for k in ("clean","mixed")) >= basic["c_min_utility_gain_vs_ber_pp"],
                },
            },
        }
    details["static_prop"]["G"] = result["a8_gate_g"]
    details["static_prop"]["G"]["per_client_threshold_pp"] = -fg["max_client_drop_pp"]
    return result, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    guard = ResourceGuard()
    guard.observe()
    run = read_json(args.output / "INFERENCE_RUN.json")
    acceptance = args.output / "STAGE5A_RECOVERY_SUPPLEMENTAL_ACCEPTANCE.json"
    require(digest(acceptance) == run["acceptance_sha256"] and read_json(acceptance)["status"] == "SUPPLEMENTAL_PASS",
            "Inference acceptance fingerprint")
    labels, names, binding, views, manifest = load_dev(args.workspace, verify_files=False)
    del views
    manifest_sha = digest(manifest)
    require(run["dev_manifest_sha256"] == manifest_sha, "Inference used wrong frozen source manifest")
    from .ssa_mixstyle_evaluate import METRICS, pooled, per_client
    from .ssa_mixstyle_data import frozen
    seed = frozen()["dev"]["bootstrap_seed"]
    count = frozen()["dev"]["bootstrap_draws"]
    require((seed, count) == (20261201, 2000), "Frozen bootstrap contract")
    rng = np.random.default_rng(seed)
    weights = np.stack([np.bincount(rng.integers(len(labels),size=len(labels)), minlength=len(labels))
                        for _ in range(count)]).astype(float)
    history_loader, old, stage3 = seed0_caches(args.workspace, manifest_sha)
    by_seed = {0:{}, 1:{}}
    for arm in ARMS:
        for seed_idx, predictions in ((1, active_scores(args.output, arm, run)), (0, history_loader(arm))):
            rows = score(*predictions, labels, names, binding, weights, guard)
            if seed_idx == 0:
                history = old["rows"][HISTORY_NAMES[arm]]
                for k in METRICS:
                    np.testing.assert_allclose(pooled(rows[0],k), pooled(history,k), atol=1e-9, rtol=0)
                    np.testing.assert_allclose(per_client(rows[0])[k], per_client(history)[k], atol=1e-9, rtol=0)
            by_seed[seed_idx][arm] = rows
        print(f"{arm}: scored both seeds from FP32 probability and correctness caches", flush=True)
    comparisons, gate_input, cross = {}, {}, {}
    for seed_idx, arms in by_seed.items():
        comparisons[seed_idx] = {}
        for edge in PAIRS:
            name = "_vs_".join(edge)
            comparisons[seed_idx][name], inputs = compare(arms, *edge)
            if seed_idx == 1:
                gate_input[edge] = inputs
    decision, details = gate_checks(gate_input)
    for candidate, control in PAIRS:
        name = f"{candidate}_vs_{control}"
        cross[name] = {}
        for metric in METRICS:
            sample = [by_seed[s][candidate][1][metric]-by_seed[s][control][1][metric] for s in (0,1)]
            points = [comparisons[s][name][metric]["delta"] for s in (0,1)]
            cross[name][metric] = {
                "points_seed0_seed1": points, "observed_training_seed_range": [min(points),max(points)],
                "equal_seed_mean": summarize_delta(np.mean(points), (sample[0]+sample[1])/2),
                "seed1_minus_seed0": summarize_delta(points[1]-points[0], sample[1]-sample[0]),
            }
    guard.observe()
    draw_data = {"source_multiplicities": weights.astype(np.uint16)}
    for seed_idx, arms in by_seed.items():
        for arm, (_, draws, individual) in arms.items():
            for metric, values in draws.items():
                label = f"s{seed_idx}_{arm}_{metric}"
                draw_data[label] = values
                draw_data[f"{label}_by_client"] = np.asarray([client[metric] for client in individual])
    draw_file = args.output / "SHARED_SOURCE_BOOTSTRAP_DRAWS.npz"
    with draw_file.open("xb") as file:
        np.savez_compressed(file, **draw_data)
    write_json(args.output / "STAGE5A_SEED1_DEV_RESULTS.json", {
        "status": "INTERNAL_DEV_EVALUATION_COMPLETE", "dev_provenance": "HOLD_DEV_PROVENANCE",
        "dev_manifest_sha256": manifest_sha, "frozen_sources": len(labels), "operators": names,
        "training_acceptance_sha256": digest(acceptance), "inference": run,
        "bootstrap": {"draws":count,"seed":seed,"unit":"shared source image", "training_seed_inference": False,
                      "draws_sha256": digest(draw_file)},
        "seed1": {"arms":{a:v[0] for a,v in by_seed[1].items()}, "pairwise": comparisons[1],
                  "gate_details":details, "decision":decision,
                  "not_applicable": {"D":"no Seed 1 A2", "F":"no Seed 1 A9"}},
        "seed0_historical": {"arms":{a:v[0] for a,v in by_seed[0].items()}, "pairwise": comparisons[0],
                             "original_gate_A_D_C":old["gates_A_D_C"],"original_gate_F":old["gate_F"],
                             "original_gate_G":old["gate_G"], "original_stage3_gates":stage3["gates"]},
        "cross_seed_descriptive":cross, "scoring_resources":guard.summary(),
    })
    print(decision, flush=True)


if __name__ == "__main__":
    main()
