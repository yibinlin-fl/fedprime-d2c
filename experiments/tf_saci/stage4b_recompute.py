"""Independently verify the Stage 4B Dev statistics from frozen source-aligned arrays."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


METRICS = ("dsa", "clean", "corrupted", "mixed", "operator_grid", "wcca", "cfg")
ARMS = ("asymhfl_erm", "asymhfl_pew_ber", "ssa_poe", "ssa_poe_ce_anchor", "mixstyle_vanilla", "cc_mix",
        "ssa_mixstyle_naive", "ssa_mixstyle_aligned", "static_prop", "mean_match")
DEV_SHA = "2e96b59bef4c85e3226a4bd9c8700e908ee3b95487c9312ea9c578d7c1c0b0ec"
STAGE_SHA = "5d7d2c8a29c43db796e83ea16bd2571e2b951fe2d04ed3bf7b7a9ac5d5949291"


def read(path):
    return json.loads(path.read_bytes())


def evidence(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def check(got, expected):
    np.testing.assert_allclose(got, expected, atol=1e-9, rtol=1e-10)


def groups(table):
    return table.min(axis=(-2, -1)), np.ptp(table, axis=-1).mean(axis=-1)


def recount(result, manifest, labels, indexes, weights, prob, clean, corrupt, arm):
    row = result["rows"][arm]
    assert prob.shape == (4, 1000, 15, 10) and np.isfinite(prob).all()
    assert 0 <= prob.min() and prob.max() <= 1
    np.testing.assert_allclose(prob.sum(-1), 1, atol=5e-7, rtol=0)
    assert clean.shape == (4, 1000) and corrupt.shape == (4, 1000, 15)
    assert clean.dtype == corrupt.dtype == np.bool_
    grid = prob.argmax(-1) == labels[None, :, None]
    point, draws, clients = {}, {}, {}
    slices = {"clean": "clean_by_class", "corrupted": "corrupt_by_class", "operator_grid": "grid_by_class"}
    for key, hit in (("clean", clean), ("corrupted", corrupt), ("operator_grid", grid)):
        clients[key] = hit.reshape(4, -1).mean(axis=1) * 100
        point[key] = clients[key].mean()
        source_means = hit.reshape(4, 1000, -1).mean(axis=(0, 2))
        draws[key] = source_means[indexes].mean(axis=1) * 100
        check(row[key]["client" if key == "operator_grid" else "clients"], clients[key])
        for c in range(10):
            stat = row[slices[key]][str(c)]
            expected = hit[:, labels == c].reshape(4, -1).mean(axis=1) * 100
            check(stat["clients"], expected)
            check(stat["pooled"], expected.mean())
        if key != "clean":
            for op, name in enumerate(result["operators"]):
                stat = row["grid_by_operator"][name] if key == "operator_grid" else row["corrupt_by_operator"][str(op)]
                check(stat["clients"], hit[:, :, op].mean(axis=1) * 100)
                check(stat["pooled"], hit[:, :, op].mean() * 100)
    clients["mixed"] = (clients["clean"] + clients["corrupted"]) / 2
    point["mixed"] = clients["mixed"].mean()
    draws["mixed"] = (draws["clean"] + draws["corrupted"]) / 2
    check(row["mixed"]["clients"], clients["mixed"])

    combined_groups = []
    for c in range(10):
        hits = corrupt[:, labels == c, :]
        counts = hits.sum(axis=1)
        for op in range(15):
            for k, ctl in enumerate(row["per_client_groups"]):
                cell = ctl["class_operator"][str(c)][str(op)]
                assert (cell["n"], cell["correct"]) == (100, int(counts[k, op]))
                check(cell["accuracy"], counts[k, op])
            cell = row["class_operator"][str(c)][str(op)]
            assert (cell["n"], cell["correct"]) == (400, int(counts[:, op].sum()))
            check(cell["accuracy"], counts[:, op].mean())
        combined_groups.append(weights[:, labels == c] @ hits.mean(axis=0) * 100
                               / weights[:, labels == c].sum(axis=1, keepdims=True))
    individual = np.stack([corrupt[:, labels == c, :].mean(axis=1)*100 for c in range(10)], axis=1)
    point["wcca"], point["cfg"] = groups(individual.mean(axis=0))
    clients["wcca"], clients["cfg"] = groups(individual)
    draws["wcca"], draws["cfg"] = groups(np.stack(combined_groups, axis=1))
    for key in ("wcca", "cfg"):
        check([part[key] for part in row["per_client_groups"]], clients[key])

    dsa, sampled_dsa = [], []
    for c in range(4):
        binding = manifest["class_operator_map"][str(c)]
        effects, bootstrap = [], []
        for op, name in enumerate(result["operators"]):
            classes = [int(label) for label, value in binding.items() if value == name]
            if not classes:
                continue
            eligible = ~np.isin(labels, classes)
            mass = prob[c].astype(np.float64)[:, :, classes].sum(axis=-1)
            effect = mass[:, op] - np.delete(mass, op, axis=1).mean(axis=1)
            effects.append(effect[eligible].mean())
            w = weights[:, eligible]
            bootstrap.append(w @ effect[eligible] / w.sum(axis=1))
        dsa.append(np.mean(effects))
        sampled_dsa.append(np.mean(bootstrap, axis=0))
    clients["dsa"] = np.array(dsa)
    point["dsa"], draws["dsa"] = np.mean(dsa), np.mean(sampled_dsa, axis=0)
    check(row["dsa_by_client"], dsa)
    for key in METRICS:
        check(row[key]["pooled"] if isinstance(row[key], dict) else row[key], point[key])
    return point, clients, draws


def recompute_gate(pair, base_passed):
    c, m, d = [pair[key]["delta"] for key in ("clean", "mixed", "dsa")]
    upper = pair["dsa"]["source_bootstrap_95"][1]
    lower = pair["mixed"]["source_bootstrap_95"][0]
    by_client = pair["per_client"]
    guard = {"gate_A_passed": base_passed, **{f"{key}_each_client": [v >= -3 for v in by_client[key]]
                                            for key in ("clean", "mixed")}}
    f1 = {"dsa_delta": d <= -.005, "dsa_upper": upper < 0, "clean_retained": c >= -.5, "mixed_retained": m >= -.5}
    f2 = {"dsa_upper": upper <= .002, "clean_gain": c >= .8, "mixed_gain": m >= .8, "mixed_lower": lower > 0}
    allowed = base_passed and all(guard["clean_each_client"] + guard["mixed_each_client"])
    first, second = allowed and all(f1.values()), allowed and all(f2.values())
    return {"common": guard, "branch1_checks": f1, "branch2_checks": f2,
            "branch1_pass": first, "branch2_pass": second, "pass": first or second}


def recompute_gates(contrast):
    erm, ber, ssa = [contrast[k] for k in ARMS[:3]]
    def low_dsa(row, target):
        return row["dsa"]["delta"] <= target and row["dsa"]["source_bootstrap_95"][1] < 0
    def min_utility(row):
        return min(row[k]["delta"] for k in ("clean", "mixed"))
    a = (low_dsa(erm, -.010) and min_utility(erm) >= -1
         and min(erm["per_client"]["clean"] + erm["per_client"]["mixed"]) >= -3)
    d = a and low_dsa(ssa, -.005) and ssa["mixed"]["delta"] >= .5 and ssa["clean"]["delta"] >= -.5
    c = (a and ber["dsa"]["source_bootstrap_95"][1] <= 0 and min_utility(ber) >= 0
         and max(ber[key]["delta"] for key in ("clean", "mixed")) >= .5)
    return {"A_basic": a, "D_complementarity": d, "C_replacement": c}


def verify(dev, history, output):
    results_path = output / "STAGE4B_DEV_RESULTS.json"
    accept_path = output / "STAGE4B_TRAINING_ACCEPTANCE.json"
    results, accepted = read(results_path), read(accept_path)
    manifest_path = dev / "manifest.json"
    assert evidence(manifest_path)["sha256"] == DEV_SHA
    manifest = read(manifest_path)
    assert manifest["mode"] == "historically_exposed_internal_dev"
    assert manifest["operators"] == results["operators"] and len(results["operators"]) == 15
    assert results["stage_sha256"] == accepted["stage_sha256"] == STAGE_SHA
    assert results["paired_training"] == accepted["pairing"] and accepted["mode"] == "full"
    assert tuple(results["rows"]) == ARMS and results["sources"] == 1000
    assert results["bootstrap"] == {"bootstrap_draws": 2000, "bootstrap_seed": 20261201}
    root = dev / "evaluation/paired_dsa"
    ids, ops, flat_y, severity = [np.load(root / f"test_{key}.npy", allow_pickle=False)
                                  for key in ("source_ids", "corruption_ids", "labels", "severity_ids")]
    labels = np.empty(1000, dtype=int)
    labels[ids] = flat_y
    assert np.array_equal(labels[ids], flat_y) and (severity == 3).all()
    np.testing.assert_array_equal(np.bincount(labels), np.full(10, 100))
    np.testing.assert_array_equal(np.bincount(ids * 15 + ops), np.ones(15000))
    indexes = np.random.default_rng(20261201).integers(0, len(labels), size=(2000, len(labels)))
    weights = np.stack([np.bincount(row, minlength=len(labels)) for row in indexes]).astype(float)
    points, clients, draws, artefacts = {}, {}, {}, {}
    for arm in ARMS:
        provenance = results["arms"][arm]
        directory = history if provenance["mode"] == "verified_stage3_cache" else output
        p = directory / f"{arm}_paired_probabilities.npy"
        a = directory / f"{arm}_source_correct.npz"
        artefacts[arm] = {"paired_probabilities": evidence(p), "source_correctness": evidence(a),
                          "checkpoint_sha256": provenance["checkpoints"]}
        if directory == history:
            for key in ("paired_probabilities", "source_correctness"):
                assert artefacts[arm][key]["sha256"] == provenance["artifacts"][key]["sha256"]
        with np.load(a, allow_pickle=False) as hit:
            points[arm], clients[arm], draws[arm] = recount(
                results, manifest, labels, indexes, weights, np.load(p, allow_pickle=False),
                hit["clean"], hit["corrupted"], arm,
            )
    contrasts = {}
    for arm in ARMS[-2:]:
        contrasts[arm] = {}
        assert set(results["comparisons"][arm]) == set(ARMS) - {arm}
        for other, recorded in results["comparisons"][arm].items():
            delta = {}
            for key in METRICS:
                point = points[arm][key] - points[other][key]
                bounds = np.percentile(draws[arm][key] - draws[other][key], [2.5, 97.5])
                each = clients[arm][key] - clients[other][key]
                check(recorded[key]["delta"], point)
                check(recorded[key]["source_bootstrap_95"], bounds)
                check(recorded["per_client"][key], each)
                delta[key] = {"delta": float(point), "source_bootstrap_95": bounds.tolist()}
                delta.setdefault("per_client", {})[key] = each.tolist()
            contrasts[arm][other] = delta
    basic = {arm: recompute_gates(contrasts[arm]) for arm in ARMS[-2:]}
    f = recompute_gate(contrasts[ARMS[-2]][ARMS[-1]], basic[ARMS[-2]]["A_basic"])
    g = {arm: recompute_gate(contrasts[arm][ARMS[6]], basic[arm]["A_basic"]) for arm in ARMS[-2:]}
    assert basic == results["gates_A_D_C"] and f == results["gate_F"] and g == results["gate_G"]
    decision = "retain_fixed_A6_and_end_lambda_exploration"
    if f["pass"] and g[ARMS[-2]]["pass"]:
        decision = "confirm_static_prop_with_mean_match_across_seeds"
    elif g[ARMS[-1]]["pass"]:
        decision = "confirm_fixed_mean_match_and_end_static_prop_tuning"
    elif g[ARMS[-2]]["pass"]:
        decision = "mixed_outcome_manual_review_static_gain_without_allocation_gain"
    assert decision == results["decision"]
    record = {"status": "verified", "stage_sha256": STAGE_SHA, "evaluated_sources": 1000,
              "bootstrap_draws": 2000, "bootstrap_seed": 20261201, "artifacts": artefacts,
              "files": {"results": evidence(results_path), "training_acceptance": evidence(accept_path),
                        "frozen_dev_manifest": evidence(manifest_path), "recompute_source": evidence(Path(__file__))},
              "recomputed_absolute": points, "recomputed_pairwise": contrasts,
              "gates_A_D_C": basic, "gate_F": f, "gate_G": g, "decision": decision}
    with (output / "STAGE4B_DEV_VERIFICATION.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("dev", "history", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    verify(args.dev, args.history, args.output)
