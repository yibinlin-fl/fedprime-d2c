"""Accept paired Stage 4B recoveries, then score ten arms on the frozen internal Dev."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from fedprime.engine.cle_v2_factorial import compute_operator_dsa
from scripts.analyze_cle_v2_factorial import infer_arm, load_grid
from scripts.analyze_cle_v2_mechanism_stage1 import grid_accuracy

from .cc_mix_evaluate import accuracy, read_split, slices
from .gate0 import read_json, verify, write_json
from .pilot_evaluate import group_metrics
from .ssa_mixstyle_data import frozen
from .ssa_mixstyle_evaluate import (ARMS as STAGE3_ARMS, HISTORIC, METRICS, bootstrap_scores,
                                    contrast, dense_corrupted, gates, per_client)
from .stage4b_accept import audit_pair, lock_run, terminal_models
from .stage4b_policy import ARMS, FREEZE, freeze, text_hash, verified_coefficients


def upgrade_gate(pair, basic, limits):
    dsa, mixed = pair["dsa"], pair["mixed"]
    clean_delta, mixed_delta = pair["clean"]["delta"], mixed["delta"]
    dsa_upper = dsa["source_bootstrap_95"][1]
    common = {
        "gate_A_passed": basic,
        "clean_each_client": [x >= -limits["max_client_drop_pp"] for x in pair["per_client"]["clean"]],
        "mixed_each_client": [x >= -limits["max_client_drop_pp"] for x in pair["per_client"]["mixed"]],
    }
    eligible = basic and all(common["clean_each_client"]) and all(common["mixed_each_client"])
    first = {
        "dsa_delta": dsa["delta"] <= -limits["dsa_min_reduction"],
        "dsa_upper": dsa_upper < 0,
        "clean_retained": clean_delta >= -limits["max_pooled_drop_pp"],
        "mixed_retained": mixed_delta >= -limits["max_pooled_drop_pp"],
    }
    second = {
        "dsa_upper": dsa_upper <= limits["dsa_upper_tolerance"],
        "clean_gain": clean_delta >= limits["utility_min_gain_pp"],
        "mixed_gain": mixed_delta >= limits["utility_min_gain_pp"],
        "mixed_lower": mixed["source_bootstrap_95"][0] > 0,
    }
    first_pass, second_pass = eligible and all(first.values()), eligible and all(second.values())
    return {"common": common, "branch1_checks": first, "branch2_checks": second,
            "branch1_pass": first_pass, "branch2_pass": second_pass, "pass": first_pass or second_pass}


def recommendation(f, g8, g9):
    if f and g8:
        return "confirm_static_prop_with_mean_match_across_seeds"
    if g9:
        return "confirm_fixed_mean_match_and_end_static_prop_tuning"
    if g8:
        return "mixed_outcome_manual_review_static_gain_without_allocation_gain"
    return "retain_fixed_A6_and_end_lambda_exploration"


def load_history(history, settings, stage):
    pins = settings["internal_dev"]
    for field, name in (("freeze", "DEV_FREEZE.json"), ("results", "DEV_RESULTS.json"),
                        ("verification", "DEV_VERIFICATION.json")):
        verify(history / name, pins[f"stage3_{field}_sha256"])
    lock = read_json(history / "DEV_FREEZE.json")
    if lock["dev_manifest_sha256"] != stage["dev_manifest_sha256"] or tuple(lock["arm_locks"]) != (*HISTORIC, *STAGE3_ARMS):
        raise ValueError("Historical checkpoint locks do not match the frozen Dev")
    evidence = read_json(history / "DEV_VERIFICATION.json")
    if evidence["result"]["sha256"] != pins["stage3_results_sha256"] or evidence["dev_freeze"]["sha256"] != pins["stage3_freeze_sha256"]:
        raise ValueError("Historical prediction provenance does not match the frozen run")
    return lock["arm_locks"], evidence["artifacts"]


def cached_views(history, pins):
    if pins is None:
        return None
    files = []
    try:
        for key in ("paired_probabilities", "source_correctness"):
            file = history / Path(pins[key]["path"]).name
            verify(file, pins[key]["sha256"])
            files.append(file)
    except (FileNotFoundError, ValueError):
        return None
    prob = np.load(files[0], allow_pickle=False)
    with np.load(files[1], allow_pickle=False) as scores:
        return prob, scores["clean"], scores["corrupted"]


def infer_views(dev, checkpoint, grid, labels, names, keep, device):
    prob = infer_arm(checkpoint, grid, device, 128)
    indexes = np.full(len(keep), -1, dtype=np.int64)
    indexes[keep] = np.arange(len(labels))
    clean_dir, corr_dir = [dev / "data/gamma09" / split for split in ("test_clean", "test_balanced")]
    clean, cy, ct = read_split(clean_dir, checkpoint, device, keep)
    corr, ry, rt = read_split(corr_dir, checkpoint, device, keep)
    c = indexes[np.load(clean_dir / "test_source_ids.npy", allow_pickle=False)[ct]]
    r = indexes[np.load(corr_dir / "test_source_ids.npy", allow_pickle=False)[rt]]
    op = np.load(corr_dir / "test_corruption_ids.npy", allow_pickle=False)[rt]
    if (not np.array_equal(np.sort(c), np.arange(len(labels)))
        or not np.array_equal(cy, labels[c]) or not np.array_equal(ry, labels[r])):
        raise ValueError("Clean/Corrupted evaluation sources did not align")
    return prob, clean[:, np.argsort(c)], dense_corrupted(corr, r, op, len(labels), len(names))


def arm_scores(prob, clean, corrupt, labels, names, binding):
    n, ops = len(labels), len(names)
    if (prob.shape != (4, n, ops, 10) or clean.shape != (4, n) or corrupt.shape != (4, n, ops)
        or not np.isfinite(prob).all() or clean.dtype != bool or corrupt.dtype != bool):
        raise ValueError("Invalid probabilities or aligned correctness")
    dsa = compute_operator_dsa(prob, labels, binding)
    hits = prob.argmax(-1) == labels[None, :, None]
    cy = np.repeat(labels, ops)
    co = np.tile(np.arange(ops), n)
    flat = corrupt.reshape(4, -1)
    clean_stats, corrupt_stats = accuracy(clean), accuracy(flat)
    mixed = (np.asarray(clean_stats["clients"]) + corrupt_stats["clients"]) / 2
    stats = {
        "dsa": dsa.pooled, "dsa_by_client": dsa.client.tolist(),
        "clean": clean_stats, "corrupted": corrupt_stats,
        "mixed": {"pooled": float(mixed.mean()), "clients": mixed.tolist()},
        "operator_grid": grid_accuracy(prob, labels), **group_metrics(flat, cy, co),
        "per_client_groups": [group_metrics(x[None], cy, co) for x in flat],
        "clean_by_class": slices(clean, labels), "corrupt_by_class": slices(flat, cy),
        "corrupt_by_operator": slices(flat, co),
        "grid_by_operator": {name: accuracy(hits[:, :, i]) for i, name in enumerate(names)},
        "grid_by_class": {int(c): accuracy(hits[:, labels == c].reshape(4, -1)) for c in range(10)},
    }
    return stats, dsa, hits


def evaluate(dev, history, train_root, runs, output, device, mode):
    settings, stage = freeze(), frozen()
    _, caches, allocations = verified_coefficients(train_root, settings)
    if output.exists():
        raise FileExistsError(output)
    new = [lock_run(source, output / "acceptance" / arm, arm, mode, stage, settings, allocations[arm], caches)
           for source, arm in zip(runs, ARMS, strict=True)]
    pairing = audit_pair(new, mode)
    locks, history_pins = load_history(history, settings, stage)
    locks.update(zip(ARMS, (record for record, _ in new), strict=True))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "STAGE4B_TRAINING_ACCEPTANCE.json", {
        "stage_sha256": text_hash(FREEZE), "mode": mode, "pairing": pairing,
        "new_arms": {arm: locks[arm] for arm in ARMS},
    })
    verify(dev / "manifest.json", stage["dev_manifest_sha256"])
    manifest = read_json(dev / "manifest.json")
    if manifest["mode"] != "historically_exposed_internal_dev":
        raise ValueError("Only frozen internal Dev is allowed")
    for name, digest in manifest["files"].items():
        verify(dev / name, digest)
    grid, labels, names, binding = load_grid(dev)
    if not np.array_equal(np.bincount(labels), np.repeat(100, 10)) or len(names) != 15:
        raise ValueError("Internal Dev lacks the required frozen class/operator coverage")
    keep = np.ones(len(labels), dtype=bool)
    if mode == "smoke":
        keep[:] = False
        for c in range(10):
            keep[np.flatnonzero(labels == c)[:2]] = True
    grid, labels = grid[keep], labels[keep]
    rng = np.random.default_rng(stage["dev"]["bootstrap_seed"])
    if mode == "full":
        weights = np.stack([np.bincount(rng.integers(len(labels), size=len(labels)), minlength=len(labels))
                            for _ in range(stage["dev"]["bootstrap_draws"])]).astype(float)
    rows, draws, sources = {}, {}, {}
    for arm, lock in locks.items():
        started = perf_counter()
        checkpoints = Path(lock["checkpoint_root"])
        hashes = (lock["checkpoint_sha256_by_round"][str(lock.get("completed_rounds", 40))]
                  if "checkpoint_sha256_by_round" in lock else lock["sha256"])
        if arm not in ARMS:
            terminal_models(checkpoints, hashes)
        cache = cached_views(history, history_pins.get(arm))
        if cache is not None:
            prob, clean, corrupt = cache[0][:, keep], cache[1][:, keep], cache[2][:, keep]
            sources[arm] = {"mode": "verified_stage3_cache", "artifacts": history_pins[arm], "checkpoints": hashes}
        else:
            prob, clean, corrupt = infer_views(dev, checkpoints, grid, labels, names, keep, device)
            sources[arm] = {"mode": "fresh_inference", "checkpoints": hashes}
            if mode == "full":
                np.save(output / f"{arm}_paired_probabilities.npy", prob, allow_pickle=False)
                np.savez_compressed(output / f"{arm}_source_correct.npz", clean=clean, corrupted=corrupt)
        row, dsa, hits = arm_scores(prob, clean, corrupt, labels, names, binding)
        rows[arm] = {**row, "training_seconds": lock["training_seconds"],
                     "peak_training_cuda_memory_mb": lock["peak_cuda_memory_mb"],
                     "training_backbone_forwards": lock.get("backbone_forwards"),
                     "evaluation_seconds": perf_counter() - started}
        if mode == "full":
            draws[arm] = bootstrap_scores(weights, labels, clean, corrupt, hits, dsa)
    if mode == "smoke":
        write_json(output / "ENGINEERING_EVAL.json", {"status": "passed", "sources": len(labels),
                   "arms": list(rows), "operators": names, "scientific_results_written": False})
        return

    comparisons = {}
    for arm in ARMS:
        comparisons[arm] = {}
        for ref in (k for k in locks if k != arm):
            delta = contrast(rows, draws, {arm: 1, ref: -1})
            delta["per_client"] = {k: (np.array(per_client(rows[arm])[k])
                                      - per_client(rows[ref])[k]).tolist() for k in METRICS}
            comparisons[arm][ref] = delta
    previous = {arm: {key: value for key, value in gates(stage, arm, comparisons[arm]).items()
                      if key != "E_alignment"} for arm in ARMS}
    a = [previous[arm]["A_basic"] for arm in ARMS]
    f = upgrade_gate(comparisons[ARMS[0]][ARMS[1]], a[0], settings["fg"])
    g = {arm: upgrade_gate(comparisons[arm][STAGE3_ARMS[0]], basic, settings["fg"])
         for arm, basic in zip(ARMS, a, strict=True)}
    write_json(output / "STAGE4B_DEV_RESULTS.json", {
        "scope": "historically exposed internal Dev; fixed Map2 and one training seed; HOLD_DEV_PROVENANCE",
        "sources": len(labels), "operators": names, "stage_sha256": text_hash(FREEZE), "bootstrap": stage["dev"],
        "arms": sources, "rows": rows, "comparisons": comparisons, "gates_A_D_C": previous,
        "gate_F": f, "gate_G": g, "paired_training": pairing,
        "decision": recommendation(f["pass"], g[ARMS[0]]["pass"], g[ARMS[1]]["pass"]),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev", "history", "train-input", "static-prop", "mean-match", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.dev, args.history, args.train_input, (args.static_prop, args.mean_match), args.output,
             torch.device(args.device), args.mode)
