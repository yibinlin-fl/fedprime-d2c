"""Lock the two Stage 3 runs, then evaluate eight arms on the frozen internal Dev."""

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from fedprime.engine.cle_v2_factorial import compute_operator_dsa
from scripts.analyze_cle_v2_factorial import infer_arm, load_grid
from scripts.analyze_cle_v2_mechanism_stage1 import grid_accuracy

from .cc_mix_evaluate import accuracy, check_models, normalized_config, read_split, resolve_recovery, slices
from .cc_mix_train import training_config
from .gate0 import read_json, sha256, verify, write_json
from .pilot_evaluate import group_metrics
from .ssa_mixstyle_data import PROTOCOL, frozen
from .ssa_mixstyle_train import ARMS, source_hashes


HISTORIC = ("asymhfl_erm", "asymhfl_pew_ber", "ssa_poe", "ssa_poe_ce_anchor", "mixstyle_vanilla", "cc_mix")
METRICS = ("dsa", "clean", "corrupted", "mixed", "operator_grid", "wcca", "cfg")


def locked_history(source, settings, *, recoveries=None, target=None):
    verify(source, settings["historical_dev_lock_sha256"])
    history = read_json(source)
    if history["dev_manifest_sha256"] != settings["dev_manifest_sha256"] or tuple(history["arm_locks"]) != HISTORIC:
        raise ValueError("Unexpected Stage 2 freeze contract")
    records = history["arm_locks"]
    for arm, record in records.items():
        checkpoint = Path(record["checkpoint_root"])
        hashes = record["checkpoint_sha256_by_round"]["40"] if arm in HISTORIC[-2:] else record["sha256"]
        if (recoveries is not None and arm in HISTORIC[-2:]
            and not all((checkpoint / name).is_file() for name in hashes)):
            archive = recoveries / arm / f"tf_saci_stage2_{arm}_recovery_outputs.tar.gz"
            checkpoint = resolve_recovery(archive, target / arm, arm) / "checkpoints"
            record["checkpoint_root"] = str(checkpoint)
        check_models(checkpoint, hashes)
    return records


def json_rows(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def lock_candidate(source, target, arm, stage, mode):
    root = resolve_recovery(source, target, arm, extra_required=("alignment_trace.jsonl",))
    record = read_json(root / "TRAINING_COMPLETE.json")
    rounds = stage["checkpoint_rounds"] if mode == "full" else [stage["smoke"]["rounds"]]
    expected = {
        "arm": arm, "mode": mode, "aligned": stage["arms"][arm], "stage_sha256": sha256(PROTOCOL),
        "input_manifest_sha256": stage["input_manifest_sha256"], "source_sha256": source_hashes(),
        "ssa": stage["ssa"], "mixstyle": stage["mixstyle"], "completed_rounds": rounds[-1],
        "status": "training_complete_dev_pending", "scientific_evidence": False,
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Stage 3 training identity differs: {arm}")
    if mode == "full" and ("V100" not in record["device"] or record["cuda"] != "11.8"):
        raise ValueError(f"Unexpected full-run GPU or CUDA: {arm}")
    verify(root / "config.resolved.json", record["config_sha256"])
    config = read_json(root / "config.resolved.json")
    if normalized_config(config, arm) != normalized_config(training_config(root, root, mode, config["device"]), arm):
        raise ValueError(f"Resolved training protocol differs: {arm}")
    if config["checkpoints"]["save_rounds"] != rounds[:-1]:
        raise ValueError(f"Wrong intermediate checkpoint configuration: {arm}")
    for key, name in (("fit", "local_batch_trace"), ("mix", "cc_mix_trace"), ("alignment", "alignment_trace")):
        verify(root / f"{name}.jsonl", record[f"{key}_trace_sha256"])
    if mode == "full" and (record["fit_trace_sha256"] != stage["frozen_first_fit_batch_sha256"]
                           or record["mix_trace_sha256"] != stage["frozen_vanilla_mix_trace_sha256"]):
        raise ValueError(f"Frozen first private batches or MixStyle events differ: {arm}")
    if set(record["checkpoint_sha256_by_round"]) != {str(r) for r in rounds}:
        raise ValueError(f"Unexpected checkpoint rounds: {arm}")
    for r in rounds:
        folder = "" if r == rounds[-1] else f"round_{r:03d}"
        check_models(root / "checkpoints" / folder, record["checkpoint_sha256_by_round"][str(r)])
    with (root / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if ([int(row["round"]) for row in rows] != list(range(rounds[-1]))
        or any(row["avg_acc"] or row["wcca"] or row["cfg"] for row in rows)
        or not all(math.isfinite(float(row[k])) for row in rows for k in ("local_loss", "col_loss"))
        or record["peak_cuda_memory_mb"] != max(float(row["peak_cuda_memory_mb"] or 0) for row in rows)
        or not math.isfinite(record["training_seconds"]) or record["training_seconds"] <= 0):
        raise ValueError(f"Invalid training metrics: {arm}")
    calls = record["backbone_forwards"]
    if (calls["private"] != 4 * rounds[-1] * config["train"]["max_local_batches"] or calls["other"] != 0
        or min(calls["routing"], calls["public"]) <= 0):
        raise ValueError(f"Unexpected backbone forward budget: {arm}")
    return {**record, "checkpoint_root": str(root / "checkpoints")}, root


def audit_pair(naive, aligned, mode, stage):
    for key in ("fit_trace_sha256", "mix_trace_sha256", "device", "torch", "torchvision", "cuda", "backbone_forwards"):
        if naive[0][key] != aligned[0][key]:
            raise ValueError(f"Paired Stage 3 key differs: {key}")
    n, a = naive[1], aligned[1]
    first = json_rows(n / "local_batch_trace.jsonl")
    mix = json_rows(n / "cc_mix_trace.jsonl")
    ntrace = json_rows(n / "alignment_trace.jsonl")
    atrace = json_rows(a / "alignment_trace.jsonl")
    budget = stage["smoke"]["max_local_batches"] if mode == "smoke" else 1
    rounds = naive[0]["completed_rounds"]
    first_expected = {(r, c, 0) for r in range(1, rounds+1) for c in range(4)}
    expected = {(r, c, b) for r, c, _ in first_expected for b in range(budget)}

    def trace_keys(records):
        return {(row["round"], row["client"], row["batch"]) for row in records}

    if len(first) != len(first_expected) or trace_keys(first) != first_expected:
        raise ValueError("Wrong number or order coverage of first private batches")
    if any(len(rows) != len(expected) or trace_keys(rows) != expected for rows in (mix, ntrace, atrace)):
        raise ValueError("Incomplete MixStyle/OOF pairing traces")
    active = changed = 0
    for m, x, y in zip(mix, ntrace, atrace, strict=True):
        keys = ("round", "client", "batch")
        if any(m[k] != x[k] or m[k] != y[k] for k in keys):
            raise ValueError("Mix event did not match its loss")
        for key in ("identity_sha256", "original_bias_sha256"):
            if x[key] != y[key]:
                raise ValueError(f"Paired original SSA bias differs: {key}")
        if x["used_bias_sha256"] != x["original_bias_sha256"] or x["changed_rows"] != 0:
            raise ValueError("Naive altered the detached original bias")
        if m["active"]:
            active += 1
            changed += y["changed_rows"]
            if (y["used_bias_sha256"] != y["original_bias_sha256"]) != (y["changed_rows"] > 0):
                raise ValueError("Aligned bias trace disagrees with its changed-row count")
        elif y["used_bias_sha256"] != y["original_bias_sha256"] or y["changed_rows"] != 0:
            raise ValueError("Aligned changed an inactive batch")
    if active <= 0 or changed <= 0:
        raise ValueError("The paired runs did not exercise the aligned bias")
    smoke_batches = {}
    if mode == "smoke":
        for name in ("public_trace.jsonl", *(f"audit_trace_c{c}.jsonl" for c in range(4))):
            if sha256(n / name) != sha256(a / name):
                raise ValueError(f"CPU smoke trajectory differs: {name}")
            count = len((n / name).read_bytes().splitlines())
            if count <= 0:
                raise ValueError(f"Missing observed CPU smoke data: {name}")
            smoke_batches[name] = count
    return {"private_first_batches": len(first), "mixed_trace_batches": len(mix), "active": active,
            "aligned_changed_rows": changed, "cpu_public_and_routing_batches": smoke_batches}


def dense_corrupted(correct, source, operator, num_sources, num_operators):
    indexes = source * num_operators + operator
    if not np.array_equal(np.sort(indexes), np.arange(num_sources * num_operators)):
        raise ValueError("Balanced Corrupted lacks one view per source and operator")
    dense = np.empty((correct.shape[0], len(indexes)), dtype=bool)
    dense[:, indexes] = correct
    return dense.reshape(correct.shape[0], num_sources, num_operators)


def bootstrap_scores(weights, labels, clean, corrupted, grid, dsa):
    """Use the same source multiplicities for all operators, clients and arms."""
    n = weights.sum(axis=1)
    corr_accuracy = 100 * (weights @ corrupted.mean(axis=(0, 2))) / n
    clean_accuracy = 100 * (weights @ clean.mean(axis=0)) / n
    group_acc = []
    for label in np.unique(labels):
        mask = labels == label
        group_counts = weights[:, mask].sum(axis=1, keepdims=True)
        if (group_counts <= 0).any():
            raise ValueError("Missing class in a source bootstrap draw")
        group_acc.append(100 * (weights[:, mask] @ corrupted[:, mask, :].mean(axis=0)) / group_counts)
    groups = np.stack(group_acc, axis=1)
    effects = dsa.source_effects.reshape(-1, len(labels))
    mask = np.isfinite(effects)
    seen = mask.any(axis=-1)
    est = (weights @ np.where(mask[seen], effects[seen], 0.0).T) / (weights @ mask[seen].astype(float).T)
    # DSA averages operators within a client, then weights clients equally.
    counts = seen.reshape(dsa.source_effects.shape[:2]).sum(axis=1)
    if (counts == 0).any() or not np.isfinite(est).all():
        raise ValueError("No DSA support for a client/operator bootstrap cell")
    client = [v.mean(axis=1) for v in np.split(est, np.cumsum(counts)[:-1], axis=1)]
    return {
        "dsa": np.mean(client, axis=0), "clean": clean_accuracy, "corrupted": corr_accuracy,
        "mixed": (clean_accuracy + corr_accuracy) / 2,
        "operator_grid": 100 * (weights @ grid.mean(axis=(0, 2))) / n,
        "wcca": groups.min(axis=(1, 2)), "cfg": (groups.max(axis=2) - groups.min(axis=2)).mean(axis=1),
    }


def pooled(row, key):
    value = row[key]
    return value["pooled"] if isinstance(value, dict) else value


def contrast(rows, draws, coefficients):
    return {key: {
        "delta": sum(weight * pooled(rows[arm], key) for arm, weight in coefficients.items()),
        "source_bootstrap_95": np.quantile(sum(
            weight * draws[arm][key] for arm, weight in coefficients.items()
        ), [0.025, 0.975]).tolist(),
    } for key in METRICS}


def gates(stage, arm, pair):
    limits = stage["gates"]
    erm, ber, ssa = (pair[name] for name in HISTORIC[:3])
    util = ("clean", "mixed")
    def dsa_reduction(c, minimum):
        return c["dsa"]["delta"] <= -minimum and c["dsa"]["source_bootstrap_95"][1] < 0
    def retained(c, drop):
        return min(c[key]["delta"] for key in util) >= -drop
    a = (dsa_reduction(erm, limits["a_min_dsa_reduction"])
         and retained(erm, limits["max_pooled_utility_drop_pp"])
         and all(min(erm["per_client"][key]) >= -limits["max_client_utility_drop_pp"] for key in util))
    c = (a and ber["dsa"]["source_bootstrap_95"][1] <= 0 and retained(ber, 0)
         and max(ber[k]["delta"] for k in util) >= limits["c_min_utility_gain_vs_ber_pp"])
    d = (a and dsa_reduction(ssa, limits["d_min_dsa_reduction_vs_ssa"])
         and ssa["mixed"]["delta"] >= limits["d_min_mixed_gain_pp"]
         and ssa["clean"]["delta"] >= -limits["d_max_clean_drop_pp"])
    e = None
    if arm == ARMS[1]:
        control = pair[ARMS[0]]
        e = (a and dsa_reduction(control, limits["e_min_dsa_reduction_vs_naive"])
             and retained(control, limits["e_max_utility_drop_pp"]))
    return {"A_basic": a, "C_replacement": c, "D_complementarity": d, "E_alignment": e}


def per_client(row):
    return {
        "dsa": row["dsa_by_client"], **{k: row[k]["clients"] for k in ("clean", "corrupted", "mixed")},
        "operator_grid": row["operator_grid"]["client"],
        **{k: [client[k] for client in row["per_client_groups"]] for k in ("wcca", "cfg")},
    }


def evaluate(dev, history, runs, output, device, mode, historic_recoveries=None):
    stage = frozen()
    output.mkdir(parents=True, exist_ok=False)
    locks = locked_history(history, stage, recoveries=historic_recoveries, target=output / "historical_acceptance")
    locked = [lock_candidate(src, output / "acceptance" / arm, arm, stage, mode)
              for src, arm in zip(runs, ARMS, strict=True)]
    pairing = audit_pair(*locked, mode, stage)
    locks.update(zip(ARMS, (record for record, _ in locked), strict=True))
    write_json(output / "DEV_FREEZE.json", {
        "stage_sha256": sha256(PROTOCOL), "dev_manifest_sha256": stage["dev_manifest_sha256"],
        "stage2_freeze_sha256": stage["historical_dev_lock_sha256"], "arm_locks": locks, "pairing": pairing,
    })
    verify(dev / "manifest.json", stage["dev_manifest_sha256"])
    manifest = read_json(dev / "manifest.json")
    if (manifest["stage_sha256"] != stage["historical_stage_sha256"]
        or manifest["mode"] != "historically_exposed_internal_dev"):
        raise ValueError("Wrong frozen Stage 2 Dev package")
    for name, digest in manifest["files"].items():
        verify(dev / name, digest)
    grid, labels, names, binding = load_grid(dev)
    if len(labels) != 1000 or not np.array_equal(np.bincount(labels), np.full(10, 100)) or len(names) != 15:
        raise ValueError("Dev source coverage differs from the frozen protocol")
    keep = np.ones(len(labels), dtype=bool)
    if mode == "smoke":
        keep.fill(False)
        for c in range(10):
            keep[np.flatnonzero(labels == c)[:2]] = True
    labels = labels[keep]
    source_position = np.full(len(keep), -1, dtype=np.int64)
    source_position[keep] = np.arange(len(labels))
    split = dev / "data/gamma09"
    clean_dir, corrupt_dir = split / "test_clean", split / "test_balanced"
    sources_clean = np.load(clean_dir / "test_source_ids.npy", allow_pickle=False)
    sources_corrupt = np.load(corrupt_dir / "test_source_ids.npy", allow_pickle=False)
    operators = np.load(corrupt_dir / "test_corruption_ids.npy", allow_pickle=False)
    weights = None
    if mode == "full":
        rng = np.random.default_rng(stage["dev"]["bootstrap_seed"])
        weights = np.stack([np.bincount(rng.integers(len(labels), size=len(labels)), minlength=len(labels))
                            for _ in range(stage["dev"]["bootstrap_draws"])]).astype(float)
    rows, draws = {}, {}
    for arm, lock in locks.items():
        start = perf_counter()
        checkpoint = Path(lock["checkpoint_root"])
        probability = infer_arm(checkpoint, grid[keep], device, 128)
        if not np.isfinite(probability).all():
            raise ValueError(f"Invalid paired probabilities: {arm}")
        dsa = compute_operator_dsa(probability, labels, binding)
        grid_hits = probability.argmax(-1) == labels[None, :, None]
        clean, y_clean, take_clean = read_split(clean_dir, checkpoint, device, keep)
        corrupt, y_corr, take_corr = read_split(corrupt_dir, checkpoint, device, keep)
        idx_clean = source_position[sources_clean[take_clean]]
        idx_corr = source_position[sources_corrupt[take_corr]]
        op = operators[take_corr]
        if (not np.array_equal(np.sort(idx_clean), np.arange(len(labels)))
            or not np.array_equal(y_clean, labels[idx_clean]) or not np.array_equal(y_corr, labels[idx_corr])):
            raise ValueError("Clean or Corrupted source/label alignment failed")
        clean_source = clean[:, np.argsort(idx_clean)]
        corrupt_source = dense_corrupted(corrupt, idx_corr, op, len(labels), len(names))
        clean_stats = accuracy(clean)
        corrupt_stats = accuracy(corrupt)
        mixed = (np.array(clean_stats["clients"]) + corrupt_stats["clients"]) / 2
        rows[arm] = {
            "dsa": dsa.pooled, "dsa_by_client": dsa.client.tolist(), "clean": clean_stats, "corrupted": corrupt_stats,
            "mixed": {"pooled": float(mixed.mean()), "clients": mixed.tolist()},
            "operator_grid": grid_accuracy(probability, labels), **group_metrics(corrupt, y_corr, op),
            "per_client_groups": [group_metrics(x[None], y_corr, op) for x in corrupt],
            "clean_by_class": slices(clean, y_clean), "corrupt_by_class": slices(corrupt, y_corr),
            "corrupt_by_operator": slices(corrupt, op),
            "grid_by_operator": {name: accuracy(grid_hits[:, :, i]) for i, name in enumerate(names)},
            "grid_by_class": {int(c): accuracy(grid_hits[:, labels == c, :].reshape(4, -1)) for c in np.unique(labels)},
            "training_seconds": lock["training_seconds"], "peak_training_cuda_memory_mb": lock["peak_cuda_memory_mb"],
            "training_backbone_forwards": lock.get("backbone_forwards"),
            "extra_backbone_forwards_by_design": 0 if arm in ARMS else None,
            "evaluation_seconds": perf_counter() - start,
        }
        np.save(output / f"{arm}_paired_probabilities.npy", probability, allow_pickle=False)
        np.savez_compressed(output / f"{arm}_source_correct.npz", clean=clean_source, corrupted=corrupt_source)
        if weights is not None:
            draws[arm] = bootstrap_scores(weights, labels, clean_source, corrupt_source, grid_hits, dsa)
    results = {"mode": mode, "sources": len(labels), "operators": names, "rows": rows, "pairing": pairing,
               "scope": "historically exposed internal Dev; fixed Map2; one training seed; source bootstrap only"}
    if mode == "full":
        comparisons = {}
        for arm in ARMS:
            comparisons[arm] = {}
            for base in (k for k in locks if k != arm):
                delta = contrast(rows, draws, {arm: 1, base: -1})
                delta["per_client"] = {key: (np.array(per_client(rows[arm])[key]) - per_client(rows[base])[key]).tolist()
                                       for key in METRICS}
                comparisons[arm][base] = delta
        results.update(
            comparisons=comparisons, gates={arm: gates(stage, arm, comparisons[arm]) for arm in ARMS},
            factorial_interaction=contrast(rows, draws, {ARMS[0]: 1, HISTORIC[2]: -1, HISTORIC[4]: -1, HISTORIC[0]: 1}),
            aligned_minus_naive=comparisons[ARMS[1]][ARMS[0]],
        )
    write_json(output / "DEV_RESULTS.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit-reuse")
    audit.add_argument("--stage2-freeze", type=Path, required=True)
    audit.add_argument("--stage2-results", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)
    e = sub.add_parser("evaluate")
    for name in ("dev", "stage2-freeze", "naive-run", "aligned-run", "output"):
        e.add_argument(f"--{name}", type=Path, required=True)
    e.add_argument("--stage2-recoveries", type=Path)
    e.add_argument("--mode", choices=("full", "smoke"), default="full")
    e.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.command == "audit-reuse":
        stage = frozen()
        verify(args.stage2_results, stage["historical_eval_sha256"])
        locked = locked_history(args.stage2_freeze, stage)
        write_json(args.output, {"historical_eval_sha256": stage["historical_eval_sha256"],
                                 "historical_dev_lock_sha256": stage["historical_dev_lock_sha256"],
                                 "reusable_arms": locked})
    else:
        evaluate(args.dev.resolve(), args.stage2_freeze.resolve(), (args.naive_run.resolve(), args.aligned_run.resolve()),
                 args.output.resolve(), torch.device(args.device), args.mode, args.stage2_recoveries)


if __name__ == "__main__":
    main()
