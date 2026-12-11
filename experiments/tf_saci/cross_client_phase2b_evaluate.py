"""Evaluate only an accepted Stage 2B pair and its frozen historical Dev references."""
import argparse
import os
from pathlib import Path

import numpy as np

from fedprime.utils.eval_resume import EvaluationGuard

from .cross_client_phase2b_decision import decide
from .ssa_mixstyle_data import frozen
from .stage5a_dev_inference import arm_models, load_dev
from .stage5a_dev_metrics import active_scores, compare, score, seed0_caches
from .stage5a_recovery import digest, read_json, require, write_json


ARMS = ("m1", "m2")
PAIRS = (("m2", "m1"), ("m2", "m0"), ("m1", "a2"), ("m2", "static_prop"), ("m2", "pew_ber"), ("m2", "naive"))


def collision_groups(workspace, labels, binding):
    from .cross_client_phase2a import class_graph

    root = workspace / "local_runs/tf_saci_cross_client_phase2a_20261210/full_acceptance_20261210"
    pin = read_json(root / "PHASE2A_CACHE_RECEIPT.json")
    require(digest(root / "PHASE2A_CACHE_RECEIPT.json") ==
            "18d562deb08ed3ead225019c4297c40db203418ca702e831bb0dbfa19d1a2ea3", "Graph asset pin")
    fold_counts = []
    for c in range(4):
        name = f"m1/client_{c}.npz"
        require(digest(root / name) == pin["caches"][name]["sha256"], "Graph class-support input pin")
        with np.load(root / name, allow_pickle=False) as data:
            y, assignments = data["labels"], data["fold"]
            fold_counts.append([np.bincount(y[assignments != f], minlength=10) for f in range(5)])
    counts = np.asarray(fold_counts)
    cells = np.full((4, 15, len(labels)), "not_applicable", dtype="<U23")
    for client in range(4):
        graphs = [class_graph(counts[:, fold], client) for fold in range(5)]
        peers = dict(zip(graphs[0].edges, graphs[0].peers, strict=True))
        require(all(peers == dict(zip(g.edges, g.peers, strict=True)) for g in graphs[1:]), "Fold-specific peers changed")
        for operator in np.unique(binding[client]):
            target = np.flatnonzero(binding[client] == operator)
            for y in np.unique(labels):
                if np.isin(y, target):
                    continue
                lists = [peers.get(tuple(sorted((int(y), int(t)))), ()) for t in target]
                if any(len(p) < 2 for p in lists):
                    category = "insufficient_peers"
                else:
                    same = any(binding[p, t] == operator for t, ps in zip(target, lists, strict=True) for p in ps)
                    reverse = any(binding[p, y] == operator for ps in lists for p in ps)
                    category = ("same_and_reverse" if same and reverse else "same_direction" if same
                                else "reverse_only" if reverse else "no_collision")
                cells[client, operator, labels == y] = category
    return cells


def stratified_dsa(probabilities, labels, binding, groups, weights):
    from fedprime.engine.cle_v2_factorial import compute_operator_dsa

    effects = compute_operator_dsa(probabilities, labels, binding).source_effects
    rows = {}
    for c in range(4):
        for group in ("same_direction", "reverse_only", "same_and_reverse", "no_collision", "insufficient_peers"):
            keep = (groups[c] == group) & np.isfinite(effects[c])
            counts = keep.sum(axis=0)
            effects_by_source = np.where(keep, effects[c], 0).sum(axis=0)
            total = int(counts.sum())
            if total:
                denominator = weights @ counts
                draws = np.divide(weights @ effects_by_source, denominator,
                                  out=np.full(len(weights), np.nan), where=denominator > 0)
                rows[c, group] = (total, float(effects_by_source.sum() / total), draws)
            else:
                rows[c, group] = (0, None, np.full(len(weights), np.nan))
    return rows


def validated_inference(workspace, accepted, cache):
    labels, names, binding, views, manifest = load_dev(workspace, verify_files=True)
    del views
    inference = read_json(cache / "INFERENCE_RUN.json")
    require(inference["acceptance_sha256"] == digest(accepted) and
            inference["dev_manifest_sha256"] == digest(manifest) and
            inference["batch_size"] == 64 and inference["fp32_tf32_disabled"] is True,
            "Cached inference does not match the frozen evaluation inputs")
    return labels, names, binding, manifest, inference


def infer(workspace, accepted, output, batch, receipt, guard, *, arms=ARMS):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    require(batch == 64, "Use the frozen batch of 64 until equivalence for a different batch is verified")
    torch.set_num_threads(1)
    require(torch.cuda.is_available(), "Local CUDA is required for missing prediction views")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    labels, names, binding, views, manifest = load_dev(workspace, verify_files=True)
    mean = torch.tensor([125.3/255.,123./255.,113.9/255.], dtype=torch.float32, device="cuda").view(1,-1,1,1)
    std = torch.tensor([63./255.,62.1/255.,66.7/255.], dtype=torch.float32, device="cuda").view(1,-1,1,1)
    inference = {"acceptance_sha256": digest(accepted), "dev_manifest_sha256": digest(manifest),
                 "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(), "batch_size": batch,
                 "fp32_tf32_disabled": True}
    identity = {**inference, "cuda":torch.version.cuda, "cudnn":torch.backends.cudnn.version(),
                "deterministic":True, "transform_and_inference_sha256":digest(
                    Path(__file__).with_name("stage5a_dev_inference.py"))}
    guard.set_phase("small GPU stability probe")
    arm_models(torch, "m1", receipt, views, output, batch, mean, std, guard, probe=True)
    inference["outputs"] = {}
    for a in arms:
        (output / a).mkdir(exist_ok=True)
        arm_models(torch, a, receipt, views, output, batch, mean, std, guard, probe=False, resume_identity=identity)
        inference["outputs"][a] = {f"client_{c}.npz": digest(output / a / f"client_{c}.npz") for c in range(4)}
    inference["telemetry"] = guard.summary()
    write_json(output / "INFERENCE_RUN.json", inference)
    return labels, names, binding, manifest, inference


def run(workspace, accepted, output, batch, cache=None):
    receipt = read_json(accepted)
    require(receipt["status"] == "TRAINING_PAIR_ACCEPTED" and set(receipt["training_arms"]) == set(ARMS),
            "Formal recovery acceptance required before Dev read")
    for a in ARMS:
        entry = receipt["training_arms"][a]
        require(digest(Path(entry["archive"])) == entry["archive_sha256"], f"{a} accepted archive changed")
    output.mkdir(parents=True, exist_ok=True)
    require(not (output / "PHASE2B_DEV_RESULTS.json").exists(), "A complete result already exists; replay in a new folder")
    guard = EvaluationGuard(output / "RESOURCE_TELEMETRY.jsonl", gpu=cache is None)
    guard.observe(force=True)
    scoring_telemetry = EvaluationGuard(output / "SCORING_TELEMETRY.jsonl", gpu=False)
    if cache is None and not (output / "INFERENCE_RUN.json").exists():
        infer(workspace, accepted, output, batch, receipt, guard)
        return  # Release the GPU context on exit; invoke again to score the pinned arrays.
    source = output if cache is None else cache
    labels, names, binding, manifest, inference = validated_inference(workspace, accepted, source)
    scoring_telemetry.set_phase("score frozen predictions")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        score_phase2b(workspace, labels, names, binding, manifest, inference, source, output, scoring_telemetry)


def score_phase2b(workspace, labels, names, binding, manifest, inference, source, output, guard):
    from .stage4b_evaluate import cached_views, load_history
    from .stage4b_policy import freeze

    rng = np.random.default_rng(20261201)
    weights = np.stack([np.bincount(rng.integers(len(labels), size=len(labels)), minlength=len(labels))
                        for _ in range(2000)]).astype(float)
    history, _, _ = seed0_caches(workspace, digest(manifest))
    stage3 = workspace / "local_runs/tf_saci_stage3_20261203/stage3_internal_dev"
    _, pins = load_history(stage3, freeze(), frozen())
    collision = collision_groups(workspace, labels, binding)
    rows, slices = {}, {}
    for a in (*ARMS, "m0", "a2", "static_prop", "pew_ber", "naive"):
        guard.set_phase(f"score {a}")
        if a in ARMS:
            preds = active_scores(source, a, inference)
        elif a == "a2":
            preds = cached_views(stage3, pins["ssa_poe"])
            require(preds is not None, "A2 frozen historical cache missing")
        else:
            preds = history("erm" if a == "m0" else a)
        rows[a] = score(*preds, labels, names, binding, weights, guard, draw_block=64)
        slices[a] = stratified_dsa(preds[0], labels, binding, collision, weights)
        del preds
    comparisons, raw = {}, {}
    for a, b in PAIRS:
        key = f"{a}_vs_{b}"
        comparisons[key], raw[a, b] = compare(rows, a, b)
        stratified = []
        for (client, group), (count, value, sample) in slices[a].items():
            _, baseline, prior = slices[b][client, group]
            valid = np.isfinite(sample - prior)
            stratified.append({"client": client, "collision": group, "cells": count,
                               "candidate": value, "baseline": baseline, "valid_draws": int(valid.sum()),
                               "delta": value - baseline if count else None,
                               "95_ci": np.quantile((sample - prior)[valid], [.025, .975]).tolist() if valid.any() else None})
        comparisons[key]["dsa_collision_slices"] = stratified
    draws = {"source_multiplicities": weights.astype(np.uint16)}
    for a, (_, pooled, clients) in rows.items():
        for metric, values in pooled.items():
            draws[f"{a}_{metric}"] = values
            draws[f"{a}_{metric}_by_client"] = np.stack([v[metric] for v in clients])
        for (client, group), (_, _, values) in slices[a].items():
            draws[f"{a}_c{client}_{group}_dsa"] = values
    guard.set_phase("write bootstrap evidence")
    draws_path = output / "PHASE2B_SOURCE_BOOTSTRAP_DRAWS.npz"
    if draws_path.exists():
        from uuid import uuid4
        draws_path = output / f"PHASE2B_SOURCE_BOOTSTRAP_DRAWS.{uuid4().hex}.npz"
    with draws_path.open("xb") as stream:
        np.savez_compressed(stream, **draws)
    write_json(output / "PHASE2B_DEV_RESULTS.json", {
        "status": "INTERNAL_DEV_EVALUATION_COMPLETE", "dev_provenance": "HOLD_DEV_PROVENANCE",
        "inference": inference, "bootstrap_draws": 2000, "bootstrap_seed": 20261201,
        "bootstrap_scope": "Fixed weights, shared source sampling uncertainty",
        "bootstrap_draws_sha256": digest(draws_path), "bootstrap_draws_file": draws_path.name, "arms": {a: r[0] for a, r in rows.items()},
        "restored_classes_by_client": [[2], [2], [5], [2, 5]], "operators": names,
        "comparisons": comparisons, "strict_training_pair": ["m2", "m1"],
        "historical_references": ["m0", "a2", "static_prop", "pew_ber", "naive"],
        "decision": decide(raw["m2", "m1"], raw["m2", "m0"], technical_pass=True),
        "resources": guard.summary(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "acceptance", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cached-inference", type=Path, help="Read a verified complete inference directory")
    args = parser.parse_args()
    run(args.workspace.resolve(), args.acceptance.resolve(), args.output.resolve(), args.batch_size,
        args.cached_inference.resolve() if args.cached_inference else None)
