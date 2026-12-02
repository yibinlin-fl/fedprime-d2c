"""Audit frozen references and evaluate all six arms on the same internal Dev."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
from time import perf_counter

import numpy as np
import torch

from fedprime.engine.cle_v2_factorial import compute_operator_dsa, paired_bootstrap_estimand
from fedprime.models.factory import build_models
from scripts.analyze_cle_v2_factorial import infer_arm, load_grid, load_state
from scripts.analyze_cle_v2_mechanism_stage1 import grid_accuracy

from .cc_mix_data import MANIFEST, SETUP, STAGE, validate_training
from .cc_mix_train import ARMS, MODELS, training_config
from .gate0 import sha256, read_json, verify, write_json
from .pilot_data import MANIFEST as SSA_MANIFEST, load_aligned_cache, validate as validate_ssa
from .pilot_evaluate import BASELINES, extract_baseline, group_metrics


PILOT_RECORD = "tf_saci_gate1_pilot_20261125"
SSA_RECOVERIES = {
    "ssa_poe": "recovery_verified_ssa_poe_655958058862",
    "ssa_poe_ce_anchor": "recovery_verified_ssa_poe_ce_anchor_8de6c88776d2",
}
OLD_LOCK_SHA = "f2315e5350beb06a1414889423189fb575ec74a78eacf4bb19c2f6fd3d7c266b"


def normalized_config(config, arm):
    copy = json.loads(json.dumps(config))
    for name in ("experiment_name", "output_root"):
        copy.pop(name)
    for name in ("private_root", "public_root"):
        copy["data"].pop(name)
    copy["method"]["strict_fit_audit"].pop("split_path")
    copy["checkpoints"].pop("load_dir")
    copy["checkpoints"].pop("save_rounds")
    if arm == "asymhfl_pew_ber":
        fedease = copy["method"].pop("fedease")
        if (copy["method_name"] != "fedease" or copy["method"]["cl_module"] != "fedease"
                or fedease["objective"] != "ce_ber"
                or fedease["environment_mode"] != "learned" or fedease["preserve_dcl"]
                or fedease["num_environments"] != 6 or fedease.get("cdep", {}).get("enabled")
                or fedease["ber"] != {"enabled": True, "support_gamma": 0.5, "count_cap": 32,
                                      "min_group_count": 2}
                or fedease["pew"]["unknown_threshold"] != "frozen_in_annotation_manifest"):
            raise ValueError("Unexpected PEW+BER objective")
        copy["method"]["cl_module"] = "none"
        copy["method_name"] = "rahfl"
    return copy


def check_models(path, shas):
    models = build_models(MODELS, 10)
    if set(shas) != {f"client_{c}.pt" for c in range(4)}:
        raise ValueError("Four frozen client weights required")
    for c, model in models.items():
        name = f"client_{c}.pt"
        verify(path / name, shas[name])
        model.load_state_dict(load_state(path / name), strict=True)


def historical_train_files(archive, arm):
    with tarfile.open(archive, "r:gz") as tar:
        def one(suffix):
            member, = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(suffix)]
            return tar.extractfile(member).read()
        config = one("/config.resolved.json")
        contract = json.loads(one(f"/CONTRACT_{arm}.json"))
        if hashlib.sha256(config).hexdigest().upper() != contract["records"][arm]["sha256"]:
            raise ValueError("Historical config contract mismatch")
        trace_sha = hashlib.sha256(one("/local_batch_trace.jsonl")).hexdigest()
        timing = json.loads(one("/RUN_TIMING.json"))
        metrics = list(csv.DictReader(io.StringIO(one("/metrics.csv").decode("utf-8"))))
        if [int(row["round"]) for row in metrics] != list(range(40)):
            raise ValueError("Historical metrics incomplete")
        peak = max(float(row["peak_cuda_memory_mb"]) for row in metrics)
    return json.loads(config), trace_sha, timing["training_seconds"], peak


def audit_reuse(workspace, train_input, output):
    config = read_json(STAGE)
    training = validate_training(train_input)
    local = workspace / "local_runs" / PILOT_RECORD
    lock_path = local / "joint_evaluation_20261129/JOINT_FREEZE.json"
    verify(lock_path, OLD_LOCK_SHA)
    historic = read_json(lock_path)
    expected = normalized_config(training_config(train_input, output / "reference", "full", "cuda"), "")
    ssa_input = local / "openi_input_verified"
    verify(ssa_input / SSA_MANIFEST, historic["ssa_poe"]["input_sha256"])
    ssa_manifest = validate_ssa(ssa_input)
    if any(ssa_manifest["files"][k] != v for k, v in training["files"].items()):
        raise ValueError("SSA and CC-Mix training-only assets differ")
    split_path, = [k for k in training["files"] if k.startswith("splits/")]
    with np.load(ssa_input / split_path, allow_pickle=False) as split:
        for c in range(4):
            private = ssa_input / f"private/client_{c}"
            sources = np.load(private / "train_source_indices.npy", allow_pickle=False)
            labels = np.load(private / "train_labels.npy", allow_pickle=False)
            load_aligned_cache(ssa_input / f"cache/client_{c}.npz", split[f"client_{c}_fit"], sources, labels)
    output.mkdir(parents=True, exist_ok=False)
    arms = {}
    for arm in config["arm_order"][:4]:
        entry = historic[arm]
        if arm in BASELINES:
            d = workspace / "outputs/openi_downloads" / f"moderate_{arm}_formal_s0_20261025"
            archive = d / f"cle_v2_moderate_{arm}_formal_recovery_outputs.tar.gz"
            path = output / arm / "checkpoints"
            baseline = extract_baseline(arm, archive, path)
            if baseline != entry:
                raise ValueError(f"Historical archive or final weight identity drift: {arm}")
            cfg, trace, duration, peak = historical_train_files(archive, arm)
        else:
            root = local / SSA_RECOVERIES[arm]
            completed = read_json(root / "TRAINING_COMPLETE.json")
            if (completed != entry or completed["completed_rounds"] != 40 or completed["lambda"] != 0.5
                    or completed["eta"] != (1.0 if arm == "ssa_poe" else 0.5)
                    or completed["probe"] != "phi_tex" or completed["input_sha256"] != sha256(ssa_input / SSA_MANIFEST)
                    or completed["protocol_sha256"] != sha256(SETUP)):
                raise ValueError(f"Historical SSA completion mismatch: {arm}")
            verify(root / "config.resolved.json", entry["config_sha256"])
            trace = verify(root / "local_batch_trace.jsonl", entry["paired_trace_sha256"])
            cfg = read_json(root / "config.resolved.json")
            duration, peak = entry["training_seconds"], entry["peak_cuda_memory_mb"]
            path = root / "checkpoints"
        if normalized_config(cfg, arm) != expected or trace != config["frozen_first_fit_batch_sha256"]:
            raise ValueError(f"Backbone configuration or observed fit trajectory mismatch: {arm}")
        check_models(path, entry["checkpoint_sha256"])
        arms[arm] = {"checkpoint_root": str(path.resolve()), "sha256": entry["checkpoint_sha256"],
                     "training_seconds": duration, "peak_cuda_memory_mb": peak,
                     "reusable_for_internal_dev": True}
    write_json(output / "REUSE_LOCK.json", {
        "stage_sha256": sha256(STAGE), "historical_joint_lock_sha256": OLD_LOCK_SHA,
        "input_manifest_sha256": sha256(train_input / MANIFEST), "arms": arms,
        "audit_scope": "matched configuration/input/first-fit-batch hash; historical runtime/public traces incomplete",
    })


def resolve_recovery(source, target, arm, *, extra_required=()):
    if source.is_dir():
        return source
    prefix = f"outputs/{arm}/"
    members_required = {"TRAINING_COMPLETE.json", "config.resolved.json", "metrics.csv",
                        "local_batch_trace.jsonl", "cc_mix_trace.jsonl"}
    members_required.update(extra_required)
    members_required |= {f"checkpoints/{sub}client_{c}.pt"
                         for sub in ("", "round_020/", "round_030/") for c in range(4)}
    with tarfile.open(source, "r:gz") as archive:
        members = [m for m in archive.getmembers() if m.name.removeprefix(prefix) in members_required
                   and m.name.startswith(prefix)]
        if len(members) != len(members_required) or {m.name.removeprefix(prefix) for m in members} != members_required:
            raise ValueError(f"Recovery missing required files: {arm}")
        if not all(m.isfile() for m in members):
            raise ValueError("Invalid recovery file type")
        target.mkdir(parents=True, exist_ok=False)
        for member in members:
            path = target / member.name.removeprefix(prefix)
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as f, path.open("xb") as dest:
                shutil.copyfileobj(f, dest)
    return target


def lock_candidate(root, arm, stage, input_sha, mode):
    entry = read_json(root / "TRAINING_COMPLETE.json")
    rounds = stage["checkpoint_rounds"] if mode == "full" else [stage["smoke"]["rounds"]]
    expected = {"arm": arm, "stage_sha256": sha256(STAGE), "donor_strategy": stage["donors"][arm],
                "mixstyle": stage["mixstyle"], "mode": mode, "input_manifest_sha256": input_sha,
                "completed_rounds": rounds[-1], "status": "training_complete_dev_pending"}
    if any(entry.get(name) != value for name, value in expected.items()):
        raise ValueError(f"Training contract differs for {arm}")
    verify(root / "config.resolved.json", entry["config_sha256"])
    cfg = read_json(root / "config.resolved.json")
    expected_cfg = training_config(root, root, mode, cfg["device"])
    if normalized_config(cfg, arm) != normalized_config(expected_cfg, arm):
        raise ValueError(f"Resolved training settings differ for {arm}")
    trace = verify(root / "local_batch_trace.jsonl", entry["fit_trace_sha256"])
    if mode == "full" and trace != stage["frozen_first_fit_batch_sha256"]:
        raise ValueError(f"Unmatched first private batches: {arm}")
    verify(root / "cc_mix_trace.jsonl", entry["mix_trace_sha256"])
    if set(entry["checkpoint_sha256_by_round"]) != {str(r) for r in rounds}:
        raise ValueError(f"Wrong checkpoint rounds: {arm}")
    for r in rounds:
        shas = entry["checkpoint_sha256_by_round"][str(r)]
        directory = root / "checkpoints" / ("" if r == rounds[-1] else f"round_{r:03d}")
        check_models(directory, shas)
    return {**entry, "checkpoint_root": str(root / "checkpoints")}


def accuracy(correct):
    clients = 100 * correct.mean(axis=1)
    return {"pooled": float(clients.mean()), "clients": clients.tolist(), "n_per_client": correct.shape[1]}


def slices(correct, categories):
    return {int(k): accuracy(correct[:, categories == k]) for k in np.unique(categories)}


def read_split(root, checkpoints, device, keep):
    sources = np.load(root / "test_source_ids.npy", allow_pickle=False)
    chosen = keep[sources]
    images = np.load(root / "test_images.npy", mmap_mode="r", allow_pickle=False)[chosen]
    labels = np.load(root / "test_labels.npy", allow_pickle=False)[chosen]
    predictions = infer_arm(checkpoints, images[:, None], device, 128)[:, :, 0].argmax(axis=-1)
    return predictions == labels[None], labels, chosen


def deltas(rows, dsa, arm, base, settings):
    a, b = rows[arm], rows[base]
    draws = paired_bootstrap_estimand({arm: dsa[arm], base: dsa[base]}, {arm: 1, base: -1},
                                      samples=settings["bootstrap_draws"], seed=settings["bootstrap_seed"])
    scalar = lambda row, key: row[key]["pooled"] if isinstance(row[key], dict) else row[key]
    return {"dsa_delta": a["dsa"] - b["dsa"], "dsa_source_bootstrap_95": np.quantile(draws, [.025, .975]).tolist(),
            **{f"{k}_delta_pp": scalar(a, k) - scalar(b, k)
               for k in ("clean", "corrupted", "mixed", "operator_grid", "wcca", "cfg")},
            **{f"{k}_client_delta_pp": (np.array(a[k]["clients"]) - b[k]["clients"]).tolist()
               for k in ("clean", "corrupted", "mixed")}}


def gate_decisions(comparisons, arm, limits):
    erm, ber = (comparisons[arm][k] for k in BASELINES)
    retention = all(erm[f"{split}_delta_pp"] >= -limits["max_pooled_utility_drop_pp"]
                    and min(erm[f"{split}_client_delta_pp"]) >= -limits["max_client_utility_drop_pp"]
                    for split in ("clean", "mixed"))
    a = erm["dsa_delta"] <= -limits["a_min_dsa_reduction"] and erm["dsa_source_bootstrap_95"][1] < 0 and retention
    b = None
    if arm == "cc_mix":
        vanilla = comparisons[arm]["mixstyle_vanilla"]
        b = (a and vanilla["dsa_delta"] <= -limits["b_min_dsa_reduction_vs_vanilla"]
             and vanilla["dsa_source_bootstrap_95"][1] < 0
             and min(vanilla["clean_delta_pp"], vanilla["mixed_delta_pp"]) >= -limits["b_max_utility_drop_pp"])
    c = (a and ber["dsa_source_bootstrap_95"][1] <= 0
         and min(ber["clean_delta_pp"], ber["mixed_delta_pp"]) >= 0
         and max(ber["clean_delta_pp"], ber["mixed_delta_pp"]) >= limits["c_min_utility_gain_vs_ber_pp"])
    return {"A_basic": a, "B_cc_mix_specific": b, "C_replacement_potential": c}


def evaluate(dev, dev_manifest_sha, reference_lock, runs, output, device, mode):
    stage = read_json(STAGE)
    ref = read_json(reference_lock)
    if ref["stage_sha256"] != sha256(STAGE) or tuple(ref["arms"]) != tuple(stage["arm_order"][:4]):
        raise ValueError("Reference lock is incompatible with the frozen Dev protocol")
    output.mkdir(parents=True, exist_ok=False)
    lock = ref["arms"]
    new_runs = {}
    for arm, source in zip(ARMS, runs, strict=True):
        root = resolve_recovery(source, output / "acceptance" / arm, arm)
        new_runs[arm] = lock_candidate(root, arm, stage, ref["input_manifest_sha256"], mode)
    for key in ("input_manifest_sha256", "fit_trace_sha256", "source_sha256", "device", "torch", "torchvision", "cuda"):
        if len({json.dumps(r[key], sort_keys=True) for r in new_runs.values()}) != 1:
            raise ValueError(f"Candidate pairing differs: {key}")
    for arm, record in ref["arms"].items():
        check_models(Path(record["checkpoint_root"]), record["sha256"])
    lock.update(new_runs)
    write_json(output / "DEV_FREEZE.json", {"dev_manifest_sha256": dev_manifest_sha, "arm_locks": lock})
    verify(dev / "manifest.json", dev_manifest_sha)
    manifest = read_json(dev / "manifest.json")
    if manifest["stage_sha256"] != sha256(STAGE) or manifest["mode"] != "historically_exposed_internal_dev":
        raise ValueError("Wrong internal Dev package")
    for name, digest in manifest["files"].items():
        verify(dev / name, digest)
    grid, labels, names, binding = load_grid(dev)
    keep = np.ones(len(labels), dtype=bool)
    if mode == "smoke":
        keep.fill(False)
        for c in np.unique(labels):
            keep[np.flatnonzero(labels == c)[:2]] = True
    split = dev / "data/gamma09"
    operators = np.load(split / "test_balanced/test_corruption_ids.npy", allow_pickle=False)
    rows, dsa = {}, {}
    for arm in stage["arm_order"]:
        start = perf_counter()
        checkpoints = Path(lock[arm]["checkpoint_root"])
        prediction = infer_arm(checkpoints, grid[keep], device, 128)
        dsa[arm] = compute_operator_dsa(prediction, labels[keep], binding)
        grid_correct = prediction.argmax(-1) == labels[keep][None, :, None]
        clean, clean_y, _ = read_split(split / "test_clean", checkpoints, device, keep)
        corrupt, corrupt_y, chosen = read_split(split / "test_balanced", checkpoints, device, keep)
        groups = group_metrics(corrupt, corrupt_y, operators[chosen])
        mixed_clients = (np.array(accuracy(clean)["clients"]) + accuracy(corrupt)["clients"]) / 2
        rows[arm] = {
            "dsa": dsa[arm].pooled, "dsa_by_client": dsa[arm].client.tolist(),
            "clean": accuracy(clean), "corrupted": accuracy(corrupt),
            "mixed": {"pooled": float(mixed_clients.mean()), "clients": mixed_clients.tolist()},
            "operator_grid": grid_accuracy(prediction, labels[keep]),
            "wcca": groups["wcca"], "cfg": groups["cfg"], "class_operator": groups["class_operator"],
            "per_client_groups": [group_metrics(c[None], corrupt_y, operators[chosen]) for c in corrupt],
            "clean_by_class": slices(clean, clean_y), "corrupt_by_class": slices(corrupt, corrupt_y),
            "corrupt_by_operator": slices(corrupt, operators[chosen]),
            "grid_by_operator": {op: accuracy(grid_correct[:, :, i]) for i, op in enumerate(names)},
            "grid_by_class": {int(c): accuracy(grid_correct[:, labels[keep] == c, :].reshape(4, -1))
                              for c in np.unique(labels[keep])},
            "training_seconds": lock[arm]["training_seconds"], "peak_training_cuda_memory_mb": lock[arm]["peak_cuda_memory_mb"],
            "evaluation_seconds": perf_counter() - start,
        }
        if not np.isfinite(prediction).all():
            raise ValueError(f"Nonfinite probabilities: {arm}")
        np.save(output / f"{arm}_paired_probabilities.npy", prediction, allow_pickle=False)
    comparisons = {}
    decisions = {}
    if mode == "full":
        for arm in stage["arm_order"][2:]:
            comparisons[arm] = {base: deltas(rows, dsa, arm, base, stage["dev"])
                                for base in stage["arm_order"] if base != arm}
        decisions = {arm: gate_decisions(comparisons, arm, stage["gates"]) for arm in ARMS}
    write_json(output / "DEV_RESULTS.json", {
        "mode": mode, "scope": "historically exposed internal Dev; single training seed; no independent confirmation",
        "sources": int(keep.sum()), "operators": names, "rows": rows, "paired_comparisons": comparisons,
        "exploratory_gates": decisions, "training_seconds_scope": "historical ERM/BER include their old round reporting",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("audit-reuse")
    for option in ("workspace", "training-input", "output"):
        r.add_argument(f"--{option}", type=Path, required=True)
    e = sub.add_parser("evaluate")
    for option in ("dev", "reference-lock", "mixstyle-run", "cc-mix-run", "output"):
        e.add_argument(f"--{option}", type=Path, required=True)
    e.add_argument("--dev-manifest-sha256", required=True)
    e.add_argument("--mode", choices=("full", "smoke"), default="full")
    e.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.command == "audit-reuse":
        audit_reuse(args.workspace.resolve(), args.training_input.resolve(), args.output.resolve())
    else:
        evaluate(args.dev.resolve(), args.dev_manifest_sha256, args.reference_lock.resolve(),
                 (args.mixstyle_run.resolve(), args.cc_mix_run.resolve()), args.output.resolve(),
                 torch.device(args.device), args.mode)


if __name__ == "__main__":
    main()
