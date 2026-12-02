"""Validate and reuse the immutable joint training-only input for Stage 3."""

import argparse
from pathlib import Path

import numpy as np

from scripts.openi_tf_saci_pilot_entry import extract_input

from .cc_mix_data import FILES as STAGE2_FILES, MANIFEST as STAGE2_MANIFEST, STAGE as STAGE2
from .gate0 import HERE, SPLIT, read_json, sha256, verify, write_json
from .pilot_data import MANIFEST, load_aligned_cache, validate


PROTOCOL = HERE / "ssa_mixstyle_stage3.json"
ARCHIVE = "tf_saci_gate1_pilot_training_input.tar.gz"
CACHE_FIELDS = {"sample_ids", "fold", "active", "raw", "bias", "prediction",
                "prior_prediction", "iterations", "labels", "source_ids"}


def frozen():
    stage = read_json(PROTOCOL)
    verify(STAGE2, stage["historical_stage_sha256"])
    earlier = read_json(STAGE2)
    pilot = read_json(HERE / "gate1_pilot.json")
    if (
        any(earlier[key] != stage[key] for key in ("mixstyle", "smoke", "checkpoint_rounds",
                                                  "frozen_first_fit_batch_sha256"))
        or earlier["donors"]["mixstyle_vanilla"] != "permutation"
        or any(earlier["dev"][key] != value for key, value in stage["dev"].items())
        or stage["ssa"] != {"feature": pilot["probe"], "strength": pilot["lambda_abs"],
                            "eta": pilot["arms"]["ssa_poe"]}
    ):
        raise ValueError("Stage 3 no longer matches the frozen SSA/MixStyle protocols")
    return stage


def check_training(root):
    stage = frozen()
    verify(root / MANIFEST, stage["input_manifest_sha256"])
    manifest = validate(root)
    if manifest["fit_manifest_sha256"] != stage["historical_fit_manifest_sha256"]:
        raise ValueError("Original Gate 0 fit evidence does not match")
    return manifest


def audit_training(root, stage2_manifest, fit_manifest):
    stage = frozen()
    manifest = check_training(root)
    verify(stage2_manifest, stage["stage2_input_manifest_sha256"])
    baseline = read_json(stage2_manifest)
    if set(baseline["files"]) != STAGE2_FILES or any(
        baseline["files"][name] != manifest["files"][name] for name in STAGE2_FILES
    ):
        raise ValueError("Stage 2 and Stage 3 training inputs differ")
    verify(fit_manifest, stage["historical_fit_manifest_sha256"])
    fit_evidence = read_json(fit_manifest)
    settings = fit_evidence["config"]["probe"]
    rows_by_client = {}
    with np.load(root / SPLIT, allow_pickle=False) as splits:
        for client in range(4):
            name = f"cache/client_{client}.npz"
            pin = fit_evidence["records"][f"gamma09_client{client}"]["scores"][stage["ssa"]["feature"]]["sha256"]
            if manifest["files"][name] != pin:
                raise ValueError("Training OOF did not come from the frozen phi_tex output")
            private = root / f"private/client_{client}"
            sources = np.load(private / "train_source_indices.npy", allow_pickle=False)
            labels = np.load(private / "train_labels.npy", allow_pickle=False)
            fit = splits[f"client_{client}_fit"]
            audit = splits[f"client_{client}_audit"]
            ids, cached = load_aligned_cache(root / name, fit, sources, labels)
            if np.intersect1d(sources[ids], sources[audit]).size:
                raise ValueError("An OOF fit source appeared in the routing audit")
            with np.load(root / name, allow_pickle=False) as cache:
                if set(cache.files) != CACHE_FIELDS:
                    raise ValueError("Unexpected OOF cache fields")
                raw, active, fold = (cache[key] for key in ("raw", "active", "fold"))
                if raw.shape != cached.shape or active.shape != cached.shape or cached.shape[1] != settings["classes"]:
                    raise ValueError("Unexpected task class order or score shape")
                if np.any(~active[np.arange(len(ids)), labels[ids]]) or not np.isfinite(raw[active]).all():
                    raise ValueError("An OOF task score is missing or invalid")
                fold_counts = []
                for fold_id in range(settings["folds"]):
                    held = fold == fold_id
                    training_counts = np.bincount(labels[ids[~held]], minlength=settings["classes"])
                    if not held.any() or not np.all(active[held] == (training_counts > 0)):
                        raise ValueError("OOF columns do not match the fold's sorted task classes")
                    fold_counts.append(int(held.sum()))
                if sum(fold_counts) != len(ids):
                    raise ValueError("Cache contains an invalid OOF fold ID")
                subtotal = np.where(active, raw, 0).sum(axis=1, keepdims=True)
                centered = np.where(active, raw - subtotal / active.sum(axis=1, keepdims=True), 0)
                bias = np.clip(centered, -settings["clip"], settings["clip"])
                np.testing.assert_allclose(cached, bias, atol=1e-6, rtol=0)
                rows_by_client[str(client)] = {
                    "fit": len(ids), "audit": len(audit), "fold_counts": fold_counts,
                    "bias_min": float(cached.min()), "bias_max": float(cached.max()), "sha256": pin,
                }
    return rows_by_client


def extract(source, target, archive_sha, manifest_sha):
    stage = frozen()
    if (archive_sha.lower(), manifest_sha.lower()) != (stage["archive_sha256"], stage["input_manifest_sha256"]):
        raise ValueError("Choose the exact frozen Stage 3 archive and manifest pins")
    extract_input(source, target, archive_sha)
    check_training(target)


def prepare(workspace, output):
    stage = frozen()
    local = workspace / "local_runs"
    old = local / "tf_saci_gate1_pilot_20261125"
    stage2 = local / "tf_saci_cc_mix_stage1_20261201" / "training_input" / STAGE2_MANIFEST
    fit = local / "tf_saci_gate0_verified_20261123" / "FIT_MANIFEST.json"
    clients = audit_training(old / "openi_input_verified", stage2, fit)
    source = old / ARCHIVE
    verify(source, stage["archive_sha256"])
    output.mkdir(parents=True, exist_ok=True)
    record = {
        "path": str(source.resolve()), "bytes": source.stat().st_size,
        "archive_sha256": stage["archive_sha256"], "input_manifest_sha256": stage["input_manifest_sha256"],
        "original_content_reused": True, "oof_cache_audit": clients,
    }
    receipt = output / "TRAINING_ASSETS.json"
    if receipt.exists():
        if read_json(receipt) != record:
            raise ValueError("Existing Stage 3 training asset receipt differs")
    else:
        write_json(receipt, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.workspace.resolve(), args.output.resolve()), flush=True)


if __name__ == "__main__":
    main()
