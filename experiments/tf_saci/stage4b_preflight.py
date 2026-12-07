"""Audit the unchanged training archive and freeze Stage 4B launch assets locally."""

import argparse
import hashlib
from pathlib import Path
import tarfile

import numpy as np

from .cc_mix_data import MANIFEST as STAGE2_MANIFEST
from .gate0 import SPLIT, read_json, verify, write_json
from .pilot_data import MANIFEST
from .ssa_mixstyle_data import ARCHIVE, audit_training, check_training, frozen
from .stage4b_policy import FREEZE, freeze, mean_match, source_hashes, text_hash, verified_coefficients


def audit_archive(source, manifest, archive_sha, manifest_sha):
    verify(source, archive_sha)
    wanted = {**manifest["files"], MANIFEST: manifest_sha}
    seen = set()
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or member.name not in wanted or member.name in seen:
                raise ValueError(f"Unexpected training member: {member.name}")
            digest = hashlib.sha256()
            with archive.extractfile(member) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != wanted[member.name]:
                raise ValueError(f"Training archive member differs: {member.name}")
            seen.add(member.name)
    if seen != set(wanted):
        raise ValueError("Training archive member whitelist is incomplete")
    return wanted


def prepare(workspace, output):
    stage, settings = frozen(), freeze()
    local = workspace / "local_runs"
    gate = local / "tf_saci_gate1_pilot_20261125"
    root = gate / "openi_input_verified"
    stage2 = local / "tf_saci_cc_mix_stage1_20261201" / "training_input" / STAGE2_MANIFEST
    fit_manifest = local / "tf_saci_gate0_verified_20261123" / "FIT_MANIFEST.json"
    audit = audit_training(root, stage2, fit_manifest)
    rows, caches, allocations = verified_coefficients(root, settings)
    reference = local / "tf_saci_stage4a_r_20261207"
    replication = reference / "OOF_REPLICATION.json"
    inventory = reference / "DATA_MANIFEST.json"
    verify(replication, settings["fit_statistics_provenance_sha256"])
    verify(inventory, settings["data_inventory_provenance_sha256"])
    ref = read_json(replication)["partition_seed_results"]["0"]
    roles = read_json(inventory)["fit_inventory"]["0"]
    with np.load(root / SPLIT, allow_pickle=False) as splits:
        for c, (ids, _, sources, labels) in caches.items():
            subset = roles[str(c)]["gamma09"]
            supported = ref[str(c)]["gamma09"]["aggregate"]
            if (not np.array_equal(ids, subset["fit_rows"]) or not np.array_equal(labels[ids], subset["fit_labels"])
                or not np.array_equal(sources, subset["client_source_ids"])
                or not np.array_equal(splits[f"client_{c}_audit"], subset["audit_rows"])):
                raise ValueError(f"Fit provenance rows disagree for C{c}")
            with np.load(root / f"cache/client_{c}.npz", allow_pickle=False) as cache:
                if not np.array_equal(cache["fold"], subset["fit_fold"]):
                    raise ValueError(f"Stage 4A-R fold assignments differ for C{c}")
            if any(not np.isclose(rows[c][key], supported[key], atol=2e-12, rtol=0)
                   for key in ("prior_nll", "fitted_nll", "normalized_nll_gain")):
                raise ValueError(f"Independent Stage 4B NLLs disagree for C{c}")
    original = gate / ARCHIVE
    manifest = check_training(root)
    members = audit_archive(original, manifest, stage["archive_sha256"], stage["input_manifest_sha256"])
    expected = settings["planned_exposures"]
    estimates = {
        arm: mean_match([lam * row["centered_bias_l2_mean"] for lam, row in zip(values, rows, strict=True)], expected)
        for arm, values in allocations.items()
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "STAGE4B_TRAINING_ASSETS.json", {
        "archive": {"path": str(original), "bytes": original.stat().st_size, "sha256": stage["archive_sha256"],
                    "input_manifest_sha256": stage["input_manifest_sha256"], "member_sha256": members},
        "input_reused": True, "aligned_fit_and_cache_audit": audit, "fit_statistics": rows,
        "allocation_by_arm": allocations, "planned_exposures": expected,
        "fit_mean_centered_bias_weighted_estimate": estimates, "freeze_sha256": text_hash(FREEZE),
        "source_sha256": source_hashes(), "scientific_evidence": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.workspace.resolve(), args.output.resolve())
