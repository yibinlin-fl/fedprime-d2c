"""Replicate Stage 4A OOF statistics on a second private training partition."""

import argparse
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from PIL import __version__ as pillow_version
from threadpoolctl import threadpool_limits
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity

from fedprime.data.loaders import _cifar10_train_from_tar, partition_private_data
from fedprime.data.strict_fit_audit import stratified_fit_audit_indices
from scripts.prepare_cle_v2_factorial_data import SEED, build_class_operator_map, generate_client_condition

from .audit_dev_sources import MAIN_PATH
from .cc_mix_data import load_moderate
from .gate0 import HERE, SPLIT, read_json, sha256, verify, write_json
from .ssa import descriptors, fit_oof
from .stage4a_diagnose import oof_arrays, oof_stats


CONFIG = HERE / "stage4a_replication.json"
OLD = "tf_saci_stage4a_20261203/fit_diagnostics"
OLD_CACHE = "tf_saci_gate0_verified_20261123"
FIELDS = ("train_source_indices", "train_labels", "train_is_corrupted",
          "train_severity_ids", "train_corruption_ids")


def condition_inputs(cfg, base):
    aug = cfg["augmentation"]
    if (aug["generation_seed"] != SEED
        or aug["binding_map_seed"] != base["binding_map_seed"]
        or aug["corruption_rate"] != base["corruption_rate"]
        or cfg["partition"]["alpha"] != base["dirichlet_alpha"]
        or any(gamma != base["gammas"][name] for name, gamma in aug["gammas"].items())):
        raise ValueError("Moderate conditions differ from the reference")
    seen = base["seen_operators"]
    binding = build_class_operator_map(4, 10, seen, aug["binding_map_seed"])
    expected = {int(k): {int(c): op for c, op in v.items()} for k, v in base["class_operator_map"].items()}
    if binding != expected:
        raise ValueError("Binding map does not reproduce")
    return binding, seen, dict(zip(base["operators"], range(len(base["operators"]))))


def summarize(cache, flags, support_min):
    y, folds = cache["labels"], cache["fold"]
    values, folded = oof_arrays(cache)
    # Sensitivity changes scoring rows only. The original fits and priors remain fixed.
    supported = np.bincount(y, minlength=10)[y] >= support_min
    present = np.ones(len(y), dtype=bool)
    slices = {"aggregate": present, "clean": ~flags, "corrupted": flags,
              "supported_only": supported, "clean_supported_only": supported & ~flags,
              "corrupted_supported_only": supported & flags}
    stats = {key: oof_stats(y, values, mask) for key, mask in slices.items()}
    stats["by_class"] = {str(k): oof_stats(y, values, y == k) for k in range(10)}
    stats["by_fold"] = {}
    for k, counts in folded.items():
        held = folds == k
        stats["by_fold"][str(k)] = {
            **counts, **oof_stats(y, values, held),
            **{key: oof_stats(y, values, mask & held) for key, mask in slices.items() if key != "aggregate"},
        }
    stats["iterations"] = cache["iterations"].tolist()
    return stats


def old_cache(source, record, rows, ids, labels):
    path = source / record["file"]
    verify(path, record["sha256"])
    with np.load(path, allow_pickle=False) as f:
        cache = dict(f)
    for name, expected in (("sample_ids", rows), ("source_ids", ids[rows]), ("labels", labels[rows])):
        if not np.array_equal(cache[name], expected):
            raise ValueError(f"Frozen OOF alignment failed: {path}, {name}")
    return cache


def replay_check(package, base, name, c, generated, fit_rows):
    root = package / f"data/{name}/client_{c}"
    pins = base["conditions"][name]["clients"][str(c)]
    mismatches = {}
    for key in (*FIELDS, "train_images"):
        relative = f"{key}.npy"
        path = root / relative
        verify(path, pins[relative]["sha256"])
        frozen = np.load(path, mmap_mode="r", allow_pickle=False)
        equal = frozen[fit_rows] == generated[key][fit_rows] if key == "train_images" else frozen == generated[key]
        different = ~equal.reshape(len(equal), -1).all(axis=1)
        if different.any() and key != "train_images":
            raise ValueError(f"Frozen private replay differed in {name}/C{c}/{key}")
        if key == "train_images":
            for op in np.unique(generated["train_corruption_ids"][fit_rows][different]):
                mismatches[str(op)] = int((different & (generated["train_corruption_ids"][fit_rows] == op)).sum())
    return mismatches


def run(workspace, output):
    start = perf_counter()
    local = workspace / "local_runs"
    cfg = read_json(CONFIG)
    package = local / MAIN_PATH
    base = load_moderate(package)
    verify(package / "manifest.json", cfg["original_data_manifest_sha256"])
    reference = local / OLD
    diagnostic = read_json(reference / "DIAGNOSTIC_MANIFEST.json")
    verify(reference / "DIAGNOSTIC_MANIFEST.json", cfg["original_diagnostic_manifest_sha256"])
    old_stats = read_json(reference / "OOF_DIAGNOSIS.json")
    verify(reference / "OOF_DIAGNOSIS.json", diagnostic["files"]["OOF_DIAGNOSIS.json"])
    gate0_root = local / OLD_CACHE
    stage4a_protocol = read_json(HERE / "stage4a_protocol.json")
    verify(gate0_root / "FIT_MANIFEST.json", stage4a_protocol["fit_manifest_sha256"])
    gate0 = read_json(gate0_root / "FIT_MANIFEST.json")
    probe = {key: value for key, value in cfg["probe"].items() if key != "feature"}
    if probe != gate0["config"]["probe"] or cfg["probe"]["feature"] != gate0["config"]["primary_feature"]:
        raise ValueError("Frozen Gate 0 probe differs")
    verify(package / SPLIT, base["strict_split"]["sha256"])
    train_archive = workspace / cfg["cifar10_train_archive"]
    if not check_integrity(str(train_archive), CIFAR10.tgz_md5):
        raise ValueError("CIFAR-10 archive does not match the published MD5")
    images, labels = _cifar10_train_from_tar(train_archive.parent)
    binding, seen, operator_ids = condition_inputs(cfg, base)
    parts = cfg["partition"]
    seeds = (base["partition_seed"], cfg["comparison_partition_seed"])
    observations, inventory, locks, private_fit = {}, {}, {}, {}
    output.mkdir(parents=True, exist_ok=False)
    with np.load(package / SPLIT, allow_pickle=False) as split, threadpool_limits(limits=1):
        settings = {k: v for k, v in cfg["fit_audit"].items() if k != "seed_rule"}
        if any(split[k][0] != v for k, v in settings.items()):
            raise ValueError("Reference fit/audit parameters changed")
        for seed in seeds:
            records, manifest, collection = {}, {}, {}
            observations[str(seed)], inventory[str(seed)], private_fit[seed] = records, manifest, collection
            partition = partition_private_data(
                labels, parts["clients"], parts["classes"], "dirichlet", parts["alpha"],
                parts["samples_per_client"], partition_seed=seed,
            )
            if len(set(np.concatenate(list(partition.values())))) != sum(map(len, partition.values())):
                raise ValueError("Private clients share a training source")
            for c, ids in partition.items():
                ids = np.asarray(ids, dtype=np.int64)
                fit, audit = stratified_fit_audit_indices(labels[ids], **settings, seed=c)
                if seed == seeds[0] and (not np.array_equal(fit, split[f"client_{c}_fit"])
                                         or not np.array_equal(audit, split[f"client_{c}_audit"])):
                    raise ValueError("Frozen fit and audit rows did not reproduce")
                records[str(c)], manifest[str(c)], collection[c] = {}, {}, ids[fit]
                paired = None
                for name, gamma in cfg["augmentation"]["gammas"].items():
                    block = generate_client_condition(
                        images, labels, ids, client_id=c, gamma=gamma, binding=binding, seen=seen,
                        operator_to_id=operator_ids, corruption_rate=cfg["augmentation"]["corruption_rate"],
                    )
                    y, flags = block["train_labels"][fit], block["train_is_corrupted"][fit]
                    if seed == seeds[0]:
                        errors = replay_check(package, base, name, c, block, fit)
                        old = gate0["records"][f"{name}_client{c}"]["scores"][cfg["probe"]["feature"]]
                        cache = old_cache(gate0_root, old, fit, ids, labels[ids])
                    else:
                        errors = None
                        features = descriptors(block["train_images"][fit])[cfg["probe"]["feature"]]
                        fitted = fit_oof(features, y, fit, ids[fit], **probe)
                        cache = {**vars(fitted), "labels": y, "source_ids": ids[fit]}
                        filename = f"seed{seed}_{name}_client{c}_phi_tex.npz"
                        np.savez_compressed(output / filename, **cache)
                        locks[filename] = sha256(output / filename)
                    pair = (cache["fold"], flags, y, block["train_severity_ids"][fit])
                    clean_ids = fit[~flags]
                    if not np.array_equal(block["train_images"][clean_ids], images[ids[clean_ids]]):
                        raise ValueError("Clean controls differ from raw source images")
                    if paired is not None and not all(np.array_equal(a, b) for a, b in zip(pair, paired, strict=True)):
                        raise ValueError("Gamma pair differs in fold, mask, labels, or severity")
                    paired = pair
                    rows = summarize(cache, flags, cfg["support_sensitivity_min_fit_count"])
                    if seed == seeds[0]:
                        for key, val in old_stats[name][str(c)].items():
                            if key in ("aggregate", "clean", "corrupted", "by_class") and rows[key] != val:
                                raise ValueError(f"Archived OOF statistics changed: {name}/C{c}/{key}")
                    bound = np.array([operator_ids[binding[c][int(label)]] for label in y])
                    op = block["train_corruption_ids"][fit]
                    rows["bound_operator_fraction_corrupted"] = float((op[flags] == bound[flags]).mean())
                    rows["reference_fit_pixel_mismatch_by_operator"] = errors
                    records[str(c)][name] = rows
                    manifest[str(c)][name] = {
                        "fit_rows": fit.tolist(), "audit_rows": audit.tolist(), "client_source_ids": ids.tolist(),
                        "fit_labels": y.tolist(), "fit_fold": cache["fold"].tolist(),
                        "fit_operator_id": op.tolist(), "fit_severity": pair[-1].tolist(),
                    }
                    print(f"seed={seed} {name} c={c} fit={len(fit)} pixel_mismatches={errors}", flush=True)
    hits = [[int(np.intersect1d(a, b).size) for b in private_fit[seeds[1]].values()]
            for a in private_fit[seeds[0]].values()]
    write_json(output / "DATA_MANIFEST.json", {
        "source_archive": str(train_archive), "source_archive_md5": CIFAR10.tgz_md5,
        "source_archive_sha256": sha256(train_archive), "source_split": "CIFAR-10 train batches 1–5",
        "reference_private_manifest_sha256": cfg["original_data_manifest_sha256"], "binding_map": binding,
        "reference_split_sha256": base["strict_split"]["sha256"], "seen_operators": seen,
        "operator_ids": operator_ids, "fit_inventory": inventory, "fit_source_overlap_matrix": hits,
    })
    write_json(output / "OOF_REPLICATION.json", {
        "config": cfg, "partition_seed_results": observations, "new_oof_cache_sha256": locks,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "pillow": pillow_version, "threadpool_limit": 1},
        "wall_seconds": perf_counter() - start,
    })
    write_json(output / "RUN_MANIFEST.json", {
        "code_sha256": sha256(Path(__file__)), "config_sha256": sha256(CONFIG),
        "artifact_sha256": {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.workspace.resolve(), args.output.resolve())
