"""Build disjoint training-only and internal-Dev packages for CC-Mix."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile

import numpy as np

from fedprime.data.loaders import _cifar10_train_from_tar, cifar100_train_images_from_tar
from scripts.prepare_cle_v2_factorial_data import EVAL_SEED, make_test_arrays, write_arrays

from . import audit_dev_sources as history
from .gate0 import FIT_FILES, SPLIT, read_json, sha256, verify, write_json


HERE = Path(__file__).resolve().parent
STAGE = HERE / "cc_mix_stage1.json"
SETUP = HERE / "gate1_protocol.json"
MANIFEST = "CC_MIX_TRAINING_INPUT.json"
ARCHIVE = "tf_saci_cc_mix_stage2_training_only.tar.gz"
FILES = {SPLIT, "public/cifar-100-python.tar.gz"} | {
    f"initial_states/client_{c}.pt" for c in range(4)
} | {f"private/client_{c}/{name}" for c in range(4) for name in FIT_FILES}


def load_moderate(package):
    verify(package / "manifest.json", history.MANIFEST_HASHES[history.MAIN_PATH])
    base = read_json(package / "manifest.json")
    if (base["partition_seed"], base["binding_map_seed"], base["dirichlet_alpha"],
            base["corruption_rate"], base["gammas"]["gamma09"]) != (0, 2, 1.0, 0.5, 0.9):
        raise ValueError("Moderate protocol mismatch")
    return base


def training_pins(base):
    pins = {
        SPLIT: base["strict_split"]["sha256"],
        "public/cifar-100-python.tar.gz": base["public"]["sha256"],
        **{f"initial_states/client_{c}.pt": base["initialization"]["models"][str(c)]["sha256"]
           for c in range(4)},
        **{f"private/client_{c}/{name}": base["conditions"]["gamma09"]["clients"][str(c)][name]["sha256"]
           for c in range(4) for name in FIT_FILES},
    }
    if set(pins) != FILES:
        raise ValueError("Unexpected training whitelist")
    return {name: digest.lower() for name, digest in pins.items()}


def prepare_training(package, output):
    base = load_moderate(package)
    pins = training_pins(base)
    output.mkdir(parents=True, exist_ok=False)
    for name, digest in sorted(pins.items()):
        source = package / (name.replace("private/", "data/gamma09/", 1) if name.startswith("private/") else name)
        verify(source, digest)
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    write_json(output / MANIFEST, {
        "protocol": read_json(STAGE)["protocol"],
        "moderate_manifest_sha256": sha256(package / "manifest.json"),
        "files": pins,
    })


def validate_training(root, expected_manifest_sha=None):
    members = list(root.rglob("*"))
    if any(p.is_symlink() for p in members) or {
        p.relative_to(root).as_posix() for p in members if p.is_file()
    } != FILES | {MANIFEST}:
        raise ValueError("Training inputs differ from the allowlist")
    if expected_manifest_sha is not None:
        verify(root / MANIFEST, expected_manifest_sha)
    record = read_json(root / MANIFEST)
    if (record["protocol"] != read_json(STAGE)["protocol"] or
            record["moderate_manifest_sha256"] != history.MANIFEST_HASHES[history.MAIN_PATH] or
            set(record["files"]) != FILES):
        raise ValueError("Unexpected CC-Mix training manifest identity")
    for name, digest in record["files"].items():
        verify(root / name, digest)
    return record


def pack_training(root, output):
    validate_training(root)
    with output.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz", compresslevel=4) as archive:
        for name in sorted(FILES | {MANIFEST}):
            archive.add(root / name, arcname=name, recursive=False)


def extract_training(path, output, archive_sha, manifest_sha):
    verify(path, archive_sha)
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        expected = FILES | {MANIFEST}
        if len(members) != len(expected) or {m.name for m in members} != expected or any(
            not m.isfile() for m in members
        ):
            raise ValueError("Training archive has unexpected files or links")
        output.mkdir(parents=True, exist_ok=False)
        for member in members:
            target = output / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("xb") as stream:
                shutil.copyfileobj(source, stream)
    validate_training(output, manifest_sha)


def image_digests(images):
    return [hashlib.sha256(image.tobytes()).digest() for image in images]


def history_roles(local):
    a1a = history.private_roles(
        local, history.A1A_PATH, "strict_cle_v1_alpha05_gamma_pair_seed0_split0.npz", ("gamma00", "gamma09")
    )
    axis1 = history.private_roles(local, history.AXIS1_PATH, Path(SPLIT).name, ("gamma00", "gamma09"))
    peer = local / history.PEER_PATH
    verify(peer, history.PEER_HASH)
    with np.load(peer, allow_pickle=False) as data:
        return {**{f"phase_a1a_{k}": v for k, v in a1a.items()},
                **{f"axis1_{k}": v for k, v in axis1.items()},
                **{f"kaggle_{k}": data[f"{k}_ids"].ravel() for k in ("fit", "route", "eval")}}


def select_sources(labels, pool, settings):
    rng = np.random.default_rng(settings["selection_seed"])
    groups = [pool[labels[pool] == c] for c in range(10)]
    per_class = min(map(len, groups))
    if per_class < settings["minimum_per_class"]:
        raise ValueError("Internal Dev has inadequate class support")
    per_class = min(per_class, settings["max_per_class"])
    return np.sort(np.concatenate([rng.choice(group, per_class, replace=False) for group in groups]))


def prepare_dev(package, local, cifar10_root, output):
    config = read_json(STAGE)
    base = load_moderate(package)
    archive_sha = verify(cifar10_root / "cifar-10-python.tar.gz", config["cifar10_archive_sha256"])
    roles = history.private_roles(local, history.MAIN_PATH, Path(SPLIT).name, ("gamma00", "gamma05", "gamma09"))
    private = np.r_[roles["fit"], roles["audit"]]
    pool = np.setdiff1d(np.arange(history.TRAIN_SIZE), private)
    provenance = read_json(HERE / "gate1_dev_audit.json")
    if hashlib.sha256(pool.astype("<i8").tobytes()).hexdigest() != provenance["candidate_sorted_le_int64_sha256"]:
        raise ValueError("Candidate pool differs from the historical provenance audit")
    images, labels = _cifar10_train_from_tar(cifar10_root)
    if len(images) != history.TRAIN_SIZE:
        raise ValueError("Unexpected CIFAR-10 train source")
    verify(package / "public/cifar-100-python.tar.gz", base["public"]["sha256"])
    public_images = cifar100_train_images_from_tar(package / "public")
    hashed_pool = image_digests(images[pool])
    digests = set(hashed_pool)
    if (len(digests) != len(pool) or digests.intersection(image_digests(images[private])) or
            digests.intersection(image_digests(public_images))):
        raise ValueError("Exact content collision in current private/public sources; select fallback protocol")
    pew = read_json(package / "pew_standard/manifest.json")
    pew_sha = verify(package / "pew_standard/pew_standard.pt", pew["checkpoint_sha256"])
    if pew["data_manifest_sha256"].lower() != sha256(package / "manifest.json"):
        raise ValueError("PEW input manifest mismatch")
    known = history_roles(local)
    exposed = np.unique(np.concatenate(list(known.values())))
    if np.intersect1d(pool, exposed).size != provenance["confirmed_historical_overlap_union"]:
        raise ValueError("Historical source evidence changed")
    selected = select_sources(labels, pool, config["dev"])
    output.mkdir(parents=True, exist_ok=False)
    for name, array in (("candidate_source_ids", pool), ("dev_source_ids", selected), ("dev_labels", labels[selected])):
        np.save(output / f"{name}.npy", array, allow_pickle=False)
    write_json(output / "SOURCE_ROLES.json", {
        "namespace": "official CIFAR-10 train",
        "cifar10_archive_sha256": archive_sha,
        "current_private_roles": history.overlap(selected, roles),
        "ssa_oof_scope": "current fit only; rechecked separately in the checkpoint audit",
        "pew_checkpoint_sha256": pew_sha,
        "public_scope": "entire verified CIFAR-100 train archive checked for exact pixel overlap",
        "exact_pixel_collisions": 0,
        "near_duplicate_certification": False,
        "initialization": "frozen random seed-0 weights, no pretraining",
        "candidate_pool_history": history.overlap(pool, known),
        "dev_history": history.overlap(selected, known),
        "dev_confirmed_historical_overlap": int(np.intersect1d(selected, exposed).size),
        "dev_unverified_remainder": int(np.setdiff1d(selected, exposed).size),
        "historical_independent_dev_decision": provenance["decision"],
    })
    operators = base["operators"]
    op_id = {op: i for i, op in enumerate(operators)}
    clean = {"test_images": images[selected], "test_labels": labels[selected],
             "test_source_ids": np.arange(len(selected))}
    balanced = [make_test_arrays(images, labels, selected, base[key], op_id, fixed_severity=None)
                for key in ("seen_operators", "unseen_operators")]
    corrupted = {k: np.concatenate([part[k] for part in balanced]) for k in balanced[0]}
    grid = make_test_arrays(images, labels, selected, operators, op_id,
                            fixed_severity=config["dev"]["grid_severity"])
    write_arrays(output / "data/gamma09/test_clean", clean)
    write_arrays(output / "data/gamma09/test_balanced", corrupted)
    write_arrays(output / "evaluation/paired_dsa", grid)
    files = {p.relative_to(output).as_posix(): sha256(p) for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "manifest.json", {
        "protocol": config["protocol"], "mode": "historically_exposed_internal_dev",
        "stage_sha256": sha256(STAGE), "moderate_manifest_sha256": sha256(package / "manifest.json"),
        "operators": operators, "class_operator_map": base["class_operator_map"],
        "candidate_class_support": np.bincount(labels[pool], minlength=10).tolist(),
        "dev_class_support": np.bincount(labels[selected], minlength=10).tolist(),
        "dev_selection": config["dev"], "corruption_rng_seed": EVAL_SEED,
        "files": files,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    t = sub.add_parser("train")
    t.add_argument("--package", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--archive", type=Path, required=True)
    d = sub.add_parser("dev")
    for name in ("package", "local-runs", "cifar10-root", "output"):
        d.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "train":
        prepare_training(args.package, args.output)
        pack_training(args.output, args.archive)
    else:
        prepare_dev(args.package, args.local_runs, args.cifar10_root, args.output)


if __name__ == "__main__":
    main()
