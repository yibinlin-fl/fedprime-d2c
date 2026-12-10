"""Verify local frozen inputs and build the Phase 2B bias sidecar without training."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

from scripts.openi_tf_saci_phase2b_entry import (
    BIAS_ARCHIVE, PROTO, ROOT, SOURCE_LOCK, TRAIN_ARCHIVE, check_sources, sha, verify, write,
)


TRAIN_HASH = "226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351"
BASE = "28ef53b"


def source_files():
    roots = ("fedprime", "RAHFL-master", "PRIME-augmentations-main", "experiments/tf_saci", "scripts")
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", BASE, "--", *roots], cwd=ROOT, text=True).splitlines()
    paths = {path for path in paths if path.endswith((".py", ".json"))}
    paths.update({PROTO, "scripts/openi_tf_saci_phase2b_entry.py"})
    return {
        path: hashlib.sha256((ROOT / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for path in sorted(paths)
    }


def preflight(workspace, output):
    import torch
    from .cross_client_phase2a_train import prepare_experiment
    from .pilot_train import tensor_hash

    train = workspace / "local_runs/tf_saci_gate1_pilot_20261125"
    cache = workspace / "local_runs/tf_saci_cross_client_phase2a_20261210/full_acceptance_20261210"
    frozen = json.loads((ROOT / PROTO).read_bytes())["frozen"]
    verify(train / TRAIN_ARCHIVE, TRAIN_HASH)
    receipt_path = cache / "PHASE2A_CACHE_RECEIPT.json"
    verify(receipt_path, frozen["cache_receipt_sha256"])
    verify(cache / "PHASE2A_INPUT_FINGERPRINTS.json", frozen["input_fingerprints_sha256"])
    receipt = json.loads(receipt_path.read_bytes())
    records = {}
    for arm in ("m1", "m2"):
        exp = prepare_experiment(train / "training_input", cache, frozen["cache_receipt_sha256"],
                                 arm, output / arm, "cpu")
        data = exp.isolated_training
        loaders, _, _ = data.loaders(exp.config)
        first = []
        for loader in loaders:
            torch.manual_seed(0)
            images, labels, identity = next(iter(loader))
            first.append({"image_label_sha256": tensor_hash(images, labels),
                          "fit_rows": identity[0].tolist(), "sources": identity[1].tolist()})
        records[arm] = first
    if records["m1"] != records["m2"]:
        raise ValueError("Private input replay differs across arms")

    sources = {"baseline": BASE, "train_archive_sha256": TRAIN_HASH, "files": source_files()}
    check_sources(sources, ROOT)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / SOURCE_LOCK
    write(lock, sources)
    sidecar = output / BIAS_ARCHIVE
    assets = {name: cache / name for name in receipt["caches"]}
    assets.update({path.name: path for path in (receipt_path, cache / "PHASE2A_INPUT_FINGERPRINTS.json", lock)})
    with sidecar.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as archive:
            for name, path in sorted(assets.items()):
                contents = path.read_bytes()
                entry = tarfile.TarInfo(name)
                entry.mode = 0o644
                entry.size = len(contents)
                archive.addfile(entry, io.BytesIO(contents))
    record = {
        "status": "LOCAL_INPUTS_AND_FIRST_PRIVATE_BATCH_PASS",
        "train_archive": str(train / TRAIN_ARCHIVE),
        "train_archive_size": (train / TRAIN_ARCHIVE).stat().st_size,
        "train_archive_sha256": TRAIN_HASH,
        "bias_archive": str(sidecar),
        "bias_archive_size": sidecar.stat().st_size,
        "bias_archive_sha256": sha(sidecar),
        "source_lock_sha256": sha(lock),
        "source_files": len(sources["files"]),
        "bias_caches": receipt["caches"],
        "first_private_batches": records["m1"],
        "formal_training_executed": False,
    }
    write(output / "PHASE2B_PREFLIGHT.json", record)
    print(json.dumps({k: record[k] for k in ("status", "bias_archive_size", "bias_archive_sha256", "source_lock_sha256", "source_files")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    preflight(args.workspace.resolve(), args.output.resolve())
