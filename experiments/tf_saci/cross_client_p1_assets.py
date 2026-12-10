"""Restore the frozen fit-only descriptor assets and verify historical SSA before P1."""
from pathlib import Path
from time import perf_counter
import hashlib
import json
import pickle
import platform
import tarfile

import numpy as np
import scipy
import PIL
from threadpoolctl import threadpool_limits

from fedprime.data.corruptions import apply_corruption
from .ssa import descriptors, fit_oof


FIT_SHA = "decd0ce68878e7ba9cdce01a0e1dcd05675920f4beeff57806406cad01fa0f4d"
DATA_SHA = "0572de3842ad3101c270fd08a0adf2237ce54baf7b2f9e499b71f398e4bf14fe"
REPLICATION_SHA = "dedbd831aca480d0865257a5f4c9493a1b229be2c8673277908e366eec0a4415"
GAMMAS = ("gamma00", "gamma09")
PROTOCOL = Path(__file__).with_name("cross_client_p1_protocol.json")


def sha(path, expected=None):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected is not None and digest != expected.lower():
        raise ValueError(f"Fingerprint changed: {path}")
    return digest


def read(path, expected=None):
    if expected is not None:
        sha(path, expected)
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def training_rows(archive, ids):
    """Decode named CIFAR training batches and retain only the selected fit rows."""
    images = np.empty((len(ids), 3, 32, 32), dtype=np.uint8)
    labels = np.empty(len(ids), dtype=np.int64)
    filled = np.zeros(len(ids), bool)
    names = {f"cifar-10-batches-py/data_batch_{i}": (i-1)*10000 for i in range(1, 6)}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.name not in names:
                continue
            start = names[member.name]
            selected = (start <= ids) & (ids < start+10000)
            if selected.any():
                with tar.extractfile(member) as stream:
                    batch = pickle.load(stream, encoding="latin1")
                source = ids[selected] - start
                images[selected] = batch["data"][source].reshape(-1, 3, 32, 32)
                labels[selected] = np.asarray(batch["labels"])[source]
                filled[selected] = True
                del batch
            if filled.all():
                break
    if not filled.all():
        raise ValueError("Missing fit source image")
    return images.transpose(0, 2, 3, 1), labels


def frozen_fit_images(images, rows, client, gamma, labels, inventory, manifest):
    """Replay the original per-local-row RNG for fit rows only."""
    generated = np.empty(images.shape, dtype=np.uint8)
    operator = np.asarray(inventory["fit_operator_id"], dtype=np.int64)
    severity = np.asarray(inventory["fit_severity"], dtype=np.int64)
    seen = manifest["seen_operators"]
    by_class = manifest["binding_map"][str(client)]
    ids = manifest["operator_ids"]
    for i, (local_row, label) in enumerate(zip(rows.tolist(), labels.tolist(), strict=True)):
        def rng(stream):
            return np.random.default_rng(np.random.SeedSequence([0, client, local_row, stream]))
        if rng(10).random() >= 0.5:
            assert severity[i] == 0 and operator[i] == 255
            generated[i] = images[i]
            continue
        p = np.full(len(seen), (1-gamma)/len(seen), dtype=np.float64)
        p[seen.index(by_class[str(label)])] += gamma
        name = str(rng(11).choice(seen, p=p/p.sum()))
        level = int(rng(12).integers(1,6))
        assert operator[i] == ids[name] and severity[i] == level
        generated[i] = apply_corruption(images[i], name, level, rng(13))
    return generated, operator, severity


def replay(workspace, out, partition):
    start = perf_counter()
    local = workspace / "local_runs"
    old = local / "tf_saci_gate0_verified_20261123"
    replication = local / "tf_saci_stage4a_r_20261207"
    fit = read(old / "FIT_MANIFEST.json", FIT_SHA)
    source = read(replication / "DATA_MANIFEST.json", DATA_SHA)
    historical = read(replication / "OOF_REPLICATION.json", REPLICATION_SHA)
    archive = workspace / historical["config"]["cifar10_train_archive"]
    archive_sha = sha(archive, source["source_archive_sha256"])
    frozen = local / "cle_v2_moderate_alpha10_rho05/cle_hfl_v2_moderate_alpha10_rho05_map2_seed0_split0"
    cfg = fit["config"]["probe"]
    probe_config = {k:v for k,v in historical["config"]["probe"].items() if k!="feature"}
    assert cfg == probe_config and historical["config"]["augmentation"]["generation_seed"] == 0
    assert historical["config"]["augmentation"]["corruption_rate"] == 0.5
    records = {}
    for seed in (partition,):
        seed_records = {}
        used = []
        for client in range(4):
            inventory = source["fit_inventory"][str(seed)][str(client)]
            fixed = inventory["gamma00"]
            rows = np.asarray(fixed["fit_rows"], dtype=np.int64)
            sources = np.asarray([fixed["client_source_ids"][i] for i in rows], dtype=np.int64)
            assert np.all(np.diff(rows)>0) and len(np.unique(sources))==len(sources)
            used.extend(sources.tolist())
            images, labels = training_rows(archive, sources)
            np.testing.assert_array_equal(labels, fixed["fit_labels"])
            client_records = {}
            for g, gamma in enumerate(GAMMAS):
                condition = inventory[gamma]
                assert condition["fit_rows"] == fixed["fit_rows"] and condition["fit_fold"] == fixed["fit_fold"]
                assert condition["fit_labels"] == fixed["fit_labels"]
                assert condition["fit_severity"] == fixed["fit_severity"]
                if seed == 0:
                    rec = fit["records"][f"{gamma}_client{client}"]["scores"]["phi_tex"]
                    original = old / rec["file"]
                    original_sha = sha(original, rec["sha256"])
                else:
                    filename = f"seed1_{gamma}_client{client}_phi_tex.npz"
                    original = replication / filename
                    original_sha = sha(original, historical["new_oof_cache_sha256"][filename])
                with np.load(original, allow_pickle=False) as cache:
                    np.testing.assert_array_equal(cache["sample_ids"], rows)
                    np.testing.assert_array_equal(cache["source_ids"], sources)
                    np.testing.assert_array_equal(cache["labels"], labels)
                    np.testing.assert_array_equal(cache["fold"], fixed["fit_fold"])
                    generated, op, sev = frozen_fit_images(images, rows, client, 0.9*g, labels, condition, source)
                    fit_pixels_changed = None
                    if seed == 0:
                        # Select only the allowlisted fit rows; do not hash or materialize the full array.
                        frozen_images = np.load(frozen/f"data/{gamma}/client_{client}/train_images.npy",
                                                mmap_mode="r",allow_pickle=False)[rows]
                        fit_pixels_changed = int(np.any(generated!=frozen_images,axis=(1,2,3)).sum())
                        generated = frozen_images
                    fit_pixel_sha = hashlib.sha256(generated.tobytes(order="C")).hexdigest()
                    x = descriptors(generated)["phi_tex"]
                    del generated
                    res = fit_oof(x, labels, rows, sources, **cfg)
                    for name in ("sample_ids","fold","active","prediction","prior_prediction"):
                        np.testing.assert_array_equal(getattr(res,name),cache[name])
                    errors = {name:float(np.max(np.abs(getattr(res,name)-cache[name]))) for name in ("raw","bias")}
                    if max(errors.values()) > 1e-7:
                        raise ValueError(f"Historical OOF did not reproduce {seed}/{client}/{gamma}: {errors}")
                    raw_ba = np.mean([np.mean(res.prediction[labels==k]==k) for k in np.unique(labels)])
                    expected_ba = historical["partition_seed_results"][str(seed)][str(client)][gamma]["aggregate"]["raw_balanced_accuracy"]
                    np.testing.assert_allclose(raw_ba, expected_ba, atol=1e-14, rtol=0)
                destination = out / f"s{seed}_c{client}_{gamma}.npz"
                with destination.open("xb") as stream:
                    np.savez_compressed(stream, features=x, labels=labels, fold=res.fold, sources=sources,
                                        rows=rows, operator=op, severity=sev)
                client_records[gamma] = {"cache_keys":list(vars(res))+["labels","source_ids"],
                    "original_cache":str(original),"original_sha256":original_sha,
                    "fit_pixels_sha256":fit_pixel_sha,"generator_vs_historical_fit_changed_rows":fit_pixels_changed,
                    "replayed_max_abs_error":errors,"oof_predictions_exact":True,
                    "raw_balanced_accuracy":float(raw_ba),"rows":len(x),
                    "rebuilt_file":destination.name,"rebuilt_sha256":sha(destination)}
                print(f"B0 replay seed {seed} C{client} {gamma}: {len(x)} fit rows; error {errors}",flush=True)
            del images
            seed_records[str(client)] = client_records
        assert len(set(used)) == len(used)
        records[str(seed)] = seed_records
    proof = {"status":"HISTORICAL_OOF_REPRODUCED","replay_seconds":perf_counter()-start,
             "partitions":[partition],
             "environment":{"python":platform.python_version(),"numpy":np.__version__,
                            "scipy":scipy.__version__,"pillow":PIL.__version__,"threads":1},
             "frozen_protocol_sha256":sha(PROTOCOL),"fit_manifest_sha256":FIT_SHA,
             "data_manifest_sha256":DATA_SHA,"historical_replication_sha256":REPLICATION_SHA,
             "source_archive_sha256":archive_sha,"source_archive":str(archive),
             "source_access":"CIFAR-10 data_batch_1 through data_batch_5; retained only manifest fit source IDs",
             "descriptor_and_probe_source_sha256":sha(Path(__file__).with_name("ssa.py")),
             "generator_source_sha256":sha(Path(__file__).resolve().parents[2]/"scripts/prepare_cle_v2_factorial_data.py"),
             "corruptions_source_sha256":sha(Path(__file__).resolve().parents[2]/"fedprime/data/corruptions.py"),
             "replay_source_sha256":sha(Path(__file__)),"groups":records}
    write(out/f"INPUT_FINGERPRINTS_SEED{partition}.json", proof)
    return proof


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition", type=int, choices=(0,1), required=True)
    a = parser.parse_args()
    with threadpool_limits(limits=1):
        replay(a.workspace, a.output, a.partition)
