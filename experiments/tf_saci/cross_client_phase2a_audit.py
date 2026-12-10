"""Validate the Phase 2A graph projection on pinned Seed 0 gamma09 fit features."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter
import hashlib
import json
import platform

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from . import cross_client_p1_models as p1_models
from . import cross_client_phase2a as projection
from .cross_client_phase2a import FitClient, class_graph, edge_differences, fit_outer_fold, validate_partition


P1_FINGERPRINTS = "3fcfcada024cb18454ee13ce6c6f4ed86539263e324fe85009327a2bfd5bd9d2"
P1_RESULTS = "d7172995bdcb80d1e5fd48c44dd08545ce1bbf64727df899ddf4f1c770307b2a"
FIT_KEYS = ("features", "labels", "fold", "sources", "rows")
TOLERANCE = 1e-10


def sha(path: Path, expected: str | None = None) -> str:
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
        digest = h.hexdigest()
    if expected is not None and expected != digest:
        raise ValueError(f"Fingerprint changed: {path}")
    return digest


def load_fit(p1: Path):
    manifest = p1 / "INPUT_FINGERPRINTS.json"
    sha(manifest, P1_FINGERPRINTS)
    sha(p1 / "CROSS_CLIENT_P1_RESULTS.json", P1_RESULTS)
    receipt = json.loads(manifest.read_bytes())
    replay = receipt["replays"][0]
    if replay["status"] != "HISTORICAL_OOF_REPRODUCED" or replay["partitions"] != [0]:
        raise ValueError("Missing exact historical Seed 0 SSA replay")
    clients, row_ids, records = [], [], {}
    for c in range(4):
        pin = replay["groups"]["0"][str(c)]["gamma09"]
        feature_cache = p1 / pin["rebuilt_file"]
        oof_cache = Path(pin["original_cache"])
        sha(feature_cache, pin["rebuilt_sha256"])
        sha(oof_cache, pin["original_sha256"])
        with np.load(feature_cache, allow_pickle=False) as cache:
            x, labels, fold, sources, rows = (cache[key] for key in FIT_KEYS)
        with np.load(oof_cache, allow_pickle=False) as cache:
            for x_check, key in zip((labels, fold, sources, rows),
                                    ("labels", "fold", "source_ids", "sample_ids"), strict=True):
                np.testing.assert_array_equal(x_check, cache[key])
        if rows.dtype.kind not in "iu" or (rows < 0).any() or not np.all(np.diff(rows.astype(np.int64)) > 0):
            raise ValueError(f"C{c} fit row IDs are not strict and ordered")
        clients.append(FitClient(x, labels, fold, sources))
        row_ids.append(rows)
        records[str(c)] = {"fit_features": str(feature_cache), "fit_features_sha256": pin["rebuilt_sha256"],
                           "original_oof": str(oof_cache), "original_oof_sha256": pin["original_sha256"],
                           "fit_and_identifiers": len(rows)}
    clients = tuple(clients)
    validate_partition(clients)
    return clients, row_ids, records


def max_abs(x):
    return float(np.max(np.abs(x)))


def prepare_counts(clients):
    expected = {}
    for f in range(5):
        counts = np.stack([np.bincount(c.labels[c.folds != f], minlength=10) for c in clients])
        expected[f] = counts
        for k in range(4):
            class_graph(counts, k)
    return expected


def audit(p1: Path, out: Path):
    start = perf_counter()
    clients, row_ids, input_pins = load_fit(p1)
    expected_counts = prepare_counts(clients)
    out.mkdir(parents=True, exist_ok=False)
    run = {}
    seen = [np.zeros(len(c.labels), dtype=np.int8) for c in clients]
    for f in range(5):
        fitted = fit_outer_fold(clients, f)
        np.testing.assert_array_equal(fitted.train_counts, expected_counts[f])
        by_client = {}
        for k, c in enumerate(clients):
            graph = fitted.graphs[k]
            held = c.folds == f
            x = c.features[held]
            seen[k][held] += 1
            margins, scores = fitted.score(k, x)
            B = graph.incidence
            augmented = np.vstack((B, np.ones(len(graph.nodes))))
            unconstrained = np.linalg.lstsq(augmented, np.vstack((margins.T, np.zeros(len(x)))), rcond=None)[0].T
            residual = scores @ B.T - margins
            subset = x[:32]
            logits = tuple(m.evidence(subset) for m in fitted.models)
            shift = np.linspace(-2., 3., len(subset))[:, None]
            shifted = tuple(z + shift * (d+1) for d, z in enumerate(logits))
            errors = {
                "max_abs_zero_sum": max_abs(scores.sum(axis=1)),
                "max_abs_normal_equation_residual": max_abs(residual @ B),
                "max_abs_independent_lstsq_difference": max_abs(scores - unconstrained),
                "max_abs_per_sample_per_model_shift_difference": max_abs(
                    edge_differences(graph, logits) - edge_differences(graph, shifted)),
            }
            if max(errors.values()) > TOLERANCE:
                raise ValueError(f"Numerical acceptance failed at C{k}, fold {f}: {errors}")
            counts = Counter(map(len, graph.peers))
            dest = out / f"c{k}_fold{f}_raw_projection.npz"
            with dest.open("xb") as stream:
                np.savez_compressed(stream, heldout_rows=row_ids[k][held], source_ids=c.sources[held],
                                    node_ids=graph.nodes, ordered_edges=graph.edges,
                                    edge_margins=margins, node_scores=scores)
            by_client[str(k)] = {
                "nodes": graph.nodes.tolist(), "ordered_edges": graph.edges, "peers_per_edge": graph.peers,
                "edges_by_peer_count": {str(n): count for n, count in sorted(counts.items())},
                "missing_direct_edges": len(graph.nodes) * (len(graph.nodes)-1)//2 - len(graph.edges),
                "incidence_rank": int(np.linalg.matrix_rank(B)), "heldout_rows": int(held.sum()),
                "heldout_true_label_supported_rows": int(np.isin(c.labels[held], graph.nodes).sum()),
                "mean_unexplained_edge_residual_l2": float(np.linalg.norm(residual, axis=1).mean()),
                "raw_projection": dest.name, "raw_projection_sha256": sha(dest), **errors,
            }
        run[str(f)] = {"training_counts_by_client_class": fitted.train_counts.tolist(),
                       "clients": by_client}
        print(f"Fold {f}: four connected graphs, independent least-squares and held-out checks passed", flush=True)
    for a in seen:
        np.testing.assert_array_equal(a, np.ones_like(a))
    record = {
        "status": "RAW_PROJECTION_ACCEPTED",
        "scope": "Phase 2A instructions through 4.5; Seed 0 gamma09 fit only",
        "artifact_role": "Raw engineering output on reliable graph nodes; not a production M1/M2 cache",
        "numeric_abs_tolerance": TOLERANCE,
        "p1_input_fingerprints_sha256": P1_FINGERPRINTS,
        "p1_results_sha256": P1_RESULTS,
        "assets": input_pins,
        "features_npz_fields_read": FIT_KEYS,
        "code_sha256": {Path(m.__file__).name: sha(Path(m.__file__)) for m in (p1_models, projection)},
        "audit_entry_sha256": sha(Path(__file__)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "linear_algebra_threads": 1},
        "folds": run, "elapsed_seconds": perf_counter()-start,
    }
    with (out / "PHASE2A_RAW_PROJECTION_ACCEPTANCE.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p1-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        audit(args.p1_output, args.output)
