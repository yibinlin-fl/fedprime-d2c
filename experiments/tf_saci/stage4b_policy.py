"""Frozen fit-only coefficient calculation for A8 and its A9 control."""

import hashlib
import math

import numpy as np
from scipy.special import logsumexp

from .cc_mix_train import training_config
from .gate0 import HERE, REPO, SPLIT, read_json, verify
from .pilot_data import load_aligned_cache
from .ssa_mixstyle_data import CACHE_FIELDS, PROTOCOL, check_training
from .ssa_mixstyle_train import source_hashes as stage3_sources


FREEZE = HERE / "STAGE4B_FREEZE.json"
ARMS = ("static_prop", "mean_match")
FORMULA = {"scale": 2.5, "minimum": 0.25, "maximum": 1.25, "epsilon": 1e-12, "fallback": 0.5}


def text_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def freeze():
    settings = read_json(FREEZE)
    verify(PROTOCOL, settings["stage3_protocol_sha256"])
    if settings["formula"] != FORMULA or tuple(settings["arms"]) != ARMS:
        raise ValueError("Stage 4B arm or formula drift")
    return settings


def source_hashes():
    names = ("stage4b_policy.py", "stage4b_train.py", "STAGE4B_FREEZE.json",
             "gate1_pilot.json", "cc_mix_stage1.json", "ssa_mixstyle_stage3.json")
    paths = [f"experiments/tf_saci/{name}" for name in names]
    paths += ["scripts/openi_tf_saci_stage4b_entry.py", "fedprime/data/strict_fit_audit.py",
              "fedprime/data/loaders.py", "fedprime/models/factory.py", "requirements.txt"]
    return {**stage3_sources(), **{name: text_hash(REPO / name) for name in paths}}


def strength(prior_nll, fitted_nll):
    """Return the local coefficient and diagnostic status, independent of other clients."""
    if not math.isfinite(prior_nll) or not math.isfinite(fitted_nll):
        return FORMULA["fallback"], None, "nonfinite_nll"
    if prior_nll <= FORMULA["epsilon"]:
        return FORMULA["fallback"], None, "prior_nll_too_small"
    score = (prior_nll - fitted_nll) / (prior_nll + FORMULA["epsilon"])
    if not math.isfinite(score):
        return FORMULA["fallback"], None, "nonfinite_score"
    coefficient = min(FORMULA["maximum"], max(FORMULA["minimum"], FORMULA["scale"] * score))
    return coefficient, score, None


def oof_statistics(cache):
    """Calculate the full mixed-fit NLLs from held scores and training-fold priors."""
    y, folds, active, raw = (cache[k] for k in ("labels", "fold", "active", "raw"))
    if (raw.shape != (len(y), 10) or active.shape != raw.shape or active.dtype.kind != "b"
        or folds.shape != y.shape or set(np.unique(folds)) != set(range(5))):
        raise ValueError("Unexpected OOF score or fold layout")
    prior_nll = np.empty(len(y))
    fitted_nll = np.empty(len(y))
    for fold in range(5):
        held = folds == fold
        counts = np.bincount(y[~held], minlength=10)
        present = counts > 0
        if not np.all(active[held] == present) or not np.all(present[y[held]]):
            raise ValueError("Held-out classes differ from training-fold support")
        prior = np.full(10, -np.inf)
        prior[present] = np.log(counts[present] / counts.sum())
        scores = np.where(present, raw[held], -np.inf) + prior
        prior_nll[held] = -prior[y[held]]
        fitted_nll[held] = logsumexp(scores, axis=1) - scores[np.arange(held.sum()), y[held]]
    return float(prior_nll.mean()), float(fitted_nll.mean())


def centered_bias_norms(bias):
    values = bias.astype(np.float64)
    return np.linalg.norm(values - values.mean(axis=1, keepdims=True), axis=1)


def mean_match(coefficients, exposures):
    if len(coefficients) != len(exposures) or not all(w > 0 for w in exposures) or not exposures:
        raise ValueError("Mean matching requires one positive exposure per client")
    return sum(w * value for value, w in zip(coefficients, exposures, strict=True)) / sum(exposures)


def inspect_fit(root):
    """Fail on invalid immutable PoE assets; compute independent local scalar proposals."""
    manifest = check_training(root)
    records, caches = [], {}
    with np.load(root / SPLIT, allow_pickle=False) as splits:
        for client in range(4):
            path = root / f"cache/client_{client}.npz"
            labels = np.load(root / "private" / f"client_{client}" / "train_labels.npy", allow_pickle=False)
            sources = np.load(root / "private" / f"client_{client}" / "train_source_indices.npy", allow_pickle=False)
            fit, audit = splits[f"client_{client}_fit"], splits[f"client_{client}_audit"]
            ids, bias = load_aligned_cache(path, fit, sources, labels)
            if np.intersect1d(sources[fit], sources[audit]).size:
                raise ValueError("A fit source also appears in the routing audit")
            with np.load(path, allow_pickle=False) as cache:
                if set(cache.files) != CACHE_FIELDS:
                    raise ValueError("Invalid immutable PoE cache field whitelist")
                try:
                    prior, nll = oof_statistics(cache)
                except ValueError as exc:
                    coefficient, score, reason = FORMULA["fallback"], None, str(exc)
                    prior = nll = None
                else:
                    coefficient, score, reason = strength(prior, nll)
            norms = centered_bias_norms(bias)
            records.append({
                "prior_nll": prior if prior is not None and math.isfinite(prior) else None,
                "fitted_nll": nll if nll is not None and math.isfinite(nll) else None,
                "normalized_nll_gain": score, "lambda": coefficient, "fallback": reason,
                "fit": len(ids), "audit": len(audit), "centered_bias_l2_mean": float(norms.mean()),
                "cache_sha256": manifest["files"][f"cache/client_{client}.npz"],
            })
            caches[client] = (ids, bias, sources, labels)
    return records, caches


def exposure_budget(root, records):
    cfg = training_config(root, root / "planned", "full", "cuda")["train"]
    batches, batch_size = cfg["max_local_batches"], cfg["batch_size"]
    # The original loader uses drop_last=True and one local epoch.
    return [cfg["rounds"] * cfg["local_epochs"] * min(batches, row["fit"] // batch_size) * batch_size
            for row in records]


def verified_coefficients(root, settings):
    rows, caches = inspect_fit(root)
    fallbacks = {c: row["fallback"] for c, row in enumerate(rows) if row["fallback"] is not None}
    if fallbacks:
        raise ValueError(f"Stage 4B requires review of actual fallback(s) before training: {fallbacks}")
    exposures = exposure_budget(root, rows)
    if exposures != settings["planned_exposures"]:
        raise ValueError("Planned private exposure differs from pre-freeze")
    for row, expected in zip(rows, settings["fit_statistics"], strict=True):
        if any(not math.isclose(row[key], value, abs_tol=2e-12, rel_tol=0) for key, value in expected.items()):
            raise ValueError("Fit statistics differ from the preregistered input")
    coefficients = [row["lambda"] for row in rows]
    uniform = mean_match(coefficients, exposures)
    if not np.allclose(coefficients, settings["static_lambda"], atol=2e-12, rtol=0) or not math.isclose(
        uniform, settings["mean_lambda"], abs_tol=2e-12, rel_tol=0
    ):
        raise ValueError("Preregistered Stage 4B coefficients did not reproduce")
    # Use preregistered full precision across environments once independently verified.
    return rows, caches, {ARMS[0]: settings["static_lambda"], ARMS[1]: [settings["mean_lambda"]] * 4}
