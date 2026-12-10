"""Build bounded, zero-sum M1/M2 fit-only OOF biases and verify their identity."""
from pathlib import Path

import numpy as np


CONTRACT = Path(__file__).with_name("cross_client_phase2a_contract.json")
ARMS = ("m1", "m2")
CAP = 3.0
RMS_TOLERANCE = 1e-10
SAFE_CAP = np.nextafter(CAP, 0.0)


def rms(b):
    return float(np.sqrt(np.square(b).mean()))


def assert_bias(bias, active, labels, reference=None):
    n = len(labels)
    if (bias.shape != (n, 10) or active.shape != bias.shape or active.dtype != bool
            or bias.dtype != np.float64 or not np.isfinite(bias).all()
            or labels.ndim != 1 or labels.dtype.kind not in "iu" or not np.isin(labels, np.arange(10)).all()
            or (active.sum(1) < 2).any() or np.max(np.abs(bias)) > CAP):
        raise ValueError("Invalid bias, shape, precision, magnitude, or support")
    fallback = ~active[np.arange(n), labels]
    if np.any(bias[~active] != 0) or np.any(bias[fallback] != 0) or np.max(np.abs(bias.sum(1))) > 1e-10:
        raise ValueError("Bias lost strict support, CE fallback, or zero sum")
    if reference is not None and abs(rms(bias)-reference) > RMS_TOLERANCE:
        raise ValueError("RMS differs from the fixed archived A2 target")


def center_supported(raw, active, labels):
    if (raw.shape != active.shape or raw.shape != (len(labels), 10) or raw.dtype != np.float64
            or active.dtype != bool or not np.isfinite(raw).all()
            or not np.isin(labels, np.arange(10)).all() or (active.sum(1) < 2).any()):
        raise ValueError("Invalid raw OOF node scores")
    kept = np.where(active, raw, 0.)
    mean = kept.sum(1, keepdims=True) / active.sum(1, keepdims=True)
    centered = np.where(active, kept-mean, 0.)
    centered[~active[np.arange(len(labels)), labels]] = 0.
    return centered


def apply_scale(centered, scale):
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("Expected a finite nonnegative bias scale")
    largest = np.abs(centered).max(1)
    cap = np.divide(SAFE_CAP, largest, out=np.full(len(largest), np.inf), where=largest > 0)
    return centered * np.minimum(scale, cap)[:, None]


def match_rms(centered, target):
    """Solve a monotone scalar equation on fit bias energies, without model or Dev scores."""
    if not np.isfinite(target) or target <= 0:
        raise ValueError("Expected a nonzero finite A2 RMS")
    largest = np.abs(centered).max(1)
    if not np.any(largest > 0):
        raise ValueError("RMS infeasible: all rows are zero")
    upper = SAFE_CAP / largest[largest > 0].min()
    feasible = rms(apply_scale(centered, upper))
    if feasible <= target:
        raise ValueError(f"RMS infeasible at fixed cap: maximum {feasible:.9g}, target {target:.9g}")
    low = 0.
    for _ in range(80):
        mid = (low+upper)/2
        if rms(apply_scale(centered, mid)) < target:
            low = mid
        else:
            upper = mid
    scale = (low+upper)/2
    return apply_scale(centered, scale), scale, feasible


def verify_cache(cache, *, arm, client, sample_ids, source_ids, labels, contract_sha,
                 input_fingerprints_sha):
    expected_sample_ids = np.asarray(sample_ids)
    n = len(expected_sample_ids)
    for field, value in (("arm", arm), ("client_id", client), ("contract_sha256", contract_sha),
                         ("input_fingerprints_sha256", input_fingerprints_sha)):
        if cache[field].ndim != 0 or cache[field].item() != value:
            raise ValueError(f"Wrong bias cache {field}")
    for field, value in (("sample_ids", expected_sample_ids), ("source_ids", source_ids), ("labels", labels)):
        actual = cache[field]
        if actual.dtype.kind not in "iu" or not np.array_equal(actual, value):
            raise ValueError(f"Bias cache differs in {field}")
    if (n == 0 or not np.all(np.diff(expected_sample_ids.astype(np.int64)) > 0)
            or cache["fold"].shape != (n,) or cache["fold"].dtype.kind not in "iu"
            or not np.array_equal(np.unique(cache["fold"]), np.arange(5))):
        raise ValueError("Malformed fit row order or outer-fold identity")
    for f in range(5):
        mask = cache["active"][cache["fold"] == f]
        if not np.all(mask == mask[0]):
            raise ValueError("Per-row support differs within the same client and fold")
    assert_bias(cache["bias"], cache["active"], cache["labels"], float(cache["target_rms"]))
