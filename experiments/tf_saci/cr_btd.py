"""CR-BTD only: derive weights from immutable M2 fields, never the diagnostic tags."""
import hashlib
import json
from pathlib import Path

import numpy as np

SPEC = Path(__file__).with_name("cr_btd_s1.json")
ARM = "cr_btd_s1"
PREFIX = "cle_cr_btd_s1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(a, dtype):
    return hashlib.sha256(np.asarray(a, dtype=dtype).tobytes()).hexdigest()


def build(client, table, active, fold):
    y, src = table["labels"], table["source_ids"]
    ids, b = table["sample_ids"], table["bias"]
    n = len(y)
    require(b.dtype == np.float64 and len(np.unique(src)) == n and
            (np.diff(ids.astype(np.int64)) > 0).all(), "M2 fit identity or precision")
    for f in range(5):
        counts = np.bincount(y[fold != f], minlength=10)
        require(np.any(fold == f) and np.all(active[fold == f] == (counts >= 20)), "support")
    valid = active[np.arange(n), y]
    q = np.zeros(n, np.uint8)
    w = np.ones(n, np.float64)
    ties = np.array([hashlib.sha256(f"{client}:{i}".encode("ascii")).hexdigest() for i in src])
    for label in np.unique(y[valid]):
        rows = np.flatnonzero(valid & (y == label))
        rank = rows[np.lexsort((ties[rows], b[rows, label]))]
        q[rank] = 1 + (4*np.arange(len(rank)) + 2)//len(rank)
        raw = np.where(q[rank] == 4, 0.5, 1.)
        w[rank] = raw / raw.mean()
        require(abs(w[rank].mean()-1) < 1e-14, "client-class mean")
    require(np.all(w[~valid] == 1) and not np.any(b[~valid]) and
            np.array_equal(q > 0, valid) and np.isfinite(w).all() and (w > 0).all(), "CE fallback")
    pins = dict(rows=n, identity=digest(np.stack([ids, src, y, fold], 1), "<i8"),
                quartile_sha256=digest(q, "u1"), w64_sha256=digest(w, "<f8"),
                w32_sha256=digest(w, "<f4"), counts_0_to_4=np.bincount(q, minlength=5).tolist())
    return w, q, pins


def exposure(table, positions):
    p = np.asarray(positions).reshape(40, 64, 64)
    w = table["weights"][p].astype("<f4")
    q = table["quartile"][p]
    return dict(rows_sha256=digest(table["sample_ids"][p], "<i8"),
                applied_fp32_sha256=digest(w, "<f4"), counts_0_to_4=np.bincount(q.ravel(), minlength=5).tolist())


def policy():
    return json.loads(SPEC.read_bytes())


def core_cost(steps):
    """Inherited MAC ledger. Public student work varies with teacher eligibility."""
    budget = policy()["cost"]
    parts = dict.fromkeys(("private_f", "private_b", "public_f", "public_b", "routing_f"), 0)
    for s, audit, count in zip(budget["shapes"], budget["audit"], steps, strict=True):
        require(0 <= count <= 160 and count % 4 == 0, "public step count")
        parts["private_f"] += 163840*s["full"]
        parts["private_b"] += 163840*s["logits_grad"]
        parts["public_f"] += 40*8*128*s["full"]
        parts["public_b"] += count*128*s["logits_grad"]
        parts["routing_f"] += 40*audit*s["full"]
    return {k: 2*v for k, v in parts.items()}
