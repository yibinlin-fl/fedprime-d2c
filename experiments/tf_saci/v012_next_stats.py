"""Candidate analysis, no model run. Uses the V1 estimators only after independent receipt acceptance."""
import hashlib

import numpy as np

from .v012_next import ARMS, JTT, M2, policy, require


def validate_draws(weights):
    expected = policy(JTT)["evaluation"]["matrix_hash_u16_le"]
    require(weights.shape == (2000,1000) and weights.dtype == np.uint16
            and hashlib.sha256(weights.astype("<u2").tobytes()).hexdigest() == expected,
            "not the Phase 3A shared draws")
    return expected


def difference_in_differences(records):
    """Each record carries a scalar and ordered draws from the same admitted V1 scorer."""
    names = ("m0","m2",ARMS[0],M2)
    ev = policy(JTT)["evaluation"]
    values = []
    for name in names:
        row = records[name]
        require(row["arm"] == name and row["gamma"] == (0.9 if name in names[:2] else 0)
                and row["source_ids"] == ev["source_ids"] and row["row_order"] == ev["row_order"]
                and row["manifest"] == ev["manifest_sha256"] and row["round"] == 40,
                "incompatible arm, endpoint or Dev order")
        validate_draws(row["weights"])
        z = np.asarray(row["dsa_draws"],dtype=np.float64)
        require(z.shape == (2000,) and np.isfinite(z).all() and np.isfinite(row["dsa"]), "DSA")
        values.append(np.r_[row["dsa"],z])
    hist, zero = values[0]-values[1], values[2]-values[3]
    diff = hist-zero
    def interval(v):
        return np.quantile(v[1:], [.025, .975])

    return dict(g09=hist[0], g0=zero[0], estimate=diff[0], draws=diff[1:],
                ci95=interval(diff), valid=len(diff)-1,
                g0_ci95=interval(zero), g09_ci95=interval(hist),
                g0_draws=zero[1:], g09_draws=hist[1:],
                absolute={name: dict(dsa=v[0], ci95=interval(v))
                          for name, v in zip(names, values, strict=True)})


def score_accepted(root, name, receipt, y, operators, binding, weights, guard):
    """Caller first verifies endpoints, runtime, source and row pins. No acceptance bypass."""
    from scripts import analyze_cle_dsa_transitions as tr
    from .external_s1_stats import extra
    from .stage5a_dev_metrics import active_scores, score

    validate_draws(weights)
    p, clean, corrupt = active_scores(root, name, receipt)
    require(p.shape == (4,1000,15,10) and p.dtype == np.float32 and np.isfinite(p).all()
            and p.min() >= 0 and np.max(abs(p.sum(-1)-1)) < 1e-5
            and clean.dtype == corrupt.dtype == np.bool_, "prediction contract")
    point, draws, clients = score(p,clean,corrupt,y,operators,binding,weights,guard,draw_block=64)
    point["mixed_by_class"] = {str(k):v for k,v in point["mixed_by_class"].items()}
    w = np.vstack([np.ones(1000),weights])
    levels, response, correct, counts = tr.describe(
        p.astype(float),clean,corrupt,y,binding,point,w,(draws["dsa"],np.stack([c["dsa"] for c in clients])))
    info, ext, _ = extra(counts,w)
    for level in info:
        levels[level].update(info[level])
    return dict(levels=levels, response=np.concatenate([response,ext],axis=-1), counts=counts,
                correct=correct, pred=p.argmax(-1), point=point,draws=draws,clients=clients)


def compare(left, right, y, binding, weights):
    from scripts import analyze_cle_dsa_transitions as tr
    from .external_s1_stats import extra, KEYS

    validate_draws(weights)
    w = np.vstack([np.ones(1000),weights])
    both = left["correct"] & right["correct"]
    common = [extra(tr.counts(a["pred"],y,binding,both),w) for a in (left,right)]
    sub = [np.concatenate([rates,ext],axis=-1) for _,ext,rates in common]
    delta = tr.contrasts(left["response"],right["response"],KEYS)
    for i, level in enumerate(tr.LEVELS):
        for k in policy(JTT)["evaluation"]["metrics"][1:]:
            def series(a):
                return (a["clients"][i] if i<4 else a["draws"])[k]
            d = series(left)-series(right)
            require(d.shape==(2000,) and np.isfinite(d).all(), "utility draws")
            delta[level][k] = dict(delta=left["levels"][level][k]-right["levels"][level][k],
                                   ci95=np.quantile(d,[.025,.975]).tolist(), valid_draws=len(d))
    return dict(delta=delta, common_correct=[x[0] for x in common],
                common_delta=tr.contrasts(*sub,tr.RATES+KEYS[-2:]))
