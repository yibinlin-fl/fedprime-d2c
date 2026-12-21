"""Frozen V0.12 analysis, no model run. Uses the V1 estimators only after independent receipt acceptance."""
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

    ci = interval(diff)
    return dict(supportive=bool(diff[0] >= .010 and ci[0] > 0), g09=hist[0], g0=zero[0], estimate=diff[0], draws=diff[1:],
                ci95=ci, valid=len(diff)-1,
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
    return dict(arm=name,levels=levels, response=np.concatenate([response,ext],axis=-1), counts=counts,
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
    return dict(left=left["arm"], right=right["arm"], delta=delta, common_correct=[x[0] for x in common],
                common_delta=tr.contrasts(*sub,tr.RATES+KEYS[-2:]))


def _row(delta, level, metric):
    """Map a complete unrounded V1 contrast to Protocol v2. No macro substitution."""
    item = delta[level][metric]
    lo, hi = item["ci95"]
    require(item["valid_draws"] == 2000 and np.isfinite([item["delta"],lo,hi]).all()
            and lo <= hi, "invalid paired interval")
    return dict(delta=item["delta"], source_bootstrap_95=[lo,hi])


def safety(result):
    """CCRD minus strict ERM, both gamma zero. Do not invoke gamma=.9 DSA gates."""
    from .cross_client_phase3b_decision import severe, UTIL
    require((result["left"],result["right"]) == (M2,ARMS[0]), "wrong safety contrast")
    delta = result["delta"]
    metrics = ("clean","corrupted","mixed")
    pooled = {k:_row(delta,"overall",k) for k in metrics}
    local = {k:[_row(delta,f"C{i}",k) for i in range(4)] for k in UTIL}
    harm = severe(dict(pooled,per_client_intervals=local))
    warning = {k:[i for i,row in enumerate(local[k]) if row["delta"] < -3] for k in UTIL}
    ni = all(row["source_bootstrap_95"][0] > -1 for row in pooled.values())
    deficits = [k for k in metrics if pooled[k]["source_bootstrap_95"][1] < -1]
    verdict = "SEVERE_HARM" if any(harm.values()) else ("STRONG_NI" if ni else "UNRESOLVED")
    return dict(verdict=verdict, severe=harm, client_warning=warning, clear_deficit=deficits)


def competitiveness(result, *, m2_core=None, jtt5_complete_core=None):
    """Costs supplied here must be comparable complete-method core estimates."""
    require((result["left"],result["right"]) == ("m2",JTT), "wrong JTT contrast")
    keys = ("dsa","net_pp","clean","corrupted","mixed")
    rows = [_row(result["delta"],"overall",k) for k in keys]
    dsa,net,clean,corrupt,mixed = rows
    primary = mixed["delta"] >= 1 and mixed["source_bootstrap_95"][0] > 0
    ni = all(r["source_bootstrap_95"][0] > -1 for r in (clean,corrupt,mixed))
    risks = dsa["source_bootstrap_95"][1] < .010 and net["source_bootstrap_95"][1] < 2
    def sign(v):
        if min(v) >= 0 and max(v) > 0:
            return "+"
        if max(v) <= 0 and min(v) < 0:
            return "-"
        return "0"
    benefits = [r["delta"] * s for r,s in zip(rows,(-1,-1,1,1,1),strict=True)]
    label = sign(benefits[:2]) + sign(benefits[2:])
    pareto = "UNDETERMINED"
    if m2_core is not None and jtt5_complete_core is not None:
        require(all(np.isfinite(x) and x > 0 for x in (m2_core,jtt5_complete_core)), "core cost")
        pareto = {"+":"M2","-":"JTT5","0":"NO_STRICT_DOMINANCE"}[
            sign(benefits+[jtt5_complete_core-m2_core])]
    return dict(mixed_superior=primary, utility_ni=ni, risk_limits=risks,
                competitive=primary and ni and risks, descriptive="other" if "0" in label else label,
                pareto_dominant=pareto)
