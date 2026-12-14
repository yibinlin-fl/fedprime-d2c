"""Prospective Protocol v2. Never relabel an earlier experiment."""
from fractions import Fraction
from math import isfinite

from .cross_client_phase3b import POLICY

G = POLICY["gates"]
UTIL = ("clean", "mixed")


def number(v):
    if not isfinite(v):
        raise ValueError("Nonfinite contrast")
    return Fraction(str(v))


def point(pair, key):
    return number(pair[key]["delta"])


def bounds(pair, key):
    lo, hi = map(number, pair[key]["source_bootstrap_95"])
    if lo > hi:
        raise ValueError("Reversed interval")
    return lo, hi


def paths(pair):
    a, b = G["path_a"], G["path_b"]
    upper = bounds(pair, "dsa")[1]
    minimum = min(point(pair, key) for key in UTIL)
    return {"A": point(pair,"dsa") <= number(a["dsa_max"]) and upper < a["upper_lt"]
            and minimum >= number(a["pooled_min_pp"]),
            "B": upper <= number(b["upper_max"]) and minimum >= number(b["pooled_min_pp"])
            and bounds(pair,"mixed")[0] > b["mixed_lower_gt"]}


def severe(pair):
    t = G["tier2"]
    result = {}
    for k in UTIL:
        rows = pair["per_client_intervals"][k]
        if len(rows) != 4:
            raise ValueError("Missing client")
        result[k+"_pooled"] = (point(pair,k) < t["pooled_lt_pp"] and
                              bounds(pair,k)[1] < t["upper_lt_pp"])
        result[k+"_clients"] = [c for c,row in enumerate(rows)
                               if bounds({k:row},k)[1] < t["client_upper_lt_pp"]]
    return result


def prospective_m0(pair):
    """For FUTURE matched strong-binding studies only, not Phase 3A or the B3 verdict."""
    cfg = G["tier1_m0"]
    lo, hi = bounds(pair,"dsa")
    return {"tier1":point(pair,"dsa") <= number(cfg["dsa_max"]) and hi < cfg["upper_lt"]
            and min(point(pair,k) for k in UTIL) >= cfg["pooled_min_pp"],
            "tier2_utility":severe(pair),
            "tier2_dsa":lo > number(G["tier2"]["dsa_lower_gt"])}


def verdict(positive, weak_control, negative):
    if positive:
        return "INCONCLUSIVE_HOLD" if weak_control or negative else "ATTRIBUTION_SUPPORT"
    return "ATTRIBUTION_WEAKENED" if negative else "INCONCLUSIVE_HOLD"


def decide(m2_b3, b3_m0, b3_m1, m2_m1, m1_m0, *, technical_pass):
    if technical_pass is not True:
        return {"decision":"TECHNICAL_HOLD"}
    try:
        for pair in (m2_b3,b3_m0,b3_m1,m2_m1,m1_m0):
            for k in ("dsa",*UTIL):
                point(pair,k)
                bounds(pair,k)
        reverse = {k:dict(delta=-point(m2_b3,k),
                          source_bootstrap_95=[-v for v in reversed(bounds(m2_b3,k))])
                   for k in ("dsa",*UTIL)}
        direct, back, over_single = map(paths,(m2_b3,reverse,b3_m1))
        harm = severe(b3_m0)
        flags = {"no_dsa_reduction": point(b3_m0,"dsa") >= 0,
                 "low_retention": -point(b3_m0,"dsa") < -number(G["retention"])*point(m1_m0,"dsa"),
                 "utility_failure":any(harm.values())}
        negative = {"dsa_lower":bounds(m2_b3,"dsa")[0] > number(G["path_b"]["upper_max"]),
                    "reverse":any(back.values()),
                    "necessity_challenge":any(over_single.values())
                        and point(b3_m1,"dsa") <= point(m2_m1,"dsa")
                        and all(point(b3_m1,k) >= point(m2_m1,k) for k in UTIL)}
        return dict(decision=verdict(any(direct.values()),any(flags.values()),any(negative.values())),
                    direct=direct,reverse=back,b3_vs_m1=over_single,weak_control=flags,
                    severe_utility=harm,negative=negative)
    except (KeyError, IndexError, ValueError, TypeError, ArithmeticError) as exc:
        return {"decision":"TECHNICAL_HOLD","error":str(exc)}


def paired_weights(history):
    """Verify the Phase 3A draw file and regenerate shared weights for the four arms."""
    import numpy as np
    from .cross_client_phase2a_audit import sha
    policy = POLICY["evaluation"]
    sha(history, policy["draws_file_sha256"])
    cfg = policy["bootstrap"]
    rng = np.random.default_rng(cfg["seed"])
    n = policy["model_views"][0]
    weights = np.stack([np.bincount(rng.integers(n, size=n), minlength=n)
                        for _ in range(cfg["draws"])])
    with np.load(history, allow_pickle=False) as f:
        np.testing.assert_array_equal(weights, f["source_multiplicities"])
    return weights.astype(float)


def paired_results(arms, slices, *, technical_pass):
    """Consume frozen score() and stratified_dsa() outputs after external acceptance."""
    if technical_pass is not True:
        return {"decision":"TECHNICAL_HOLD"}
    from .stage5a_dev_metrics import compare, summarize_delta
    from .ssa_mixstyle_evaluate import METRICS
    import numpy as np

    comparisons = {}
    try:
        if set(arms) != {"m0","m1","m2","b3_graph"} or set(slices) != set(arms):
            raise ValueError("Expected exactly four arms")
        for arm, (_, pooled, clients) in arms.items():
            if len(clients) != 4 or len(slices[arm]) != 20:
                raise ValueError("Missing client or collision slice")
            for row in (pooled, *clients):
                for k in METRICS:
                    if row[k].shape != (2000,) or not np.isfinite(row[k]).all():
                        raise ValueError("Incomplete paired draws")
        gates = {}
        for key in [*POLICY["evaluation"]["pairs"],"m1-m0"]:
            a,b = key.split("-")
            pair, exact = compare(arms,a,b)
            cells = []
            for (c,group),(n,point_a,draws_a) in slices[a].items():
                m,point_b,draws_b = slices[b][c,group]
                if n != m:
                    raise ValueError("Collision supports differ")
                cells.append(dict(client=c, collision=group, cells=n,
                                  **(summarize_delta(point_a-point_b,draws_a-draws_b) if n else {})))
            comparisons[key] = dict(pair,dsa_collision_slices=cells)
            gates[key] = dict(exact, per_client_intervals=pair["per_client_intervals"])
        result = decide(*(gates[key] for key in
                         ("m2-b3_graph","b3_graph-m0","b3_graph-m1","m2-m1","m1-m0")),
                        technical_pass=True)
        return dict(result, comparisons=comparisons, arms={k:v[0] for k,v in arms.items()})
    except (KeyError, IndexError, ValueError, TypeError, ArithmeticError, AttributeError) as exc:
        return {"decision":"TECHNICAL_HOLD","error":str(exc)}
