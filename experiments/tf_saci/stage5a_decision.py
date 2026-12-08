"""Frozen Stage 5A decision rules and source-level tail diagnostics."""

from fractions import Fraction
from math import isfinite

import numpy as np

from .gate0 import HERE, read_json
from .ssa_mixstyle_data import frozen
from .stage4b_evaluate import upgrade_gate
from .stage4b_policy import freeze


SETTINGS = read_json(HERE / "STAGE5A_PROTOCOL.json")
UTILITY = ("clean", "mixed")


def interval(metric):
    point = metric["delta"]
    low, high = metric["source_bootstrap_95"]
    if not all(isfinite(x) for x in (point, low, high)) or low > high:
        raise ValueError("Invalid paired estimate or interval")
    return point, low, high


def wcca_gate(metric, *, technical_ok=True):
    if not technical_ok:
        return {"status": "TECHNICAL_HOLD", "noninferiority": None}
    try:
        point, low, high = interval(metric)
    except (KeyError, TypeError, ValueError):
        return {"status": "TECHNICAL_HOLD", "noninferiority": None}
    rules = SETTINGS["wcca"]
    boundary = rules["protection_pp"]
    if point < rules["stop_point_pp"] or (point < boundary and high < rules["neutral_pp"]):
        status = "STOP"
    elif point >= boundary and high >= rules["neutral_pp"]:
        status = "PASS"
    else:
        status = "SCIENTIFIC_HOLD"
    return {"status": status, "noninferiority": low >= rules["noninferiority_lower_pp"]}


def exact_client_pp(candidate_correct, control_correct, count):
    if not (count > 0 and 0 <= candidate_correct <= count and 0 <= control_correct <= count):
        raise ValueError("Invalid counts in paired classification endpoint")
    return Fraction(100 * (candidate_correct - control_correct), count)


def validate(pair):
    for key in ("dsa", *UTILITY):
        interval(pair[key])
    for key in UTILITY:
        values = pair["per_client"][key]
        if len(values) != 4 or not all(isfinite(x) for x in values):
            raise ValueError("Missing or nonfinite per-client endpoints")


def utility_guard(pair, pooled_limit, client_limit):
    return (all(pair[k]["delta"] >= pooled_limit for k in UTILITY)
            and all(min(pair["per_client"][k]) >= client_limit for k in UTILITY))


def gate_a(erm, limits):
    point, _, high = interval(erm["dsa"])
    return (point <= -limits["a_min_dsa_reduction"] and high < 0
            and utility_guard(erm, -limits["max_pooled_utility_drop_pp"], -limits["max_client_utility_drop_pp"]))


def gate_c(ber, a, limits):
    return (a and interval(ber["dsa"])[2] <= 0 and all(ber[k]["delta"] >= 0 for k in UTILITY)
            and max(ber[k]["delta"] for k in UTILITY) >= limits["c_min_utility_gain_vs_ber_pp"])


def decide(a6_erm, a6_ber, a8_erm, a8_ber, a8_a6, *, technical_ok=True):
    wcca = wcca_gate(a8_a6.get("wcca") if isinstance(a8_a6, dict) else None, technical_ok=technical_ok)
    try:
        for pair in (a6_erm, a6_ber, a8_erm, a8_ber, a8_a6):
            validate(pair)
    except (KeyError, TypeError, ValueError):
        technical_ok = False
    if not technical_ok or wcca["status"] == "TECHNICAL_HOLD":
        return {"a6": "TECHNICAL_HOLD", "a8": "TECHNICAL_HOLD", "next": "HOLD", "wcca": wcca}

    limits = frozen()["gates"]
    fg = freeze()["fg"]
    a6, a8 = (gate_a(pair, limits) for pair in (a6_erm, a8_erm))
    c6, c8 = gate_c(a6_ber, a6, limits), gate_c(a8_ber, a8, limits)
    g = upgrade_gate(a8_a6, a8, fg)
    stop6 = (
        not utility_guard(a6_erm, -limits["max_pooled_utility_drop_pp"], -limits["max_client_utility_drop_pp"])
        or interval(a6_erm["dsa"])[1] > -limits["a_min_dsa_reduction"]
    )
    a6_result = "ADVANCE" if a6 else "STOP" if stop6 else "SCIENTIFIC_HOLD"
    ber_point, ber_low, ber_high = interval(a8_ber["dsa"])
    reasons = [
        label for label, failed in (
            ("A0_utility_guard", not utility_guard(
                a8_erm, -limits["max_pooled_utility_drop_pp"], -limits["max_client_utility_drop_pp"])),
            ("A6_client_utility_guard", any(min(a8_a6["per_client"][k]) < -fg["max_client_drop_pp"] for k in UTILITY)),
            ("WCCA_stop", wcca["status"] == "STOP"),
            ("DSA_inferior_to_A1", ber_low > 0),
            ("DSA_A0_effect_excluded", interval(a8_erm["dsa"])[1] > -limits["a_min_dsa_reduction"]),
        ) if failed
    ]
    if reasons:
        a8_result, next_step = "STOP", "REVIEW_SEED2_THREE_ARMS" if a6 else "HOLD"
    elif a8 and c8 and g["pass"] and ber_high < 0 and wcca["status"] == "PASS":
        a8_result, next_step = "ADVANCE", "REQUEST_AUTHOR_APPROVAL_FOR_A9"
    else:
        a8_result, next_step = "SCIENTIFIC_HOLD", "MANUAL_CROSS_REVIEW"
    return {
        "a6": a6_result, "a8": a8_result, "next": next_step, "wcca": wcca,
        "a6_gate_a": a6, "a6_gate_c": c6, "a8_gate_a": a8, "a8_gate_c": c8, "a8_gate_g": g,
        "a8_a1_dsa_strict_upper": ber_high < 0, "strong_replacement_flag": ber_point <= SETTINGS["strong_replacement_dsa"],
        "a8_stop_reasons": reasons,
    }


def allocation_evidence(pair, basic, *, matched):
    if not matched:
        return {"status": "TECHNICAL_HOLD", "gate_f": None}
    try:
        validate(pair)
    except (KeyError, TypeError, ValueError):
        return {"status": "TECHNICAL_HOLD", "gate_f": None}
    limits = freeze()["fg"]
    gate = upgrade_gate(pair, basic, limits)
    lower = interval(pair["dsa"])[1]
    excluded1 = lower > -limits["dsa_min_reduction"] or any(
        interval(pair[k])[2] < -limits["max_pooled_drop_pp"] for k in UTILITY)
    excluded2 = lower > limits["dsa_upper_tolerance"] or any(
        interval(pair[k])[2] < limits["utility_min_gain_pp"] for k in UTILITY)
    guard = not all(min(pair["per_client"][k]) >= -limits["max_client_drop_pp"] for k in UTILITY)
    if gate["pass"]:
        status = "PASS"
    elif guard:
        status = "CLIENT_PROTECTION_TRIGGERED"
    elif excluded1 and excluded2:
        status = "BOTH_EFFECT_PATHS_EXCLUDED"
    else:
        status = "SCIENTIFIC_HOLD"
    return {"status": status, "gate_f": gate, "excluded_f1": excluded1, "excluded_f2": excluded2}


def wcca_cells(weights, labels, correct):
    """Return pooled WCCA for every draw and tail diagnostics for the unweighted sample."""
    labels, weights, correct = np.asarray(labels), np.asarray(weights), np.asarray(correct)
    if (weights.ndim != 2 or weights.shape[1] != len(labels) or correct.shape != (4, len(labels), 15)
            or correct.dtype != np.bool_ or not np.isfinite(weights).all() or (weights < 0).any()
            or set(np.unique(labels)) != set(range(10))):
        raise ValueError("Invalid four-client, 150-cell source alignment")
    draws, pooled, per_client = [], [], []
    for cls in range(10):
        select = labels == cls
        den = weights[:, select].sum(axis=1)
        if (den <= 0).any():
            raise ValueError("A class is missing from a source bootstrap draw")
        values = correct[:, select]
        pooled.append(100 * values.mean(axis=(0, 1)))
        per_client.append(values.sum(axis=1))
        draws.append(100 * (weights[:, select] @ values.mean(axis=0)) / den[:, None])
    tail = np.asarray(pooled).ravel()
    indices = np.argsort(tail, kind="stable")[:5]
    cells = [{"class": int(i // 15), "operator_index": int(i % 15), "accuracy_pp": float(tail[i])} for i in indices]
    return {"bootstrap_wcca": np.stack(draws, axis=1).min(axis=(1, 2)),
            "point_wcca": cells[0]["accuracy_pp"], "worst_cell": cells[0], "bottom5": cells,
            "bottom5_mean_pp": float(tail[indices].mean()),
            "zero_cell_counts_by_client": np.sum(np.asarray(per_client) == 0, axis=(0, 2)).tolist()}
