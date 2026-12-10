"""Frozen Phase 2B scientific screening. Utilities are in percentage points."""
import json
from fractions import Fraction
from math import isfinite
from pathlib import Path


PROTOCOL = Path(__file__).with_name("cross_client_phase2b_protocol.json")
GATES = json.loads(PROTOCOL.read_bytes())["gates"]
UTILITY = ("clean", "mixed")


def utility(pair, pooled_floor, client_floor):
    pooled_checks = {key: pair[key]["delta"] >= Fraction(str(pooled_floor)) for key in UTILITY}
    client_checks = {key: [v >= Fraction(str(client_floor)) for v in pair["per_client"][key]]
                     for key in UTILITY}
    return {"pooled": pooled_checks, "clients": client_checks,
            "pooled_pass": all(pooled_checks.values()), "client_pass": all(map(all, client_checks.values()))}


def validate(pair):
    for key in ("dsa", *UTILITY):
        row = pair[key]
        lo, hi = row["source_bootstrap_95"]
        if not all(isfinite(v) for v in (row["delta"], lo, hi)) or lo > hi:
            raise ValueError(f"Invalid {key} point/interval")
        client = pair["per_client"][key]
        if len(client) != 4 or not all(map(isfinite, client)):
            raise ValueError(f"Invalid {key} per-client deltas")


def decide(strict, historical, *, technical_pass):
    if not technical_pass:
        return {"decision": "TECHNICAL_HOLD", "reason": "paired training or evaluation acceptance incomplete"}
    try:
        validate(strict)
        validate(historical)
    except (TypeError, ValueError, KeyError) as exc:
        return {"decision": "TECHNICAL_HOLD", "reason": str(exc)}

    debias, gain, hist = (GATES[k] for k in ("debias", "utility", "historical_gate_a"))
    strict_util = utility(strict, debias["pooled_clean_mixed_min_pp"], GATES["strict_pair_each_client_clean_mixed_min_pp"])
    historical_util = utility(historical, hist["pooled_clean_mixed_min_pp"], hist["each_client_clean_mixed_min_pp"])
    dlow, dhigh = strict["dsa"]["source_bootstrap_95"]
    hlow, hhigh = historical["dsa"]["source_bootstrap_95"]
    path1 = {"dsa_point": strict["dsa"]["delta"] <= debias["dsa_point_max"],
             "dsa_ci_upper": dhigh < debias["dsa_ci_upper_strict_max"], **strict_util["pooled"]}
    path2 = {"dsa_ci_upper": dhigh <= gain["dsa_ci_upper_max"],
             **{k: strict[k]["delta"] >= Fraction(str(gain["pooled_clean_mixed_min_pp"])) for k in UTILITY},
             "mixed_ci_lower": strict["mixed"]["source_bootstrap_95"][0] > gain["mixed_ci_lower_strict_min_pp"]}
    gate_a = {"dsa_point": historical["dsa"]["delta"] <= hist["dsa_point_max"],
              "dsa_ci_upper": hhigh < hist["dsa_ci_upper_strict_max"],
              "pooled_utility": historical_util["pooled_pass"], "client_utility": historical_util["client_pass"]}
    flags = [c for c,v in enumerate(strict["per_client"]["dsa"]) if v > GATES["red_flag_client_dsa_jump_strict_gt"]]
    stop = {
        "m2_m1_client_utility": not strict_util["client_pass"],
        "m2_m1_pooled_utility": not strict_util["pooled_pass"],
        "m2_m1_dsa_ci_exceeds_utility_tolerance": dlow > gain["dsa_ci_upper_max"],
        "m2_m0_historical_utility": not (historical_util["client_pass"] and historical_util["pooled_pass"]),
        "m2_m0_historical_dsa_required_effect_excluded": hlow > hist["dsa_point_max"],
    }
    paths_pass = all(path1.values()) or all(path2.values())
    historical_pass = all(gate_a.values())
    if any(stop.values()):
        verdict = "STOP"
    elif paths_pass and flags:
        verdict = "DIAGNOSTIC_HOLD"
    elif paths_pass and historical_pass:
        verdict = "SCREENING_PASS"
    else:
        verdict = "SCIENTIFIC_HOLD"
    return {"decision": verdict, "path_debias": {"pass": all(path1.values()), "checks": path1},
            "path_utility": {"pass": all(path2.values()), "checks": path2},
            "strict_client_guard": strict_util["clients"], "local_dsa_red_flag_clients": flags,
            "historical_exploratory_gate_a": {"pass": historical_pass, "checks": gate_a, "utility": historical_util},
            "stop_checks": stop, "automatic_next_runs": 0}
