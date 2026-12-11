"""Unrounded, prospective Seed 1 replication decision."""
import json
from fractions import Fraction
from pathlib import Path

from .cross_client_phase2b_decision import decide as phase2_paths


POLICY = json.loads(Path(__file__).with_name("cross_client_phase3a_protocol.json").read_bytes())
GATES = POLICY["gates"]


def exact_point(value):
    # Percentages here are rational counts over the frozen 4 x 1000 x 15 grid.
    return Fraction(value).limit_denominator(120000)


def optional_mixed_delta(arms, a, b, cls, client=None):
    row_a,row_b=(arms[k]["mixed_by_class"][cls] for k in (a,b))
    if client is None:
        return exact_point(row_a["pooled"])-exact_point(row_b["pooled"])
    return exact_point(row_a["clients"][client])-exact_point(row_b["clients"][client])


def decide(arms, pair1, pair0, *, technical_pass):
    core=phase2_paths(pair1,pair0,technical_pass=technical_pass)
    if core["decision"]=="TECHNICAL_HOLD":
        return core
    gate_a=core.pop("historical_exploratory_gate_a")
    paths=core["path_debias"]["pass"] or core["path_utility"]["pass"]
    clients=all(all(v) for v in core["strict_client_guard"].values())
    gate_b=paths and clients
    limits=GATES["gate_c"]
    tail={}
    for metric,direction in (("wcca","min"),("cfg","max")):
        m2=exact_point(arms["m2"][metric])
        for other in ("m0","m1"):
            point=m2-exact_point(arms[other][metric])
            key=f"{metric}_vs_{other}"
            threshold=limits[f"{key}_{direction}_pp"]
            tail[key]={"delta_pp":float(point),"threshold_pp":threshold,
                       "pass":point>=threshold if direction=="min" else point<=threshold}
    flags={"pooled":[],"client":[]}
    for cls in arms["m2"]["mixed_by_class"]:
        one=optional_mixed_delta(arms,"m2","m1",cls)
        zero=optional_mixed_delta(arms,"m2","m0",cls)
        if max(one,zero)<-limits["class_mixed_vs_both_drop_strict_gt_pp"]:
            flags["pooled"].append({"class":int(cls),"vs_m0_pp":float(zero),"vs_m1_pp":float(one)})
        for c in range(4):
            point=optional_mixed_delta(arms,"m2","m1",cls,client=c)
            if point < -limits["client_class_mixed_vs_m1_drop_strict_gt_pp"]:
                flags["client"].append({"client":c,"class":int(cls),"vs_m1_pp":float(point)})
    c_pass=all(row["pass"] for row in tail.values())
    hazard=any(flags.values()) or bool(core["local_dsa_red_flag_clients"]) or not c_pass
    main=gate_a["pass"] and gate_b
    if core["decision"]=="STOP":
        verdict="STOP"
    elif main:
        verdict="DIAGNOSTIC_HOLD" if hazard else "REPLICATION_PASS"
    else:
        verdict="SCIENTIFIC_HOLD"
    stops={key.replace("historical_",""):v for key,v in core["stop_checks"].items()}
    return {**core,"decision":verdict,"stop_checks":stops,"gate_a_strict":gate_a,"gate_b_strict":gate_b,
            "gate_c":{"pass":c_pass,"tail":tail},"class_diagnostic_red_flags":flags}
