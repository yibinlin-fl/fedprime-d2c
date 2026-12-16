"""Integer FLOP accounting and Phase 3A prefix pins. No task or model imports."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = HERE / "rahfl_budget_s1.json"
POLICY = json.loads(SPEC.read_bytes())
B = POLICY["budget"]
ARM = "rahfl_budget_s1"
PREFIX = "cle_rahfl_budget_s1"
N = B["rounds"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cost(public_steps):
    """Four real student step counts, after checking every other count."""
    parts = dict.fromkeys(("private_f", "private_b", "dcl_f", "dcl_b",
                           "public_f", "public_b", "routing_f"), 0)
    for s, audit, steps in zip(B["shapes"], B["audit"], public_steps, strict=True):
        require(steps in (0, 4), "unexpected public optimizer steps")
        parts["private_f"] += 4096 * 3 * (s["full"] + s["backbone"])
        parts["private_b"] += 4096 * 3 * (s["logits_grad"] + s["backbone_grad"])
        unit = 64 * 64 * s["width"] * 64
        parts["dcl_f"] += 8 * unit
        parts["dcl_b"] += 12 * unit
        parts["public_f"] += 8 * 128 * s["full"]
        parts["public_b"] += steps * 128 * s["logits_grad"]
        parts["routing_f"] += audit * s["full"]
    return {k: 2 * v for k, v in parts.items()}


def bounds():
    # Unique top audit score excludes that student. A tie at the top activates all four.
    options = [[0 if c == top else 4 for c in range(4)] for top in range(5)]
    totals = [sum(cost(x).values()) for x in options]
    low, high = min(totals), max(totals)
    require(B["cap"] // high == B["cap"] // low == N, "route-dependent stopping round")
    return dict(step_patterns=options, per_round=totals, minimum=N*low, maximum=N*high,
                next_minimum=(N+1)*low, cap=B["cap"], terminal=N)


def validate_work(rows):
    limits = bounds()
    require(len(rows) == N, "incomplete prefix")
    total = 0
    for i, row in enumerate(rows, 1):
        require(row["round"] == i, "round order")
        accuracy = row["audit_accuracy"]
        require(len(accuracy) == 4 and all(0 <= x <= 100 for x in accuracy), "audit accuracy")
        steps = []
        for c, counts in enumerate(row["counts"]):
            teachers = [j for j in range(4) if c != j and accuracy[j] >= accuracy[c]]
            require(row["teachers"][c] == teachers, "wrong eligibility")
            n = 4 if teachers else 0
            require(counts == dict(routing=6, audit_images=B["audit"][c], public=8,
                    public_backward=n, public_step=n, private=128, private_step=64,
                    private_backward=128, private_views=128*192), f"work drift round {i} C{c}")
            steps.append(counts["public_step"])
        require(steps in limits["step_patterns"] and row["flops"] == cost(steps), "routing cost")
        total += sum(row["flops"].values())
        require(row["cumulative"] == total <= B["cap"], "cost drift")
    require(total + min(limits["per_round"]) > B["cap"], "prefix too short")
    return total


def prefix_hashes(directory):
    observed = {}
    for name in POLICY["pairing_sha256"]:
        data = (directory / name).read_bytes()
        if name == "local_batch_trace.jsonl":
            rows = [json.loads(line) for line in data.splitlines()]
            require(len(rows) == 4*N and all(x["image_shapes"] == [[64,3,32,32]]*4
                    and (x["round"],x["client"]) == (i//4+1,i%4)
                    for i,x in enumerate(rows)), "missing AugMix views")
            data = b"".join((x["label_sha256"] + "\n").encode() for x in rows)
        observed[name] = hashlib.sha256(data).hexdigest()
        require(observed[name] == POLICY["pairing_sha256"][name], "S1 prefix differs: " + name)
    return observed
