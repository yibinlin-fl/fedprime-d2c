"""Peer-level graph negative control. Input construction has no corruption metadata."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .cross_client_phase2a import class_graph, edge_differences
from .cross_client_phase2a_audit import sha
from .cross_client_phase2a_generate import read

PROTO = Path(__file__).with_name("cross_client_phase3b_protocol.json")
POLICY = json.loads(PROTO.read_bytes())
ARM = "b3_graph"


def lf(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def canonical(table):
    return json.dumps(table, sort_keys=True, separators=(",", ":")).encode()


def verify_graphs(clients, prior, stats):
    """Check actual training-fold support before consuming any permutation RNG."""
    graphs, counts = [], []
    for f in range(5):
        n = np.stack([np.bincount(c.labels[c.folds != f], minlength=10) for c in clients])
        old = prior["folds"][str(f)]
        np.testing.assert_array_equal(n, old["training_counts_by_client_class"])
        counts.append(n)
        group = []
        for k in range(4):
            g = class_graph(n, k)
            ref = stats["graph_by_fold"][str(f)][str(k)]
            base = old["clients"][str(k)]
            for a, b in ((g.nodes, base["nodes"]), (g.edges, base["ordered_edges"]),
                         (g.nodes, ref["nodes"]), (g.edges, ref["edges"])):
                np.testing.assert_array_equal(a, b)
            if g.peers != tuple(map(tuple, ref["peers"])) or len(g.nodes) < 2:
                raise ValueError("Changed graph peers or no derangement")
            if f:
                first = graphs[0][k]
                if g.edges != first.edges or g.peers != first.peers:
                    raise ValueError("Fold-dependent graph")
                np.testing.assert_array_equal(g.nodes, first.nodes)
                np.testing.assert_array_equal(g.projection, first.projection)
            group.append(g)
        graphs.append(group)
    return graphs, np.stack(counts)


def permutation_bank(graphs, audit=False):
    cfg = POLICY["permutation"]
    if np.__version__ != cfg["numpy"]:
        raise ValueError("Run the offline generator with the frozen NumPy version")
    rng = np.random.Generator(np.random.PCG64(cfg["audit_seed" if audit else "formal_seed"]))
    for _ in range(cfg["audit_sets"] if audit else 1):
        table = {}
        for peer in cfg["order"]:
            nodes = np.sort(graphs[peer].nodes)
            if len(np.unique(nodes)) != len(nodes) or len(nodes) < 2:
                raise ValueError("No valid derangement")
            perm = rng.permutation(nodes)
            while (perm == nodes).any():
                perm = rng.permutation(nodes)
            table[str(peer)] = dict(zip(map(str, nodes), perm.tolist(), strict=True))
        yield table


def verify_map(table, graphs, *, identity=False):
    if set(table) != set("0123"):
        raise ValueError("Expected four peer maps")
    for g in graphs:
        m = table[str(g.client)]
        if (set(m) != set(map(str, g.nodes)) or sorted(m.values()) != g.nodes.tolist()
                or any((int(i) == v) != identity for i, v in m.items())):
            raise ValueError("Invalid reliable class bijection")


def residual(g, evidence, table):
    # Reindex only supported peer columns. Keep the local probe and graph untouched.
    aligned = list(evidence)
    for peer, scores in enumerate(evidence):
        if peer != g.client:
            mapping = table[str(peer)]
            cols = np.array(list(map(int, mapping)))
            reindexed = np.full_like(scores, np.nan)
            reindexed[:, cols] = scores[:, list(mapping.values())]
            aligned[peer] = reindexed
    return edge_differences(g, tuple(aligned))


def references(workspace):
    from .cross_client_phase2a_audit import load_fit
    from .cross_client_phase2a_bias import CONTRACT
    local = workspace / "local_runs"
    p1 = local / "tf_saci_cross_client_p1_20261210"
    raw = local / "tf_saci_cross_client_phase2a_20261210"
    full = raw / "full_acceptance_20261210"
    prior = read(raw / "PHASE2A_RAW_PROJECTION_ACCEPTANCE.json", read(CONTRACT)["raw_receipt_sha256"])
    stats = read(full / "PHASE2A_BIAS_STATISTICS.json", POLICY["phase2a_stats_sha256"])
    receipt = read(full / "PHASE2A_CACHE_RECEIPT.json", POLICY["reference_cache_receipt"])
    sha(full / "PHASE2A_INPUT_FINGERPRINTS.json", receipt["input_fingerprints_sha256"])
    if lf(CONTRACT) != receipt["contract_sha256"]:
        raise ValueError("Phase 2A contract changed")
    clients, rows, inputs = load_fit(p1)
    graphs, counts = verify_graphs(clients, prior, stats)
    return p1, raw, full, prior, stats, receipt, clients, rows, inputs, graphs, counts
