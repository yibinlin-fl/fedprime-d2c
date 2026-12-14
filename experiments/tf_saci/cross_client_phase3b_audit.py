"""Fit-only Phase 3B generation and prespecified Monte Carlo diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .cross_client_phase2a import fit_outer_fold
from .cross_client_phase2a_audit import P1_FINGERPRINTS, sha
from .cross_client_phase2a_bias import apply_scale, assert_bias, center_supported, match_rms, rms, verify_cache
from .cross_client_phase2a_generate import alternate_features, binding_targets, read, score_arrays, write
from .cross_client_p1_assets import DATA_SHA
from .cross_client_phase3b import ARM, POLICY, PROTO, canonical, lf, references, residual, permutation_bank, verify_map

MAP_SHA = "a19aa7f33efc3992ccc51f982269ef82d0c782444d0ed612fbe3b90adf9f6a9d"


def evidence_bank(clients, rows, graphs, alternate, raw, prior):
    bank = [[] for _ in clients]
    ident = {str(g.client): {str(y): int(y) for y in g.nodes} for g in graphs[0]}
    verify_map(ident, graphs[0], identity=True)
    for f, group in enumerate(graphs):
        fit = fit_outer_fold(clients, f)
        for k, g in enumerate(group):
            c = clients[k]
            mask = c.folds == f
            record = prior["folds"][str(f)]["clients"][str(k)]
            path = raw / record["raw_projection"]
            sha(path, record["raw_projection_sha256"])
            views = []
            for x in (alternate[k][mask], c.features[mask]):
                ev = tuple(model.evidence(x) for model in fit.models)
                views.append((ev, ev[k][:, g.nodes] @ g.incidence.T))
            edges = residual(g, views[1][0], ident)
            with np.load(path, allow_pickle=False) as z:
                for key, value in (("heldout_rows", rows[k][mask]), ("source_ids", c.sources[mask]),
                                   ("node_ids", g.nodes), ("ordered_edges", g.edges),
                                   ("edge_margins", edges), ("node_scores", g.project(edges))):
                    np.testing.assert_array_equal(z[key], value)
            bank[k].append((mask, g, views))
    return bank, ident


def project(bank, y, target, mapping):
    raw = [np.zeros((len(y), 10)) for _ in range(2)]
    active = np.zeros_like(raw[0], bool)
    # Held-out edge observations: use direct local margins and the aggregate peer term.
    samples = []
    for mask, g, views in bank:
        cells = np.ix_(mask, g.nodes)
        active[cells] = True
        for v, (ev, local) in enumerate(views):
            edges = local if mapping is None else residual(g, ev, mapping)
            u = g.project(edges)
            raw[v][cells] = u
            if v:
                samples.append(np.stack((local, local-edges, edges, edges-u@g.incidence.T)))
    local, peer, diff, error = np.concatenate(samples, axis=1).reshape(4, -1)
    centered = [center_supported(z, active, y) for z in raw]
    bias, a, feasible = match_rms(centered[1], target)
    other = apply_scale(centered[0], a)
    assert_bias(other, active, y)
    assert_bias(bias, active, y, target)
    capped = int((np.abs(bias).max(1) >= 3-1e-12).sum())
    valid = active[np.arange(len(y)), y]
    info = dict(n=len(y), used=int(valid.sum()), fallback=int((~valid).sum()), target=target,
                pre_projection_edge_rms=rms(diff), projected_rms=rms(raw[1]), raw_rms=rms(centered[1]),
                scale=a, feasible=feasible, final_rms=rms(bias), target_error=rms(bias)-target,
                cap_rows=capped, cap_fraction=capped/len(y), max_abs=float(np.abs(bias).max()),
                zero_sum_max=float(np.abs(bias.sum(1)).max()), cycle_rms=rms(error), local_rms=rms(local),
                peer_rms=rms(peer), local_energy=float(np.mean(local**2)), peer_energy=float(np.mean(peer**2)),
                edge_n=len(diff), local_residual_cosine=float(local@diff/(np.linalg.norm(local)*np.linalg.norm(diff))))
    if mapping is not None:
        info.update(corr=float(np.corrcoef(local, peer)[0,1]),
                    cosine=float(local@peer/(np.linalg.norm(local)*np.linalg.norm(peer))),
                    same_sign=float(np.mean(local*peer > 0)))
    return bias, other, active, centered[1], info


def slices(result, y, op, sev, targets):
    bias, other, active, raw, info = result
    clean = sev == 0
    changed = (op[0] != op[1]) & (sev > 0)
    for name, subset in (("clean", clean), ("corrupted", sev > 0)):
        info[name+"_raw_rms"] = rms(raw[subset])
        info[name+"_final_rms"] = rms(bias[subset])
    ba = score_arrays(other, bias, active, y, targets, changed, clean)
    win = score_arrays(bias, other, active, y, targets, changed, sev > 0)
    info.update(clean_ba=ba["balanced_accuracy"], clean_support=ba["supported_rows"],
                clean_rows=ba["rows"], paired_win=win["paired_wrong_margin_win"],
                pairs=win["paired_changed_operator_n"], unbound=win["unbound_n"])
    return info


def collisions(graphs, table, bindings):
    result = []
    for group in graphs:
        for g in group:
            k = g.client
            direct, any_peer = [], []
            for (i, j), ps in zip(g.edges, g.peers, strict=True):
                for u, v in ((i, j), (j, i)):
                    op = bindings[str(k)][str(u)]
                    matches = [[bindings[str(d)][str(table[str(d)][str(y)])] == op for y in (u, v)]
                               for d in ps]
                    direct.extend(matches)
                    any_peer.append(np.any(matches, axis=0))
            result.append((direct, any_peer))
    return [{key:dict(n=len(z), same=int(z[:,0].sum()), reverse=int(z[:,1].sum()),
                      rates=z.mean(0).tolist()) for key,z in
             zip(("peer","edge"), (np.concatenate(v) for v in zip(*result[k::4])), strict=True)}
            for k in range(4)]


def generate(workspace, out):
    p1, raw, full, prior, stats, ref, clients, rows, inputs, graphs, counts = references(workspace)
    table = next(permutation_bank(graphs[0]))
    verify_map(table, graphs[0])
    if hashlib.sha256(canonical(table)).hexdigest() != MAP_SHA:
        raise ValueError("Formal seed changed")
    dest = out/"inputs"
    dest.mkdir(exist_ok=True, parents=True)
    perm = dest/"permutation.json"
    if not perm.exists():
        with perm.open("xb") as f:
            f.write(canonical(table))
    sha(perm, MAP_SHA)
    pins = read(p1/"INPUT_FINGERPRINTS.json", P1_FINGERPRINTS)["replays"][0]
    alt = alternate_features(p1, clients, rows, pins)
    bank, identity = evidence_bank(clients, rows, graphs, alt, raw, prior)
    print("20 fold graphs and identity edges/projections exact", flush=True)
    # All maps fixed independently of metadata. No performance-conditioned draws.
    audit = list(permutation_bank(graphs[0], audit=True))
    for m in audit:
        verify_map(m, graphs[0])
    meta = read(workspace/"local_runs/tf_saci_stage4a_r_20261207/DATA_MANIFEST.json", DATA_SHA)
    names = {v:k for k,v in meta["operator_ids"].items()}
    summaries, files, support_counts = {}, {}, []
    cache_rows = []
    for k, c in enumerate(clients):
        key = str(k)
        original = Path(inputs[key]["original_oof"])
        with np.load(original, allow_pickle=False) as old:
            target = rms(old["bias"])
        assert target == stats["bias"][key]["archived_a2_rms"]
        ops, severity = [], []
        for view in ("gamma00", "gamma09"):
            item = pins["groups"]["0"][key][view]
            with np.load(p1/item["rebuilt_file"], allow_pickle=False) as z:
                ops.append(z["operator"])
                severity.append(z["severity"])
        np.testing.assert_array_equal(*severity)
        targets = binding_targets(ops[1], meta["binding_map"][key], names)
        def measure(m):
            result = project(bank[k], c.labels, target, m)
            return result, slices(result, c.labels, ops, severity[1], targets)
        report = {}
        for method, mapping in (("m1", None), ("m2", identity), (ARM, table)):
            (bias, _, active, _, info), report[method] = measure(mapping)
            if method != ARM:
                rel = f"{method}/client_{k}.npz"
                sha(full/rel, ref["caches"][rel]["sha256"])
                with np.load(full/rel, allow_pickle=False) as z:
                    verify_cache(z, arm=method, client=k, sample_ids=rows[k], source_ids=c.sources,
                                 labels=c.labels, contract_sha=ref["contract_sha256"],
                                 input_fingerprints_sha=ref["input_fingerprints_sha256"])
                    for field, a in (("active", active), ("fold", c.folds), ("bias", bias)):
                        np.testing.assert_array_equal(z[field], a)
                reg = stats["regression"][key]["slices"]
                assert info["clean_ba"] == reg["clean"][method]["balanced_accuracy"]
                assert info["paired_win"] == reg["bound_corruption"][method]["paired_wrong_margin_win"]
            else:
                cache_rows.append(dict(arm=ARM, client_id=k, labels=c.labels, sample_ids=rows[k],
                                       source_ids=c.sources, active=active, fold=c.folds, bias=bias,
                                       target_rms=target, permutation_sha256=MAP_SHA, contract_sha256=lf(PROTO),
                                       input_fingerprints_sha256=ref["input_fingerprints_sha256"]))
        dist = [measure(m)[1] for m in audit]
        pct = {}
        for field in ("clean_ba","paired_win","scale","raw_rms","cap_fraction","cycle_rms","peer_rms"):
            vals = np.array([item[field] for item in dist])
            point = report[ARM][field]
            pct[field] = dict(rank=float(100*((vals<point).sum()+.5*(vals==point).sum())/len(dist)),
                              q05_q50_q95=np.quantile(vals,[.05,.5,.95]).tolist())
        summaries[key] = dict(arms=report, scale_ratio=report[ARM]["scale"]/report["m2"]["scale"],
                              audit=dist, percentiles=pct)
        for cls, to in table[key].items():
            before, after = counts[:,k,int(cls)], counts[:,k,to]
            support_counts.append(dict(peer=k, original=int(cls), mapped=to, before=before.tolist(),
                                       after=after.tolist(), difference=(after-before).tolist()))
        print(f"C{k} exact M1/M2 and 50 audit draws done", flush=True)
    (out/"analysis").mkdir(exist_ok=True)
    write(out/"analysis/FIT_AUDIT.json", dict(clients=summaries, formal=table, audit_maps=audit,
          input_pins=inputs, graph_counts=counts.tolist(), count_changes=support_counts,
          identity_collisions=collisions(graphs,identity,meta["binding_map"]),
          permuted_collisions=collisions(graphs,table,meta["binding_map"]),
          graph=[dict(nodes=g.nodes.tolist(),edges=g.edges,peers=g.peers,
                      projection_sha256=hashlib.sha256(g.projection.tobytes()).hexdigest()) for g in graphs[0]]))
    (dest/ARM).mkdir()
    for k, row in enumerate(cache_rows):
        rel = f"{ARM}/client_{k}.npz"
        with (dest/rel).open("xb") as f:
            np.savez_compressed(f, **row)
        files[rel] = {"sha256":sha(dest/rel), "bytes":(dest/rel).stat().st_size}
    write(dest/"B3_RECEIPT.json",dict(caches=files,permutation_sha256=MAP_SHA,contract_sha256=lf(PROTO),
          input_fingerprints_sha256=ref["input_fingerprints_sha256"],numpy=np.__version__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable audit assertions")
    with threadpool_limits(limits=1):
        generate(args.workspace, args.output)
