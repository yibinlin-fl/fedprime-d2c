"""V0.12 one-use CPU approval. Invoke as a module. No main model or evaluation data."""
import os
import sys
import time
import hashlib
import json
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import psutil
import scipy
from experiments.tf_saci import cross_client_phase2a as graph, cross_client_phase2a_bias as B
from experiments.tf_saci.v012_next import M2, SPEC, policy, require, check_bias
from experiments.tf_saci.v012_g0_offline import gamma0_inputs, approved_projection


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sha(p):
    return digest(p.read_bytes())


def pin(x):
    return digest(np.asarray(x, dtype="<i8").tobytes())


def save(p, row):
    with p.open("xb") as f:
        f.write((json.dumps(row, indent=2, allow_nan=False)+"\n").encode())


def paths(root):
    g = root/"checks/gamma00"
    local = SPEC.resolve().parents[3]
    return (local/"tf_saci_cross_client_p1_20261210", g/"private",
            g/"splits/strict_cle_v2_factorial_seed0_split0.npz")


def inputs(root):
    p = policy(M2)
    g = p["gamma0"]
    require(p["training"]["gamma"] == 0 and graph.MIN_ROWS == 20 and graph.NPEERS == 2, "scope")
    features, private, split = paths(root)
    X, ids = gamma0_inputs(features, private, split)
    previous = json.loads((root/"checks/CHECKS.json").read_bytes())
    require(previous["gamma0"]["refs"] == g["refs"], "reference identity")
    details = {}
    for c, x in enumerate(X):
        ref = features.parent/"tf_saci_gate0_verified_20261123"/f"gamma00_client{c}_phi_tex.npz"
        identity = g["refs"][str(c)]
        require(sha(ref) == identity["gate0_phi_tex"], "reference")
        with np.load(ref, allow_pickle=False) as a:
            for name, value in zip(("source_ids","sample_ids","labels","fold"),
                                   (x.sources,ids[c],x.labels,x.folds), strict=True):
                np.testing.assert_array_equal(a[name], value)
            require(B.rms(a["bias"]) == identity["rms"], "scale reference")
        details[c] = dict(fit=len(x.labels), rows=pin(ids[c]), sources=pin(x.sources),
                          labels=pin(x.labels), fold=pin(x.folds), by_fold=[])
    for f in range(5):
        counts = np.stack([np.bincount(x.labels[x.folds!=f], minlength=10) for x in X])
        for c,x in enumerate(X):
            mod = graph.class_graph(counts,c)
            mask = x.folds==f
            require(mod.nodes.tolist() == previous["nodes"][f][c] and
                    np.array_equal(mod.nodes, np.flatnonzero(counts[c]>=graph.MIN_ROWS)), "support")
            require(not np.intersect1d(x.sources[mask],x.sources[~mask]).size, "OOF leakage")
            details[c]["by_fold"].append(dict(fold=f, train_counts=counts[c].tolist(),
                nodes=mod.nodes.tolist(), edges=len(mod.edges), min_peers=min(map(len,mod.peers)),
                graph_sha=digest(json.dumps([mod.edges,mod.peers]).encode()),
                held_rows=pin(ids[c][mask]), held_sources=pin(x.sources[mask]),
                held_count=int(mask.sum()), train_sources=pin(x.sources[~mask])))
    return dict(gamma=0, refs=g["refs"], members=g["members"], clients=details)


def run(root):
    folder = root/"g0_final"
    p = policy(M2)
    meta = folder/"FIT_INPUTS.json"
    contract = folder/"FIT_CONTRACT.json"
    require(json.loads(SPEC.read_bytes())["probe_fit_authorized"] is True, "fit permission closed")
    require(sha(meta)==p["bias"]["input_sha256"] and sha(contract)==p["bias"]["contract_sha256"],
            "fit contract")
    require(json.loads(meta.read_bytes())==json.loads(json.dumps(inputs(root))), "input mismatch")
    for rel, pin_sha in json.loads(contract.read_bytes())["sources"].items():
        require(digest((SPEC.parents[2]/rel).read_bytes().replace(b"\r\n",b"\n")) == pin_sha, rel)
    require(psutil.virtual_memory().percent<80, "insufficient memory")
    run_dir = folder/"once"
    run_dir.mkdir(exist_ok=False)
    proc = psutil.Process()
    times = {}
    starts = {}
    recorded = []
    names = {fn.__code__:fn.__name__ for fn in (
        graph.fit_one,graph.pooled_basis,graph.class_graph,graph.OuterFit.score,graph.ClassGraph.project,
        B.center_supported,B.match_rms,B.assert_bias)}
    def observe(frame, event, result):
        name = names.get(frame.f_code)
        if not name:
            return
        if event == "call":
            starts[name] = (time.perf_counter(), time.process_time())
            if name=="fit_one":
                require(len(recorded)<20, "fit limit")
        if event != "return" or name not in starts:
            return
        t0,c0 = starts.pop(name)
        rec = dict(wall_s=time.perf_counter()-t0,cpu_s=time.process_time()-c0)
        seq = times.setdefault(name, [])
        seq.append(rec)
        if result is None:
            return
        if name=="fit_one":
            for v in (result.params,result.mean,result.scale):
                require(np.isfinite(v).all(),"probe")
            k = len(recorded)
            path = run_dir/f"fold{k//4}_c{k%4}.npz"
            np.savez(path,mean=result.mean,scale=result.scale,params=result.params,classes=result.classes)
            recorded.append(dict(fold=k//4,client=k%4,sha256=sha(path),**rec))
        if name=="center_supported":
            np.save(run_dir/f"center_{len(seq)-1}.npy",result,allow_pickle=False)

    require(sys.getprofile() is None, "another profiler")
    tick, cpu = time.perf_counter(), time.process_time()
    sys.setprofile(observe)
    try:
        tables = approved_projection(*paths(root))
    finally:
        sys.setprofile(None)
        save(run_dir/"OBSERVED.json",dict(fits=recorded,times=times))
    require(len(recorded)==20 and len(tables)==4,"bank")
    write0, wc = time.perf_counter(), time.process_time()
    for c,table in enumerate(tables):
        path = run_dir/f"client_{c}.npz"
        with path.open("xb") as f:
            np.savez_compressed(f,**table)
    mem = proc.memory_info()
    save(run_dir/"COMPLETED.json",dict(write_wall=time.perf_counter()-write0,write_cpu=time.process_time()-wc,
        wall_s=time.perf_counter()-tick,cpu_s=time.process_time()-cpu,rss_bytes=mem.rss,
        peak_process_rss_bytes=getattr(mem,"peak_wset",None),system_percent_end=psutil.virtual_memory().percent,
        threads_blas=1,numpy=np.__version__,scipy=scipy.__version__,python=sys.version,
        authorized_spec_sha=sha(SPEC),contract=sha(contract),inputs=sha(meta),
        files={path.name:sha(path) for path in run_dir.iterdir()}))


if __name__=="__main__":
    require(__debug__ and sys.argv[1:]==["--approved-once"], "explicit single run required")
    run(Path("D:/ResearchProjects/FedPRIME-D2C/cle_v012_next_20261221"))
