"""No fitting. Independent numerical replay from the single gamma-zero fit record."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"

import json
from pathlib import Path
import numpy as np
from scripts.audit_v012_gamma0 import B, M2, paths, policy, sha, check_bias, gamma0_inputs, pin, digest, inputs
from experiments.tf_saci.v012_next import SPEC


def read(p):
    return json.loads(p.read_bytes())


def energy(r, target, final, a, maximum, capped, zeros, n):
    e0, e1, e2 = r*r, (r*a)**2, final*final
    return dict(n=n,raw_rms=r,target_rms=target,actual_rms=final,abs_error=abs(final-target),
                a=a,effective_gain=final/r,capped=capped,cap_pct=100*capped/n,zeros=zeros,
                max_rms=maximum,headroom=maximum-target,mean_square_raw=e0,
                mean_square_scaled=e1,mean_square_final=e2,energy_reduction_pct=100*(1-e2/e1))


def verify(root):
    base=root/"g0_final"
    run=base/"once"
    cfg=policy(M2)
    contract=read(base/"FIT_CONTRACT.json")
    meta=read(base/"FIT_INPUTS.json")
    runlog=read(run/"COMPLETED.json")
    assert not read(SPEC)["probe_fit_authorized"]
    assert runlog["contract"]==sha(base/"FIT_CONTRACT.json")==cfg["bias"]["contract_sha256"]
    assert runlog["inputs"]==sha(base/"FIT_INPUTS.json")==cfg["bias"]["input_sha256"]
    assert sha(base/"ONE_TIME_SPEC.json")==runlog["authorized_spec_sha"]
    assert all(sha(run/k)==v for k,v in runlog["files"].items())
    assert json.loads(json.dumps(inputs(root)))==meta
    log=read(run/"OBSERVED.json")
    assert len(log["fits"])==20
    clients, ids=gamma0_inputs(*paths(root))
    results={}
    raw=[np.zeros((len(x.labels),10)) for x in clients]
    active=[np.zeros_like(z,dtype=bool) for z in raw]
    for fold in range(5):
        train=np.concatenate([x.features[x.folds!=fold] for x in clients])
        mu,sd=train.mean(0),train.std(0)
        weights=[]
        for c,x in enumerate(clients):
            with np.load(run/f"fold{fold}_c{c}.npz",allow_pickle=False) as q:
                np.testing.assert_allclose(q["mean"],mu,atol=1e-11,rtol=1e-11)
                np.testing.assert_allclose(q["scale"],np.where(sd>1e-10,sd,1),atol=1e-11,rtol=1e-11)
                np.testing.assert_array_equal(q["classes"],np.unique(x.labels[x.folds!=fold]))
                W=np.full((21,10),np.nan)
                W[:,q["classes"]]=q["params"]
                weights.append(W)
                mean,spread=q["mean"],q["scale"]
        cnt=np.stack([np.bincount(x.labels[x.folds!=fold],minlength=10) for x in clients])
        ok=cnt>=contract["min_class_training_rows"]
        for c,x in enumerate(clients):
            row=meta["clients"][str(c)]["by_fold"][fold]
            keep=x.folds==fold
            X=np.column_stack(((x.features[keep]-mean)/spread,np.ones(keep.sum())))
            evidence=[X@w for w in weights]
            nodes=np.flatnonzero(ok[c])
            edges=[]; peers=[]; rhs=[]
            for i,u in enumerate(nodes):
                for v in nodes[i+1:]:
                    others=[d for d in range(4) if d!=c and ok[d,u] and ok[d,v]]
                    if len(others)<contract["min_peers_per_edge"]:
                        continue
                    edges.append([int(u),int(v)])
                    peers.append(others)
                    rhs.append(evidence[c][:,u]-evidence[c][:,v]-
                               np.mean([evidence[d][:,u]-evidence[d][:,v] for d in others],axis=0))
            assert digest(json.dumps([edges,peers]).encode())==row["graph_sha"]
            incidence=np.array([np.eye(10)[u]-np.eye(10)[v] for u,v in edges])[:,nodes]
            assert np.linalg.matrix_rank(incidence)==len(nodes)-1
            z=np.linalg.lstsq(incidence,np.stack(rhs),rcond=None)[0].T
            raw[c][np.ix_(keep,nodes)]=z-z.mean(1,keepdims=True)
            active[c][np.ix_(keep,nodes)]=True
    for c,x in enumerate(clients):
        k=str(c)
        fb=~active[c][np.arange(len(x.labels)),x.labels]
        raw[c][fb]=0
        z=np.load(run/f"center_{c}.npy",allow_pickle=False)
        err=float(np.max(abs(z-raw[c])))
        assert err<1e-10
        f=run/f"client_{c}.npz"
        private=paths(root)[1]/f"client_{c}"
        with np.load(f,allow_pickle=False) as q:
            for key in q.files:
                assert not q[key].dtype.hasobject
            check_bias(q,c,ids[c],np.load(private/"train_source_indices.npy"),
                       np.load(private/"train_labels.npy"),cfg)
            np.testing.assert_array_equal(q["active"],active[c])
            b=q["bias"]
            a=float(q["scale"])
            ref=float(q["target_rms"])
            r=np.abs(z).max(1)
            gain=np.divide(B.SAFE_CAP,r,where=r>0,out=np.zeros_like(r))
            maximum=B.rms(z*gain[:,None])
            before=z*a
            clipped=(r>0)&(gain<a)
            expected=z*np.minimum(a,gain)[:,None]
            assert np.isfinite(before).all() and np.isfinite(expected).all()
            np.testing.assert_allclose(b,expected,atol=1e-13,rtol=0)
            assert maximum>ref and abs(maximum-float(q["feasible"]))<1e-10
            assert np.all(b[fb]==0) and np.all(b[~active[c]]==0)
            cap=int(clipped.sum())
            assert cap==int((np.abs(b).max(1)>=3.-1e-12).sum())
            met=energy(B.rms(z),ref,B.rms(b),a,maximum,cap,int((abs(b).max(1)==0).sum()),len(z))
            assert met["abs_error"]<=B.RMS_TOLERANCE
            met.update(fallback=int(fb.sum()),finite=True,independent_lstsq_max_error=err,
                       row_sum_max=float(abs(b.sum(1)).max()),abs_max=float(abs(b).max()),
                       squared_norm_before=float(np.square(before).sum()),squared_norm_after=float(np.square(b).sum()),
                       byte_size=f.stat().st_size,sha256=sha(f),bias_f64=digest(b.astype("<f8").tobytes()),
                       fit_identity=pin(np.stack([ids[c],x.sources,x.labels],axis=1)))
            assert met["fit_identity"]==cfg["fit"][k]["identity"]
            results[k]=met
    return results,meta,log,runlog


def history(stats,meta):
    # Reference only after gamma-zero validation. No historical bias array is opened.
    folder=SPEC.resolve().parents[3]/"tf_saci_cross_client_phase2a_20261210"
    old=folder/"full_acceptance_20261210"
    fn="PHASE2A_BIAS_STATISTICS.json"
    raw=folder/"PHASE2A_RAW_PROJECTION_ACCEPTANCE.json"
    assert sha(old/fn)==read(old/"PHASE2A_ARTIFACT_MANIFEST.json")["files"][fn]["sha256"]
    assert sha(raw)==read(SPEC.with_name("cross_client_phase2a_contract.json"))["raw_receipt_sha256"]
    prior=read(old/fn)
    folds=read(raw)["folds"]
    result={}
    for k, data in prior["bias"].items():
        ref=data["archived_a2_rms"]
        y=data["arms"]["m2"]
        n=data["fit_rows"]
        assert n==stats[k]["n"]
        m=energy(y["raw_supported_rms"],ref,y["rms"],y["scale"],y["max_feasible_rms"],
                 y["capped_rows"],y["zero_rows"],n)
        counts=[]
        for i,row in enumerate(meta["clients"][k]["by_fold"]):
            rec=folds[str(i)]
            assert rec["clients"][k]["nodes"]==row["nodes"]==prior["graph_by_fold"][str(i)][k]["nodes"]
            assert rec["training_counts_by_client_class"][int(k)]==row["train_counts"]
            counts.append(row["train_counts"])
        # Every fit sample occurs in exactly four outer-training splits.
        full=np.sum(counts,axis=0)//4
        assert full.sum()==n and np.array_equal(full*4,np.sum(counts,axis=0))
        m["fallback_from_counts"]=int(sum((full-np.asarray(r))[np.asarray(r)<20].sum() for r in counts))
        m["raw_energy_ratio_g0_over_g09"]=stats[k]["mean_square_raw"]/m["mean_square_raw"]
        result[k]=m
    return dict(stats_sha=sha(old/fn),raw_record_sha=sha(raw),clients=result,
                generation_wall_s=prior["elapsed_seconds"],per_stage_times=None,peak_rss=None,
                note="Historical aggregate receipts only. Energy via RMS squared. Fallback inferred from train counts. Same fold counts and nodes; no historical cache reuse.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    root=Path("D:/ResearchProjects/FedPRIME-D2C/cle_v012_next_20261221")
    stats,meta,log,runlog=verify(root)
    reference=history(stats,meta)
    with (root/"g0_final/VERIFIED.json").open("x",encoding="utf8") as f:
        json.dump(dict(clients=stats,history=reference),f,indent=2,allow_nan=False)
    print("Numerical audit complete")
