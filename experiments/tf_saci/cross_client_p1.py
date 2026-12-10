"""Run fit-only cross-client P1 and the frozen source-paired statistical assessment."""
import argparse
import itertools
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from .cross_client_p1_assets import DATA_SHA, GAMMAS, PROTOCOL, read, sha, write
from .cross_client_p1_models import (METHODS, calibrate, center, class_prior, contract, evaluate_bank,
                                     fit_bank, fold_masks, match_scale)

FIELDS = ("hit","calibrated_hit","nll","prior_nll","norm","correct_margin","binding_score",
          "binding_top1","factual_pair","counterpart_pair","gamma09_reference_pair")


def mean(a):
    return float(np.mean(a)) if len(a) else None


def auc(values,y):
    if y.all() or not y.any():
        return None
    ranks=rankdata(values)
    n=int(y.sum())
    return float((ranks[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def finite(v):
    return float(v) if np.isfinite(v) else None


def scores_arrays(n):
    return {m:{k:np.full(n,np.nan) for k in FIELDS} for m in METHODS}


def evaluate_rows(z, pair, left, plan, labels, target, other_target, idx, out, local,
                  calibration, prior):
    """Mapping/heldout labels enter after all candidate logits and pair scores have been computed."""
    cats=np.asarray(plan["clique"])
    y=labels[idx]
    supported=np.isin(y,cats)
    r=np.flatnonzero(supported)
    truth=np.searchsorted(cats,y[r])
    k=target[idx]
    directional=supported & np.isin(k,cats)
    u=np.flatnonzero(directional)
    directions=np.searchsorted(cats,k[u])
    true_pair=np.searchsorted(cats,y[u])
    rival=other_target[idx]
    v=np.flatnonzero(supported & np.isin(rival,cats))
    alt=np.searchsorted(cats,rival[v])
    vtruth=np.searchsorted(cats,y[v])
    peer_counts = np.full(len(idx),-1)
    for a,b in itertools.combinations(range(10),2):
        selected = ((k==a)&(y==b))|((k==b)&(y==a))
        peer_counts[selected] = len(plan["peers_by_pair"].get((a,b),[]))
    for kname, x in zip(("B0","B1"),local,strict=True):
        local_labels=np.flatnonzero(plan["counts"][out["client"]]>0)
        available=np.isin(y,local_labels)
        out["local_only"][kname][idx[available]] = local_labels[x[available][:,local_labels].argmax(axis=1)]==y[available]
    out["common"][idx] = supported
    out["supported_target"][idx] = directional
    out["peer_counts"][idx] = peer_counts
    for m in METHODS:
        p = z[m]
        pred=p.argmax(axis=1)
        pp=p[r]*calibration[m]["inverse_temperature"]+prior
        wrong=p[r].copy()
        wrong[np.arange(len(truth)),truth]=-np.inf
        a=out["scores"][m]
        a["hit"][idx[r]] = pred[r]==truth
        a["calibrated_hit"][idx[r]] = pp.argmax(1)==truth
        a["nll"][idx[r]] = logsumexp(pp,axis=1)-pp[np.arange(len(truth)),truth]
        a["prior_nll"][idx[r]] = -prior[truth]
        a["norm"][idx[r]] = np.linalg.norm(p[r],axis=1)
        a["correct_margin"][idx[r]] = p[r,truth]-wrong.max(axis=1)
        a["binding_score"][idx[u]] = p[u,directions]*len(cats)/(len(cats)-1)
        a["binding_top1"][idx[u]] = pred[u]==directions
        a["factual_pair"][idx[u]] = pair[m][u,directions,true_pair]
        a["counterpart_pair"][idx[u]] = left[m][u,directions,true_pair]
        a["gamma09_reference_pair"][idx[v]] = pair[m][v,alt,vtruth]


def get_truth(client,condition,metadata):
    b = metadata["binding_map"][str(client)]
    return np.array([{metadata["operator_ids"][v]:int(k) for k,v in b.items()}.get(int(op),-1)
                     for op in condition["operator"]],dtype=np.int64)


def outcome(client,n):
    return {"client":client,"common":np.zeros(n,bool),"supported_target":np.zeros(n,bool),
            "peer_counts":np.full(n,-1),"scores":scores_arrays(n),
            "local_only":{k:np.full(n,np.nan) for k in ("B0","B1")}}


def fit_seed(seed,out,proof,metadata):
    data, original, qualified = [], [], []
    for g,name in enumerate(GAMMAS):
        by_client,orig = [],[]
        for c in range(4):
            pin=proof["groups"][str(seed)][str(c)][name]
            path=out/pin["rebuilt_file"]
            sha(path,pin["rebuilt_sha256"])
            with np.load(path,allow_pickle=False) as package:
                by_client.append(dict(package))
            source=Path(pin["original_cache"])
            sha(source,pin["original_sha256"])
            with np.load(source,allow_pickle=False) as archive:
                orig.append(archive["bias"])
        data.append(by_client)
        original.append(orig)
        qualified.append([get_truth(c,d,metadata) for c,d in enumerate(by_client)])
    for a,b in zip(*data,strict=True):
        for key in ("labels","fold","sources","rows","severity"):
            np.testing.assert_array_equal(a[key],b[key])
        np.testing.assert_array_equal(a["features"][a["severity"]==0],b["features"][b["severity"]==0])
    all_out = [[[outcome(c,len(d["labels"])) for c,d in enumerate(data[0])] for _ in GAMMAS] for _ in GAMMAS]
    proof_folds={}
    for gamma in range(2):
        samples = [{k:d[k] for k in ("features","labels","fold")} for d in data[gamma]]
        proof_folds[GAMMAS[gamma]]={}
        for fold in range(5):
            tr,inner,cal=fold_masks(samples,fold,seed,gamma)
            inner_bank=fit_bank(samples,inner)
            bank=fit_bank(samples,tr)
            rec={}
            for c,d in enumerate(samples):
                plan=contract(samples,tr,c,seed,gamma,fold)
                calibrations=calibrate(inner_bank,c,d,plan,inner[c],cal[c])
                cats=np.asarray(plan["clique"])
                factor=match_scale(bank,d["features"][tr[c]],c,plan)
                prior=class_prior(d["labels"],tr[c],cats)
                idx=np.flatnonzero(~tr[c])
                values=[evaluate_bank(bank,data[v][c]["features"][idx],c,plan,factor) for v in range(2)]
                # Preserve the original exact diagonal B0 evidence instead of rediscovering those scores.
                zz, mm, _, _ = values[gamma]
                old = original[gamma][c][idx]
                unclipped=old[:,cats]
                zz["B0"]=center(unclipped)
                mm["B0"]=unclipped[:,:,None]-unclipped[:,None,:]
                for view,(z,p,b0,b1) in enumerate(values):
                    chosen_target=qualified[view][c]
                    fixed_target=qualified[1][c]
                    evaluate_rows(z,p,values[1-view][1],plan,d["labels"],chosen_target,fixed_target,
                                  idx,all_out[gamma][view][c],(b0,b1),calibrations,prior)
                rec[str(c)]={"clique":cats.tolist(),"training_rows_by_client_class":plan["counts"].tolist(),
                             "peers_by_pair":{f"{k}/{q}":v for (k,q),v in plan["peers_by_pair"].items()},
                             "B3_permutations":{str(k):v for k,v in plan["permutations"].items()},
                             "B2_scale":factor,"calibration":calibrations}
            proof_folds[GAMMAS[gamma]][str(fold)]=rec
            print(f"P1 seed {seed}, training {GAMMAS[gamma]}, fold {fold} complete",flush=True)
    return data,qualified,all_out,proof_folds


def groups_for_client(client,meta,plan_folds,d,target,out):
    y=d["labels"]
    severity=d["severity"]
    op=d["operator"]
    bound=(target==y)&(severity>0)
    unbound=(target>=0)&(target!=y)&(severity>0)
    eligible=out["supported_target"]&(severity>0)
    bmap=meta["binding_map"]
    collision=np.full(len(y),"not_applicable",dtype="<U24")
    positive=np.full(len(y),-1,dtype=np.int8)
    reverse=positive.copy()
    for f,fold in plan_folds.items():
        rec=fold[str(client)]
        local=(d["fold"]==int(f))&unbound
        for k,t in set(zip(target[local].tolist(),y[local].tolist())):
            rows=local & (target==k) & (y==t)
            peers=rec["peers_by_pair"].get(f"{min(k,t)}/{max(k,t)}",[])
            if len(peers)<2:
                collision[rows]="insufficient_peers"
                continue
            if not out["supported_target"][rows].all():
                collision[rows]="outside_common_clique"
                continue
            g=bmap[str(client)][str(k)]
            pl=sum(bmap[str(d)][str(k)]==g for d in peers)
            rv=sum(bmap[str(d)][str(t)]==g for d in peers)
            positive[rows]=pl
            reverse[rows]=rv
            collision[rows]="same_and_reverse" if pl and rv else "same_direction" if pl else "reverse_only" if rv else "no_collision"
    return y,severity,op,bound,unbound,eligible,collision,positive,reverse


def multiclass(values, labels, mask):
    if not mask.any():
        return None
    class_ids=np.unique(labels[mask])
    ba=lambda a: float(np.mean([a[mask & (labels==k)].mean() for k in class_ids]))
    a={k:mean(values[k][mask]) for k in ("hit","calibrated_hit","nll","prior_nll","norm","correct_margin")}
    return {"accuracy":a["hit"],"balanced_accuracy":ba(values["hit"]),
            "calibrated_balanced_accuracy":ba(values["calibrated_hit"]),"calibrated_nll":a["nll"],"prior_nll":a["prior_nll"],
            "calibrated_nll_gain":a["prior_nll"]-a["nll"],"mean_centered_norm":a["norm"],
            "mean_correct_margin":a["correct_margin"]}


def pair_stats(a, unbound, changed):
    u=unbound
    v=u&changed
    margins=a["factual_pair"][u]
    before=a["counterpart_pair"][v]
    after=a["factual_pair"][v]
    n=len(before)
    return {"n":int(u.sum()),"wrong_target_above_truth":mean(margins>0),
            "wrong_target_top1":mean(a["binding_top1"][u]),"wrong_target_margin":mean(margins),
            "paired_n":n,"paired_changed_operator_win":mean((after>before)+0.5*(after==before)),
            "paired_changed_operator_margin_delta":mean(after-before),
            "paired_changed_operator_marginal_auroc":auc(np.r_[after,before],np.r_[np.ones(n,bool),np.zeros(n,bool)]) if n else None}


def slice_result(masks, out, select, changed, scores=METHODS):
    y,severity,op,bound,unbound,eligible,collision,positive,reverse=masks
    local=select&out["common"]
    dirn=select&eligible
    attempts=select&unbound
    pair=attempts&eligible
    records={}
    for m in scores:
        a=out["scores"][m]
        records[m]={"multiclass":multiclass(a,y,local),
                    "bound_unbound_auroc":auc(a["binding_score"][dirn],bound[dirn]) if dirn.any() else None,
                    "unbound":pair_stats(a,pair,changed)}
    local_only={}
    for m,a in out["local_only"].items():
        mask=select & ~out["common"] & np.isfinite(a)
        local_only[m]={"n":int(mask.sum()),"accuracy":mean(a[mask]),
                       "balanced_accuracy":mean(np.array([a[mask&(y==k)].mean() for k in np.unique(y[mask])]))}
    return {"n":int(select.sum()),"common_n":int(local.sum()),"common_class_counts":np.bincount(y[local],minlength=10).tolist(),
            "bound_n":int((select&bound).sum()),"unbound_n":int(attempts.sum()),
            "unbound_pair_n":int(pair.sum()),"supported_bound_n":int((dirn&bound).sum()),
            "unassigned_operator_n":int((select & (severity>0)&~(bound|unbound)).sum()),
            "local_only_outside_common":local_only,"scores":records}


def slice_tables(client, masks,d, other_d,target,out):
    y,sev,op,bound,unbound,eligible,collision,positive,reverse=masks
    changed=(op!=other_d["operator"])&(sev>0)
    segments={"all":np.ones(len(y),bool),"clean":sev==0,"corrupted":sev>0}
    segments.update({f"severity/{k}":sev==k for k in range(1,6)})
    segments.update({f"class/{k}":y==k for k in range(10)})
    segments.update({f"class/{k}/severity/{s}":(y==k)&(sev==s) for k in range(10) for s in range(6)})
    segments.update({f"operator/{k}":op==k for k in np.unique(op[sev>0])})
    segments.update({f"collision/{k}":collision==k for k in ("same_and_reverse","same_direction","reverse_only",
                                                             "no_collision","insufficient_peers","outside_common_clique")})
    summary={k:slice_result(masks,out,sel,changed) for k,sel in segments.items()}
    cells={}
    for t,k,g in sorted(set(zip(y[unbound].tolist(),target[unbound].tolist(),op[unbound].tolist()))):
        filt=unbound&(y==t)&(target==k)&(op==g)
        counts={name:int(np.sum(filt&(collision==name))) for name in np.unique(collision[filt])}
        q=positive[filt&eligible]; r=reverse[filt&eligible]
        pack=slice_result(masks,out,filt,changed)
        cells[f"{t}/{k}/{g}"]={"true_class":t,"mapped_class":k,"operator_id":g,
                              "collision_by_row":counts,"peer_count_hist":np.bincount(out["peer_counts"][filt],minlength=4).tolist(),
                              "mean_same_direction_peers":mean(q),"mean_reverse_peers":mean(r),**pack}
    return {"slices":summary,"unbound_cells_true_target_operator":cells}


def matched_2x2(c,data,target,all_out):
    one=data[1][c]
    zero=data[0][c]
    eligible=(target[1][c]!=one["labels"])&(target[1][c]>=0)&(one["operator"]!=zero["operator"])&(one["severity"]>0)
    res={}
    for name in METHODS:
        arrays=[all_out[g][v][c]["scores"][name]["gamma09_reference_pair"] for g,v in itertools.product(range(2),repeat=2)]
        e=eligible & np.logical_and.reduce([np.isfinite(a) for a in arrays])
        a,b,c0,d=(v[e] for v in arrays)
        res[name]={"n":int(e.sum()),"cell_order":["fit0_view0","fit0_view09","fit09_view0","fit09_view09"],
                   "mean_margins":[mean(v) for v in (a,b,c0,d)],"input_effect_fit0":mean(b-a),
                   "input_effect_fit09":mean(d-c0),"training_effect_view0":mean(c0-a),
                   "training_effect_view09":mean(d-b),"difference_in_differences":mean((d-c0)-(b-a)),
                   "input_effect_fit09_win":mean((d>c0)+0.5*(d==c0))}
    return res


def estimate(values, weights):
    denom=weights.sum(axis=1)
    return np.divide(weights@values,denom,out=np.full(len(denom),np.nan),where=denom>0)


def auc_draws(values,bound,weights):
    if not bound.any() or bound.all():
        return np.full(len(weights),np.nan)
    pos=np.argsort(values,kind="stable")
    values=values[pos]
    b=bound[pos]
    starts=np.r_[0,np.flatnonzero(np.diff(values))+1]
    output=[]
    for chunk in np.array_split(weights,20):
        w=chunk[:,pos]
        p=np.add.reduceat(w*b,starts,axis=1)
        q=np.add.reduceat(w*~b,starts,axis=1)
        denom=p.sum(axis=1)*q.sum(axis=1)
        value=(p*(np.cumsum(q,axis=1)-q*0.5)).sum(axis=1)
        output.extend(np.divide(value,denom,out=np.full(len(denom),np.nan),where=denom>0))
    return np.asarray(output)


def bootstrap_one(seed,client,masks,out,d0,d1):
    labels,sev,op,bound,unbound,eligible,_,_,_=masks
    rng=np.random.default_rng(np.random.SeedSequence([20261211,seed,client]))
    n=len(labels)
    W=np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(1000)]).astype(np.uint16)
    W=np.concatenate([np.ones((1,n),np.uint16),W])
    clean=(sev==0)&out["common"]
    valid=eligible & (sev>0)
    paired=unbound&valid&(d0["operator"]!=d1["operator"])
    clean_classes=[clean&(labels==k) for k in np.unique(labels[clean])]
    return {m:{
        "clean_balanced_accuracy":np.mean([estimate(a["hit"][k],W[:,k].astype(float)) for k in clean_classes],axis=0),
        "clean_calibrated_nll_gain":estimate((a["prior_nll"]-a["nll"])[clean],W[:,clean].astype(float)),
        "bound_unbound_auroc":auc_draws(a["binding_score"][valid],bound[valid],W[:,valid]),
        "unbound_paired_win":estimate(((a["factual_pair"]>a["counterpart_pair"])+
                                     .5*(a["factual_pair"]==a["counterpart_pair"]))[paired],W[:,paired].astype(float)),
        "unbound_paired_margin_delta":estimate((a["factual_pair"]-a["counterpart_pair"])[paired],W[:,paired].astype(float)),
    } for m,a in out["scores"].items()}


def intervals(draws):
    def summarize(x):
        y=x[1:][np.isfinite(x[1:])]
        return {"point":finite(x[0]),"resampling_ci95":np.quantile(y,[.025,.975]).tolist() if len(y) else None,
                "finite_draws":len(y)}
    main={m:{k:summarize(a) for k,a in rows.items()} for m,rows in draws.items()}
    contrasts={}
    for a,b in (("T1","B1"),("T1","B2"),("T1","B3"),("T2","B1"),("T2","B3"),("B1","B0")):
        contrasts[f"{a}-{b}"]={k:summarize(draws[a][k]-draws[b][k]) for k in main[a]}
    return {"absolute":main,"contrasts":contrasts}


def run(workspace,out):
    start=perf_counter()
    meta=read(workspace/"local_runs/tf_saci_stage4a_r_20261207/DATA_MANIFEST.json",DATA_SHA)
    config=read(PROTOCOL)
    proofs=[read(out/f"INPUT_FINGERPRINTS_SEED{s}.json") for s in (0,1)]
    for s,proof in enumerate(proofs):
        assert proof["partitions"]==[s] and proof["status"]=="HISTORICAL_OOF_REPRODUCED"
        assert proof["frozen_protocol_sha256"]==sha(PROTOCOL)
    input_provenance={"replays":proofs,"protocol_sha256":sha(PROTOCOL),"scorer_sha256":sha(Path(__file__)),
                      "models_sha256":sha(Path(__file__).with_name("cross_client_p1_models.py")),
                      "environment":{"python":platform.python_version(),"numpy":np.__version__,"threads":1}}
    results={}
    for seed,proof in enumerate(proofs):
        data,target,output,folds=fit_seed(seed,out,proof,meta)
        slices={}
        for g,v in itertools.product(range(2),repeat=2):
            records={}
            for c in range(4):
                d,other=data[v][c],data[1-v][c]
                current=output[g][v][c]
                masks=groups_for_client(c,meta,folds[GAMMAS[g]],d,target[v][c],current)
                records[str(c)]=slice_tables(c,masks,d,other,target[v][c],current)
            slices[f"train_{GAMMAS[g]}_view_{GAMMAS[v]}"]=records
        draws={}
        for c in range(4):
            d,other=data[1][c],data[0][c]
            current=output[1][1][c]
            masks=groups_for_client(c,meta,folds[GAMMAS[1]],d,target[1][c],current)
            draws[c]=bootstrap_one(seed,c,masks,current,other,d)
        avg={m:{k:np.mean(np.stack([draws[c][m][k] for c in range(4)]),axis=0)
                for k in draws[0][m]} for m in METHODS}
        combo={str(c):matched_2x2(c,data,target,output) for c in range(4)}
        results[str(seed)]={"slices":slices,"folds":folds,"fixed_gamma09_unbound_2x2":combo,
                            "primary_macro_client":intervals(avg),
                            "primary_by_client":{str(c):intervals(d) for c,d in draws.items()}}
        print(f"Seed {seed} P1 coverage, 2x2 scoring and bootstrap complete",flush=True)
    write(out/"INPUT_FINGERPRINTS.json",input_provenance)
    write(out/"CROSS_CLIENT_P1_RESULTS.json",{"status":"EXPLORATORY_COMPLETE","protocol":config,"results":results,
                                              "input_fingerprints_sha256":sha(out/"INPUT_FINGERPRINTS.json"),
                                              "metric_scope":"Primary macro averages four clients' statistics; slices show per-client estimates.",
                                              "wall_seconds":perf_counter()-start})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        run(a.workspace,a.output)
