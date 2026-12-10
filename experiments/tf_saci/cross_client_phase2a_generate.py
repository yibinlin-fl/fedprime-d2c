"""Generate and independently verify Phase 2A's M1/M2 CPU bias caches."""
import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from .cross_client_phase2a import fit_outer_fold
from .cross_client_phase2a_audit import P1_FINGERPRINTS, P1_RESULTS, load_fit, sha
from .cross_client_phase2a_bias import ARMS, CONTRACT, apply_scale, assert_bias, center_supported, match_rms, rms, verify_cache
from .cross_client_p1_assets import DATA_SHA
from .cross_client_p1 import auc


def read(path, expected=None):
    sha(path, expected)
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def mean(a):
    return float(np.mean(a)) if len(a) else None


def pin(path):
    return {"path":str(path), "sha256":sha(path), "bytes":path.stat().st_size}


def alternate_features(p1, clients, row_ids, pins):
    out = []
    for k, c in enumerate(clients):
        p = pins["groups"]["0"][str(k)]["gamma00"]
        path = p1/p["rebuilt_file"]
        sha(path, p["rebuilt_sha256"])
        with np.load(path, allow_pickle=False) as cache:
            for key, value in (("labels",c.labels),("fold",c.folds),("sources",c.sources),("rows",row_ids[k])):
                np.testing.assert_array_equal(cache[key], value)
            out.append(cache["features"])
    return out


def graph_diagnostics(graph, margins, projected, y):
    error = margins-projected@graph.incidence.T
    l2 = np.linalg.norm(error, axis=1)
    total = np.linalg.norm(margins)
    B = graph.incidence
    spectrum = np.linalg.eigvalsh(B.T@B)
    degree = np.sum(np.abs(B),axis=0).astype(int)
    idx={edge:i for i,edge in enumerate(graph.edges)}
    triangles = [(idx[a,b],idx[b,c],idx[a,c]) for a,b,c in itertools.combinations(graph.nodes.tolist(),3)
                 if (a,b) in idx and (a,c) in idx and (b,c) in idx]
    closure = np.stack([margins[:,i]+margins[:,j]-margins[:,k] for i,j,k in triangles],axis=1) if triangles else None
    return {"degree_by_class":dict(zip(map(str,graph.nodes), degree.tolist(), strict=True)),
            "weakest_classes_by_degree":graph.nodes[degree==degree.min()].tolist(),
            "l2_error_by_true_class":{str(k):mean(l2[y==k]) for k in graph.nodes},
            "lambda2":float(spectrum[1]),"laplacian_condition_number_positive_spectrum":float(spectrum[-1]/spectrum[1]),
            "cycle_space_dimension":int(len(graph.edges)-len(graph.nodes)+1),
            "cycle_projection_relative_residual":float(np.linalg.norm(error)/total) if total else None,
            "edge_residual_rms":rms(error),"triangle_count":len(triangles),
            "triangle_closure_rms":rms(closure) if closure is not None else None}


def project_views(clients, alternate, rows, old, raw_dir, p1_scores):
    shapes=[(len(c.labels),10) for c in clients]
    graph_support=[np.zeros(s,bool) for s in shapes]
    clique_support=[np.zeros(s,bool) for s in shapes]
    raw={name:[[np.zeros(s) for s in shapes] for _ in range(2)] for name in (*ARMS,"phase1_t1")}
    stats={}
    for f in range(5):
        fitted=fit_outer_fold(clients,f)
        prior=old["folds"][str(f)]
        np.testing.assert_array_equal(fitted.train_counts,prior["training_counts_by_client_class"])
        by_client={}
        for k,c in enumerate(clients):
            held=c.folds==f
            g=fitted.graphs[k]
            clique=p1_scores["folds"]["gamma09"][str(f)][str(k)]["clique"]
            idxs={e:i for i,e in enumerate(g.edges)}
            graph_support[k][np.ix_(held,g.nodes)]=True
            clique_support[k][np.ix_(held,clique)]=True
            node_pair=np.array([np.where(g.nodes==cat)[0][0] for cat in clique])
            record=prior["clients"][str(k)]
            original=raw_dir/record["raw_projection"]
            sha(original,record["raw_projection_sha256"])
            with np.load(original,allow_pickle=False) as archived:
                np.testing.assert_array_equal(archived["heldout_rows"],rows[k][held])
                np.testing.assert_array_equal(archived["source_ids"],c.sources[held])
                np.testing.assert_array_equal(archived["node_ids"],g.nodes)
                np.testing.assert_array_equal(archived["ordered_edges"],g.edges)
                raw_archive=(archived["edge_margins"],archived["node_scores"])
            for view,x in enumerate((alternate[k][held],c.features[held])):
                local=fitted.models[k].evidence(x)[:,g.nodes]
                local_projection=g.project(local@g.incidence.T)
                np.testing.assert_allclose(local_projection, local-local.mean(axis=1,keepdims=True), atol=1e-10,rtol=0)
                margins, u=fitted.score(k,x)
                if view==1:
                    np.testing.assert_array_equal(margins,raw_archive[0])
                    np.testing.assert_array_equal(u,raw_archive[1])
                    margins,u=raw_archive
                    by_client[str(k)]={**graph_diagnostics(g,margins,u,c.labels[held]),"nodes":g.nodes.tolist(),
                                       "edges":g.edges,"peers":g.peers,"heldout_rows":int(held.sum()),
                                       "max_abs_m1_centered_logit_recovery":float(np.max(np.abs(
                                           local_projection-(local-local.mean(axis=1,keepdims=True)))))}
                raw["m1"][view][k][np.ix_(held,g.nodes)]=local_projection
                raw["m2"][view][k][np.ix_(held,g.nodes)]=u
                old_u=np.zeros((len(x),len(clique)))
                for i,j in itertools.combinations(range(len(clique)),2):
                    vals=margins[:,idxs[clique[i],clique[j]]] / len(clique)
                    old_u[:,i]+=vals
                    old_u[:,j]-=vals
                raw["phase1_t1"][view][k][np.ix_(held,clique)]=old_u
                if len(clique)==len(g.nodes):
                    np.testing.assert_allclose(old_u, u[:,node_pair],atol=1e-10,rtol=0)
        stats[str(f)]=by_client
    return raw,graph_support,clique_support,stats


def grad_summary(b1,b2,y,select):
    # All arms share the exactly uniform (zero) synthetic base logit on each row.
    if not select.any():
        return {"n":0}
    p=softmax(0.5*b1[select],axis=1)
    q=softmax(0.5*b2[select],axis=1)
    labels=y[select]
    row=np.arange(len(labels))
    return {"n":len(labels),"baseline":"zero synthetic logits",
            "mean_l2_m1_minus_ce":mean(np.linalg.norm(p-0.1,axis=1)),
            "mean_l2_m2_minus_ce":mean(np.linalg.norm(q-0.1,axis=1)),
            "mean_l2_m2_minus_m1":mean(np.linalg.norm(q-p,axis=1)),
            "mean_correct_class_gradient_shift_m1":mean(p[row,labels]-0.1),
            "mean_correct_class_gradient_shift_m2":mean(q[row,labels]-0.1)}


def binding_targets(op, table, names):
    by_op={v:int(k) for k,v in table.items()}
    return np.array([by_op.get(names.get(int(v)),-1) for v in op],dtype=int)


def score_arrays(bias, source, support, y, target, op_changed, subset):
    i=np.arange(len(y))
    valid=subset & support[i,y]
    logits=np.where(support,bias,-np.inf)
    y_valid=y[valid]
    scored=logits[valid]
    ba=mean(np.array([np.mean(scored[y_valid==k].argmax(1)==k) for k in np.unique(y_valid)]))
    gain=np.log(support[valid].sum(1))-(logsumexp(scored,axis=1)-scored[np.arange(len(scored)),y_valid])
    u=subset & (target>=0) & support[i,np.maximum(target,0)] & support[i,y]
    bound=target[u]==y[u]
    supported_cols=support[u].sum(1)
    stat=(bias[u,target[u]]*supported_cols-np.where(support[u],bias[u],0.).sum(1))/(supported_cols-1)
    wrong=u & (target!=y)
    margins=bias[wrong,target[wrong]]-bias[wrong,y[wrong]]
    pair=wrong & op_changed
    a=bias[pair,target[pair]]-bias[pair,y[pair]]
    b=source[pair,target[pair]]-source[pair,y[pair]]
    return {"rows":int(subset.sum()),"supported_rows":int(valid.sum()),
            "balanced_accuracy":ba,"uncalibrated_nll_gain_vs_uniform_nats":mean(gain),
            "bound_unbound_auroc":auc(stat,bound),"bound_n":int(bound.sum()),"unbound_n":int(wrong.sum()),
            "unbound_wrong_above_truth":mean(margins>0),"wrong_class_margin_mean":mean(margins),
            "paired_changed_operator_n":int(pair.sum()),"paired_wrong_margin_delta":mean(a-b),
            "paired_wrong_margin_win":mean((a>b)+0.5*(a==b))}


def regression(p1, meta, clients, raw, final, graph_support, clique_support):
    result={}
    names={v:k for k,v in meta["operator_ids"].items()}
    for k,c in enumerate(clients):
        op,sev=[],[]
        for gamma in ("gamma00","gamma09"):
            with np.load(p1/f"s0_c{k}_{gamma}.npz",allow_pickle=False) as a:
                op.append(a["operator"])
                sev.append(a["severity"])
        np.testing.assert_array_equal(sev[0],sev[1])
        target=binding_targets(op[1],meta["binding_map"][str(k)],names)
        changed=(op[0]!=op[1]) & (sev[1]>0)
        condition={"clean":(0,sev[0]==0),"ordinary_corruption":(0,sev[0]>0),
                   "bound_corruption":(1,sev[1]>0)}
        if k==3:
            for cat,name in ((2,"shot_noise"),(5,"frost")):
                condition[f"class{cat}/clean"]=(0,(sev[0]==0)&(c.labels==cat))
                condition[f"class{cat}/ordinary"]=(0,(sev[0]>0)&(c.labels==cat))
                condition[f"class{cat}/all_bound_view"]=(1,(sev[1]>0)&(c.labels==cat))
                condition[name]=(1,op[1]==meta["operator_ids"][name])
                condition[f"class{cat}/{name}"]=(1,(c.labels==cat)&(op[1]==meta["operator_ids"][name]))
        old=[]
        for a in raw["phase1_t1"]:
            old.append(a[k])
        methods={"phase1_clique_raw":(old,clique_support[k]),
                 "graph_m2_raw_on_clique":([x[k] for x in raw["m2"]],clique_support[k]),
                 "m1_on_clique":([x[k] for x in final["m1"]],clique_support[k]),
                 "m2_on_clique":([x[k] for x in final["m2"]],clique_support[k]),
                 **{m:([x[k] for x in final[m]],graph_support[k]) for m in ARMS}}
        slices={}
        for key,(view,subset) in condition.items():
            # Actual operators are used only here for outcome stratification.
            observed_target=target if view==1 else binding_targets(op[0],meta["binding_map"][str(k)],names)
            slices[key]={m:score_arrays(a[view],a[1-view],support,c.labels,observed_target,changed,subset)
                         for m,(a,support) in methods.items()}
        q=np.arange(len(c.labels))
        fresh=graph_support[k][q,c.labels]&~clique_support[k][q,c.labels]
        recovery={}
        for label in np.unique(c.labels[fresh]):
            select=fresh&(c.labels==label)
            recovery[str(label)]={"n":int(select.sum()),**{
                m:{"true_class_bias_mean":mean(final[m][1][k][select,label]),
                   "bias_rms":rms(final[m][1][k][select]),
                   "bias_max_abs":float(np.max(np.abs(final[m][1][k][select])))}
                for m in ARMS},
                "gradients":grad_summary(final["m1"][1][k],final["m2"][1][k],c.labels,select)}
        fallback=~graph_support[k][q,c.labels]
        result[str(k)]={"slices":slices,"clique_true_class_rows":int(clique_support[k][q,c.labels].sum()),
                        "graph_true_class_rows":int(graph_support[k][q,c.labels].sum()),
                        "newly_recovered":recovery,
                        "gradients":{"full_fit":grad_summary(final["m1"][1][k],final["m2"][1][k],c.labels,~np.zeros(len(q),bool)),
                                     "fallback":grad_summary(final["m1"][1][k],final["m2"][1][k],c.labels,fallback)}}
    return result


def generate(workspace, p1, raw_dir, out):
    started=perf_counter()
    cfg=read(CONTRACT)
    clients, rows, inputs=load_fit(p1)
    p1_replay=read(p1/"INPUT_FINGERPRINTS.json",P1_FINGERPRINTS)["replays"][0]
    p1_records=read(p1/"CROSS_CLIENT_P1_RESULTS.json",P1_RESULTS)["results"]["0"]
    old=read(raw_dir/"PHASE2A_RAW_PROJECTION_ACCEPTANCE.json",cfg["raw_receipt_sha256"])
    if old["status"]!="RAW_PROJECTION_ACCEPTED":
        raise ValueError("Missing prior raw-projection acceptance")
    alternate=alternate_features(p1,clients,rows,p1_replay)
    source_manifest=workspace/"local_runs/tf_saci_stage4a_r_20261207/DATA_MANIFEST.json"
    metadata=read(source_manifest,DATA_SHA)
    raw,support,clique,graphs=project_views(clients,alternate,rows,old,raw_dir,p1_records)

    historical_root=workspace/"local_runs/tf_saci_gate1_pilot_20261125/openi_input_verified"
    a2_manifest=historical_root/"TRAINING_INPUT.json"
    a2=read(a2_manifest,"f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1")
    final={m:[[],[]] for m in ARMS}
    statistics={}
    for k,c in enumerate(clients):
        path=historical_root/f"cache/client_{k}.npz"
        old_pin=a2["files"][f"cache/client_{k}.npz"]
        sha(path,old_pin)
        if old_pin!=inputs[str(k)]["original_oof_sha256"]:
            raise ValueError("A2 trained on a different OOF asset")
        inputs[str(k)]["a2_exact_training_cache"]=pin(path)
        inputs[str(k)]["gamma00_scoring_only"]=pin(p1/p1_replay["groups"]["0"][str(k)]["gamma00"]["rebuilt_file"])
        with np.load(path,allow_pickle=False) as a:
            ref=a["bias"]
        target=rms(ref)
        record={"archived_a2_rms":target,"fit_rows":len(c.labels),"arms":{}}
        for m in ARMS:
            center=[center_supported(raw[m][v][k],support[k],c.labels) for v in range(2)]
            bias,scale,max_rms=match_rms(center[1],target)
            assert_bias(bias,support[k],c.labels,target)
            alt=apply_scale(center[0],scale)
            assert_bias(alt,support[k],c.labels)
            final[m][0].append(alt)
            final[m][1].append(bias)
            row_max=np.abs(bias).max(1)
            record["arms"][m]={"rms":rms(bias),"raw_supported_rms":rms(center[1]),"max_feasible_rms":max_rms,
                              "scale":scale,"mean":float(bias.mean()),"max_abs":float(row_max.max()),
                              "max_abs_row_sum":float(np.max(np.abs(bias.sum(1)))),
                              "capped_rows":int(np.sum(row_max>=3.-1e-12)),"zero_rows":int(np.sum(row_max==0))}
        statistics[str(k)]=record
    reg=regression(p1,metadata,clients,raw,final,support,clique)
    out.mkdir(parents=True,exist_ok=False)
    fp=out/"PHASE2A_INPUT_FINGERPRINTS.json"
    write(fp,{"contract":pin(CONTRACT),"phase1_fingerprints_sha256":P1_FINGERPRINTS,
              "phase1_results_sha256":P1_RESULTS,"phase1_exact_oof_replay_count":16,
              "phase4ar_data_manifest":pin(source_manifest),"raw_projection_receipt":pin(raw_dir/"PHASE2A_RAW_PROJECTION_ACCEPTANCE.json"),
              "a2_training_manifest":pin(a2_manifest),"clients":inputs})
    fingerprint=sha(fp)
    files={}
    for m in ARMS:
        (out/m).mkdir()
        for k,c in enumerate(clients):
            arrays={"arm":np.asarray(m),"client_id":np.asarray(k),"sample_ids":rows[k],"source_ids":c.sources,
                    "labels":c.labels,"fold":c.folds,"active":support[k],"bias":final[m][1][k],
                    "contract_sha256":np.asarray(sha(CONTRACT)),"input_fingerprints_sha256":np.asarray(fingerprint),
                    "target_rms":np.asarray(statistics[str(k)]["archived_a2_rms"])}
            dest=out/m/f"client_{k}.npz"
            with dest.open("xb") as f:
                np.savez_compressed(f,**arrays)
            with np.load(dest,allow_pickle=False) as a:
                verify_cache(a,arm=m,client=k,sample_ids=rows[k],source_ids=c.sources,labels=c.labels,
                             contract_sha=sha(CONTRACT),input_fingerprints_sha=fingerprint)
            files[f"{m}/{dest.name}"]=pin(dest)
    write(out/"PHASE2A_BIAS_STATISTICS.json",{"bias":statistics,"graph_by_fold":graphs,"regression":reg,
                                            "regression_scope":"Seed 0 fit only, gamma09 trained probes, gamma00 scored only",
                                            "elapsed_seconds":perf_counter()-started})
    write(out/"PHASE2A_CACHE_RECEIPT.json",{"status":"FROZEN_M1_M2_BIAS_BUILT","contract_sha256":sha(CONTRACT),
                                           "input_fingerprints_sha256":fingerprint,"caches":files})
    print(f"Saved eight verified 10-class caches and fit-only diagnostics in {perf_counter()-started:.2f} s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--p1-output",type=Path,required=True)
    p.add_argument("--raw-projection",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        generate(a.workspace,a.p1_output,a.raw_projection,a.output)
