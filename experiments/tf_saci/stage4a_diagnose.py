"""Finite fit-only OOF and frozen model diagnostics for CLE-HFL Stage 4A."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import spearmanr

from fedprime.data.loaders import _private_test_transform
from fedprime.models.factory import build_models, forward_logits
from scripts.analyze_cle_v2_factorial import load_state

from .audit_dev_sources import MAIN_PATH
from .cc_mix import mixed_forward
from .cc_mix_data import load_moderate
from .cc_mix_train import MODELS
from .gate0 import HERE, SPLIT, read_json, sha256, verify, write_json
from .pilot_data import load_aligned_cache


PROTOCOL = HERE / "stage4a_protocol.json"
OLD = "tf_saci_stage3_20261203"
EPS = 1e-12


def describe(x, weights=None):
    values = np.asarray(x, dtype=np.float64)
    good = np.isfinite(values)
    if not good.any():
        return {"n": 0}
    values = values[good]
    if weights is None:
        a, b, c = np.quantile(values, (.10, .50, .90))
        mean, std = values.mean(), values.std()
    else:
        weights = np.asarray(weights)[good]
        order = np.argsort(values, kind="stable")
        positions = np.cumsum(weights[order])
        a, b, c = values[order[np.searchsorted(positions, positions[-1]*np.array([.10,.50,.90]))]]
        mean = np.average(values, weights=weights)
        std = np.sqrt(np.average((values-mean)**2, weights=weights))
    return dict(n=int(good.sum()), mean=float(mean), median=float(b), std=float(std), p10=float(a), p90=float(c))


def centered(values):
    return values - values.mean(axis=1, keepdims=True)


def logprob(values):
    return values - logsumexp(values, axis=1, keepdims=True)


def oof_arrays(cache):
    y, folds, active, raw, bias = (cache[k] for k in ("labels","fold","active","raw","bias"))
    prior = np.full(raw.shape, -np.inf, dtype=np.float64)
    fold_rows={}
    for fold in np.unique(folds):
        held = folds == fold
        counts = np.bincount(y[~held], minlength=10)
        present = counts > 0
        if not np.all(active[held] == present) or not np.all(present[y[held]]):
            raise ValueError("OOF active columns differ from training-fold support")
        prior[np.ix_(held,present)] = np.log(counts[present]/counts.sum())
        fold_rows[int(fold)]={"train_counts":counts.tolist(),
                              "test_counts":np.bincount(y[held],minlength=10).tolist()}
    raw_masked=np.where(active,raw,-np.inf)
    raw_logp, fitted_logp = logprob(raw_masked), logprob(raw_masked + prior)
    if not np.array_equal(raw_masked.argmax(1),cache["prediction"]) or not np.array_equal(prior.argmax(1),cache["prior_prediction"]):
        raise ValueError("OOF classifier or majority decision did not reproduce")
    raw_mean=(raw*active).sum(axis=1,keepdims=True)/active.sum(axis=1,keepdims=True)
    np.testing.assert_allclose(bias,np.where(active,np.clip(raw-raw_mean,-3,3),0),atol=1e-6,rtol=0)
    row=np.arange(len(y))
    entropy=lambda p: -(np.exp(p)*np.where(np.isfinite(p),p,0)).sum(axis=1)
    return {
        "raw_hit":raw_masked.argmax(1)==y, "fitted_hit":fitted_logp.argmax(1)==y, "prior_hit":prior.argmax(1)==y,
        "raw_nll":-raw_logp[row,y], "fitted_nll":-fitted_logp[row,y], "prior_nll":-prior[row,y],
        "raw_norm":np.linalg.norm(raw,axis=1), "bias_centered_norm":np.linalg.norm(centered(bias),axis=1),
        "entropy_raw":entropy(raw_logp), "entropy_fitted":entropy(fitted_logp),
    }, fold_rows


def oof_stats(y, arrays, mask):
    if not mask.any():
        return {"n":0}
    counts=np.bincount(y[mask],minlength=10)
    classes=np.flatnonzero(counts)
    acc=lambda name: float(arrays[name][mask].mean())
    bal=lambda name: float(np.mean([arrays[name][mask & (y==c)].mean() for c in classes]))
    prior, fitted=acc("prior_nll"), acc("fitted_nll")
    return {
        "n":int(mask.sum()),"nonempty_classes":len(classes),"class_counts":counts.tolist(),
        "empirical_prior":(counts/counts.sum()).tolist(),"raw_accuracy":acc("raw_hit"),"fitted_accuracy":acc("fitted_hit"),
        "majority_prior_accuracy":acc("prior_hit"),"raw_balanced_accuracy":bal("raw_hit"),
        "prior_balanced_accuracy":bal("prior_hit"),"excess_accuracy":acc("raw_hit")-acc("prior_hit"),
        "raw_nll":acc("raw_nll"),"prior_nll":prior,"fitted_nll":fitted,
        "nll_gain":prior-fitted,"normalized_nll_gain":(prior-fitted)/(prior+EPS) if prior>EPS else None,
        **{metric:describe(arrays[metric][mask]) for metric in
           ("raw_norm","bias_centered_norm","entropy_raw","entropy_fitted")},
    }


def read_oof(local, protocol):
    assets=local/"tf_saci_gate0_verified_20261123"
    train=local/"tf_saci_gate1_pilot_20261125/openi_input_verified"
    main=local/MAIN_PATH
    meta=load_moderate(main)
    verify(assets/"FIT_MANIFEST.json",protocol["fit_manifest_sha256"])
    fit=read_json(assets/"FIT_MANIFEST.json")
    output, caches, aligned = {}, {}, {}
    verify(train/SPLIT,meta["strict_split"]["sha256"])
    with np.load(train/SPLIT,allow_pickle=False) as part:
        for gamma in ("gamma00","gamma09"):
            output[gamma]={}
            for c in range(4):
                directory=main/f"data/{gamma}/client_{c}"
                source_files=meta["conditions"][gamma]["clients"][str(c)]
                names=("train_labels.npy","train_source_indices.npy","train_is_corrupted.npy")
                for name in names:
                    verify(directory/name,source_files[name]["sha256"])
                y,sources,flags=(np.load(directory/n,allow_pickle=False) for n in names)
                rows=part[f"client_{c}_fit"]
                item=fit["records"][f"{gamma}_client{c}"]["scores"]["phi_tex"]
                asset=assets/item["file"]
                verify(asset,item["sha256"])
                ids, bias=load_aligned_cache(asset,rows,sources,y)
                if gamma=="gamma09":
                    verify(train/f"cache/client_{c}.npz",item["sha256"])
                    caches[c]=(ids,bias,sources,y)
                with np.load(asset,allow_pickle=False) as arrays:
                    fixed=(arrays["sample_ids"],arrays["source_ids"],arrays["labels"],arrays["fold"])
                    if gamma=="gamma00":
                        aligned[c]=fixed
                    elif not all(np.array_equal(x,z) for x,z in zip(aligned[c],fixed,strict=True)):
                        raise ValueError("Gamma comparison is not source/fold matched")
                    v, folded=oof_arrays(arrays)
                y=y[ids]
                present=np.ones(len(y),dtype=bool)
                scores={"asset_sha256":item["sha256"],
                    "aggregate":oof_stats(y,v,present),
                    "clean":oof_stats(y,v,~flags[ids]),
                    "corrupted":oof_stats(y,v,flags[ids]),
                    "by_class":{str(k):oof_stats(y,v,y==k) for k in range(10)},
                    "by_fold":{str(k):{**r,**oof_stats(y,v,fixed[3]==k)} for k,r in folded.items()}}
                output[gamma][str(c)]=scores
    return output,caches,train


def cosine(x,y,eps):
    denom=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
    return np.divide((x*y).sum(1),denom,out=np.full(len(x),np.nan),where=denom>eps).clip(-1,1)


def logit_diagnostic(z,b,y,settings,support):
    z,b=z.astype(float),b.astype(float)
    n=np.arange(len(y))
    eps,lamb=settings["eps"],settings["lambda"]
    tiny,large=settings["near_zero_centered_norm"],settings["large_relative_scale"]
    zc,bc=centered(z),centered(b)
    zn,bn=np.linalg.norm(zc,axis=1),np.linalg.norm(bc,axis=1)
    ratio=bn/(zn+eps)
    p,joint=(np.exp(logprob(x)) for x in (z,z+lamb*b))
    g,h=(x-np.eye(10)[y] for x in (p,joint))
    p_y,q_y=p[n,y],joint[n,y]
    rival=z.copy()
    rival[n,y]=-np.inf
    other=rival.argmax(1)
    margin=z[n,y]-z[n,other]
    adjusted=z+lamb*b
    adjusted_alt=adjusted.copy()
    adjusted_alt[n,y]=-np.inf
    offset=adjusted[n,y]-adjusted_alt.max(1)-margin
    values={
        "z_raw_l2":np.linalg.norm(z,axis=1),"z_centered_l2":zn,"z_class_std":z.std(1),
        "b_raw_l2":np.linalg.norm(b,axis=1),"b_centered_l2":bn,"raw_ratio":ratio,"R":lamb*ratio,
        "zb_cosine":cosine(zc,bc,eps),"margin_base":margin,"margin_change":offset,
        "margin_change_fixed_rival":lamb*(b[n,y]-b[n,other]),"p_y_base":p_y,"p_y_joint":q_y,
        "target_gradient_abs_base":1-p_y, "target_gradient_abs_joint":1-q_y,
        "target_gradient_abs_change":p_y-q_y,"gradient_norm_base":np.linalg.norm(g,axis=1),
        "gradient_norm_joint":np.linalg.norm(h,axis=1),"gradient_norm_change":np.linalg.norm(h,axis=1)-np.linalg.norm(g,axis=1),
        "gradient_cosine":cosine(g,h,eps),"gradient_delta_l2":np.linalg.norm(h-g,axis=1),
    }
    stats={"n":len(y),"class_counts":np.bincount(y,minlength=10).tolist(),
           "near_zero_z_fraction":float((zn<=tiny).mean()),"near_zero_b_fraction":float((bn<=tiny).mean()),
           "large_R_fraction":float((values["R"]>large).mean())}
    weights=1/np.bincount(y,minlength=10)[y]
    stats.update(empirical={k:describe(v) for k,v in values.items()},
                 class_balanced={k:describe(v,weights) for k,v in values.items()})
    tol=settings["gradient_change_tolerance"]
    groups={"all":np.ones(len(y),bool),"correct":z.argmax(1)==y,"wrong":z.argmax(1)!=y,
            "bias_prefers_y":b.argmax(1)==y,"bias_other":b.argmax(1)!=y,
            "low_fit_support":support[y]<settings["low_fit_class_support"],
            "sufficient_fit_support":support[y]>=settings["low_fit_class_support"]}
    stats["strata"]={}
    for name,mask in groups.items():
        changes=values["target_gradient_abs_change"][mask]
        stats["strata"][name]={"n":len(changes)}
        if changes.size:
            stats["strata"][name].update(target_abs_larger=float((changes>tol).mean()),
                target_abs_smaller=float((changes<-tol).mean()), target_abs_tied=float((np.abs(changes)<=tol).mean()),
                d_gradient_l2=describe(values["gradient_delta_l2"][mask]), R=describe(values["R"][mask]))
    stats["R_vs_gradient_delta_spearman"]=float(spearmanr(values["R"],values["gradient_delta_l2"]).statistic)
    return stats


def fixed_batches(local, protocol, caches):
    path=local/OLD/"FIT_LOGIT_PROBE.json"
    verify(path,protocol["fit_probe_sha256"])
    entries=read_json(path)["rows"]
    selected={}
    for c,(_,_,sources,labels) in caches.items():
        selected[c]=[]
        for batch in range(2):
            raw=[x for x in entries if x["client"]==c and x["batch"]==batch and not x["active"]]
            mix=[x for x in entries if x["client"]==c and x["batch"]==batch and x["active"]]
            if len(raw)!=64 or [x["row"] for x in raw]!=[x["row"] for x in mix]:
                raise ValueError("Unexpected Stage 3 fixed diagnostic batches")
            rows=np.array([x["row"] for x in raw])
            if not np.array_equal(sources[rows],[x["source"] for x in raw]) or not np.array_equal(labels[rows],[x["y"] for x in raw]):
                raise ValueError("Stage 3 fixed diagnostic source mismatch")
            selected[c].append((rows,[x["donor_index"] for x in mix],[x["keep"] for x in mix]))
    return selected


def backbone_digest(model):
    h=hashlib.sha256()
    for tensor in model.state_dict().values():
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def model_probe(local, protocol, caches, train, freeze, out):
    setting=protocol["model_diagnostic"]
    fixed=fixed_batches(local,protocol,caches)
    prep=_private_test_transform("cifar10")
    metrics, arrays, selections={}, {}, {}
    for c,(ids,bias,sources,all_labels) in caches.items():
        path=train/f"private/client_{c}/train_images.npy"
        verify(path,read_json(train/"TRAINING_INPUT.json")["files"][f"private/client_{c}/train_images.npy"])
        arr=np.load(path,allow_pickle=False,mmap_mode="r")
        rows=np.concatenate([shape[0] for shape in fixed[c]])
        if len(np.unique(rows))!=128 or not np.isin(rows,ids).all():
            raise ValueError("Fixed subset must contain 128 unique fit rows")
        bs=[torch.stack([prep(np.asarray(arr[int(r)]).copy()) for r in batch[0]]) for batch in fixed[c]]
        y=all_labels[rows]
        b=bias[np.searchsorted(ids,rows)]
        support=np.bincount(all_labels[ids],minlength=10)
        selections[str(c)]={"fit_rows":rows.tolist(),"source_ids":sources[rows].tolist(),"labels":y.tolist(),
                           "class_counts":np.bincount(y,minlength=10).tolist(),
                           "conditional_mix_batches":[{"donor":batch[1],"t":batch[2]} for batch in fixed[c]]}
        arrays.update({f"y_c{c}":y,f"b_c{c}":b,f"rows_c{c}":rows})
        for arm in setting["arms"]:
            model=build_models([MODELS[c]],10)[0]
            pin=freeze["arm_locks"][arm]
            name=f"client_{c}.pt"
            chk=Path(pin["checkpoint_root"])/name
            expected=pin["checkpoint_sha256_by_round"]["40"][name] if "checkpoint_sha256_by_round" in pin else pin["sha256"][name]
            verify(chk,expected)
            model.load_state_dict(load_state(chk),strict=True)
            model.eval()
            before=backbone_digest(model)
            arm_metrics=metrics.setdefault(arm,{})
            arm_metrics[str(c)]={"checkpoint":str(chk),"sha256":expected}
            for view in ("original","fixed_mix"):
                with torch.inference_mode():
                    logits=torch.cat([
                        forward_logits(model,x) if view=="original"
                        else mixed_forward(model,x,fixed[c][i][1],fixed[c][i][2],1e-6)
                        for i,x in enumerate(bs)]).cpu().numpy()
                if not np.isfinite(logits).all():
                    raise ValueError("Model diagnostic produced nonfinite logits")
                arrays[f"{arm}_{view}_c{c}"]=logits
                arm_metrics[str(c)][view]=logit_diagnostic(logits,b,y,setting,support)
            if before!=backbone_digest(model) or any(p.grad is not None for p in model.parameters()):
                raise ValueError("Frozen model was modified")
            arm_metrics[str(c)]["model_state_unchanged"]=True
            print(f"[fit logits] {arm} client {c}",flush=True)
    np.savez_compressed(out/"FIT_LOGITS.npz",**arrays)
    write_json(out/"FIT_SUBSET.json",selections)
    return metrics


def local_problems(results,oof):
    arms=("asymhfl_erm","asymhfl_pew_ber","ssa_poe","mixstyle_vanilla","ssa_mixstyle_naive")
    rows=results["rows"]
    gaps=np.array(rows[arms[-1]]["dsa_by_client"])-rows[arms[1]]["dsa_by_client"]
    zero={}
    accuracy={}
    for arm in arms:
        groups=rows[arm]["per_client_groups"][0]["class_operator"]
        zero[arm]={str(c):[int(k) for k,v in groups[str(c)].items() if v["correct"]==0] for c in range(10)}
        accuracy[arm]={k:{str(c):rows[arm][k][str(c)]["clients"][0] for c in range(10)}
                       for k in ("clean_by_class","corrupt_by_class")}
    old, new=zero[arms[2]], zero[arms[-1]]
    return {"c0_fit_counts":oof["gamma09"]["0"]["aggregate"]["class_counts"],"c0_zero_operator_ids":zero,
            "c0_accuracy_percent":accuracy,"per_client_dsa":{
                arm:rows[arm]["dsa_by_client"] for arm in arms},"naive_minus_ber_dsa":gaps.tolist(),
            "c3_remaining_gap_share":float(gaps[3]/gaps.sum()),
            "c0_new_zero":{k:sorted(set(new[k])-set(old[k])) for k in new},
            "c0_recovered_zero":{k:sorted(set(old[k])-set(new[k])) for k in new}}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    local=args.workspace.resolve()/"local_runs"
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    protocol=read_json(PROTOCOL)
    stage=local/OLD/"stage3_internal_dev"
    for f,key in (("DEV_RESULTS.json","stage3_results_sha256"),("DEV_FREEZE.json","stage3_freeze_sha256"),
                  ("DEV_VERIFICATION.json","stage3_verification_sha256")):
        verify(stage/f,protocol[key])
    oof,caches,train=read_oof(local,protocol)
    write_json(out/"OOF_DIAGNOSIS.json",oof)
    write_json(out/"C0_C3.json",local_problems(read_json(stage/"DEV_RESULTS.json"),oof))
    metrics=model_probe(local,protocol,caches,train,read_json(stage/"DEV_FREEZE.json"),out)
    write_json(out/"MODEL_LOGIT_DIAGNOSIS.json",metrics)
    write_json(out/"DIAGNOSTIC_MANIFEST.json",{"protocol_sha256":sha256(PROTOCOL),"files":{
        p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()}})


if __name__=="__main__":
    main()
