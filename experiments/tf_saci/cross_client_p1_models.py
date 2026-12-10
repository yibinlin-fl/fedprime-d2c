"""Fit P1 on frozen outer-training folds. This module never uses corruption metadata."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp

METHODS = ("B0","B1","B2","B3","T1","T2")
MIN_ROWS = 20
NPEERS = 2


@dataclass
class Linear:
    mean: np.ndarray
    scale: np.ndarray
    classes: np.ndarray
    params: np.ndarray

    def evidence(self, x):
        out = np.full((len(x),10), np.nan)
        out[:, self.classes] = assign_basis(x, self.mean, self.scale) @ self.params
        return out


def center(x):
    return x-x.mean(axis=1,keepdims=True)


def scaler(x):
    spread = x.std(axis=0)
    return x.mean(axis=0), np.where(spread>1e-10,spread,1.0)


def assign_basis(x, mean, scale):
    return np.column_stack(((x-mean)/scale,np.ones(len(x))))


def fit_one(x, y, basis):
    counts = np.bincount(y,minlength=10)
    classes = np.flatnonzero(counts)
    target = np.searchsorted(classes,y)
    X = assign_basis(x,*basis)
    init = np.zeros((X.shape[1],len(classes)))
    row = np.arange(len(y))
    prior = np.log(counts[classes]/len(y))
    def loss(weights):
        a = weights.reshape(init.shape)
        z = X@a+prior
        norm = logsumexp(z,axis=1)
        nll = (norm-z[row,target]).mean()+0.005*np.square(a[:-1]).sum()
        grad = np.exp(z-norm[:,None])
        grad[row,target] -= 1
        grad = X.T@grad/len(y)
        grad[:-1] += 0.01*a[:-1]
        return nll,grad.ravel()
    fit = minimize(loss,init.ravel(),jac=True,method="L-BFGS-B",
                   options={"maxiter":600,"gtol":1e-7,"ftol":1e-11})
    if not fit.success:
        raise ValueError(f"P1 multinomial fit failed: {fit.message}")
    return Linear(*basis,classes,fit.x.reshape(init.shape))


def fit_bank(samples, fit_masks):
    x = [v["features"][m] for m,v in zip(fit_masks,samples,strict=True)]
    y = [v["labels"][m] for m,v in zip(fit_masks,samples,strict=True)]
    common = scaler(np.concatenate(x,axis=0))
    local = [fit_one(xx,yy,scaler(xx)) for xx,yy in zip(x,y,strict=True)]
    shared = [fit_one(xx,yy,common) for xx,yy in zip(x,y,strict=True)]
    return local, shared


def fold_masks(samples, fold, seed, gamma):
    outer = [v["fold"]!=fold for v in samples]
    subtrain, calibration = [], []
    for c,(v,tr) in enumerate(zip(samples,outer,strict=True)):
        rng = np.random.default_rng(np.random.SeedSequence([20261210,seed,gamma,fold,c]))
        recal = np.zeros(len(tr),bool)
        for label in np.unique(v["labels"][tr]):
            ids = np.flatnonzero(tr & (v["labels"]==label))
            recal[rng.permutation(ids)[:len(ids)//5]] = True
        subtrain.append(tr & ~recal)
        calibration.append(recal)
    return outer,subtrain,calibration


def contract(samples, outer, target, seed, gamma, fold):
    counts = np.array([np.bincount(v["labels"][m],minlength=10) for v,m in zip(samples,outer,strict=True)])
    operational = np.flatnonzero(counts[target]>=MIN_ROWS).tolist()
    peers_by_pair = {}
    for k,q in combinations(operational,2):
        peers_by_pair[k,q] = [d for d in range(4) if d!=target and min(counts[d,k],counts[d,q])>=MIN_ROWS]
    for n in range(len(operational),1,-1):
        valid = [c for c in combinations(operational,n)
                 if all(len(peers_by_pair[p])>=NPEERS for p in combinations(c,2))]
        if valid:
            clique = min(valid,key=lambda c:(-counts[target,list(c)].sum(),c))
            break
    else:
        raise ValueError(f"Insufficient simultaneous label support {seed}/{gamma}/{fold}/C{target}")
    permutations = {}
    for d in range(4):
        if d==target:
            continue
        reliable = np.flatnonzero(counts[d]>=MIN_ROWS)
        rng = np.random.default_rng(np.random.SeedSequence([20261210,7601,seed,gamma,fold,target,d]))
        permutations[d] = dict(zip(reliable.tolist(),rng.permutation(reliable).tolist(),strict=True))
    return {"clique":clique,"peers_by_pair":peers_by_pair,"permutations":permutations,"counts":counts}


def projected_scores(bank, x, client, plan):
    clq = list(plan["clique"])
    local, shared = bank
    # Transform historical active SSA evidence before the common-support restriction.
    ev0 = local[client].evidence(x)
    columns = local[client].classes
    ev0[:,columns] = np.clip(center(ev0[:,columns]),-3,3)
    ev = [m.evidence(x) for m in shared]
    assert np.isfinite(ev0[:,clq]).all() and np.isfinite(ev[client][:,clq]).all()
    pair = np.zeros((len(x),len(clq),len(clq)))
    local_pairs = ev[client][:,clq,None]-ev[client][:,None,clq]
    matrices = {m:pair.copy() for m in ("T1","T2","B3")}
    for i,j in combinations(range(len(clq)),2):
        k,q = clq[i],clq[j]
        peers = plan["peers_by_pair"][k,q]
        aligned = np.stack([ev[p][:,k]-ev[p][:,q] for p in peers],axis=1)
        perm = plan["permutations"]
        shuffled = np.stack([ev[p][:,perm[p][k]]-ev[p][:,perm[p][q]] for p in peers],axis=1)
        assert np.isfinite(aligned).all() and np.isfinite(shuffled).all()
        agg = {"T1":aligned.mean(axis=1),"T2":np.median(aligned,axis=1),"B3":shuffled.mean(axis=1)}
        for m,peer in agg.items():
            values = local_pairs[:,i,j]-peer
            matrices[m][:,i,j] = values
            matrices[m][:,j,i] = -values
    B0 = ev0[:,clq]
    matrices["B0"] = B0[:,:,None]-B0[:,None,:]
    matrices["B1"] = local_pairs
    return {k:v.mean(axis=2) for k,v in matrices.items()},matrices,ev0,ev[client]


def match_scale(bank, features, client, plan):
    z,_,_,_ = projected_scores(bank,features,client,plan)
    return float(np.sqrt(np.square(z["T1"]).sum()/np.square(z["B1"]).sum()))


def evaluate_bank(bank, x, client, plan, scale):
    z,p,b0,b1 = projected_scores(bank,x,client,plan)
    z["B2"] = scale*z["B1"]
    p["B2"] = scale*p["B1"]
    assert 0<scale<np.inf
    return z,p,b0,b1


def class_prior(labels, mask, clique):
    counts = np.bincount(labels[mask],minlength=10)[list(clique)]
    assert (counts>0).all()
    return np.log(counts/counts.sum())


def calibrate(bank, index, sample, plan, subtrain, cal):
    y = sample["labels"]
    clique = np.asarray(plan["clique"])
    vals = sample["features"]
    calib = cal & np.isin(y,clique)
    assert calib.any()
    scale = match_scale(bank,vals[subtrain],index,plan)
    logits,_,_,_ = evaluate_bank(bank,vals[calib],index,plan,scale)
    prior = class_prior(y,subtrain,clique)
    target = np.searchsorted(clique,y[calib])
    row = np.arange(len(target))
    def calibrate_method(z):
        def nll(beta):
            logits = beta*z+prior
            return float(np.mean(logsumexp(logits,axis=1)-logits[row,target]))
        res = minimize_scalar(nll,bounds=(0.001,100),method="bounded",options={"xatol":1e-8})
        if not res.success:
            raise ValueError("Inner calibration failed")
        return {"inverse_temperature":float(res.x),"inner_calibration_n":len(target),
                "inner_calibrated_nll":float(res.fun)}
    return {m:calibrate_method(logits[m]) for m in METHODS}
