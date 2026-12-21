"""Offline gamma=0 candidate only. No CLI. Returns tables to a future approved packager."""
import hashlib
import json

import numpy as np

from .v012_next import SPEC, M2, require, policy


def gamma0_inputs(features, private, split):
    """No binding, augmentation metadata or audit pixels enter the bank."""
    from .cross_client_phase2a import FitClient, validate_partition
    p = policy(M2)
    clients = []
    rows = []
    pins = p["gamma0"]["members"]
    def verify(path, pin):
        require(hashlib.sha256(path.read_bytes()).hexdigest()==pin, "gamma0 input digest")
    verify(split,pins["splits/strict_cle_v2_factorial_seed0_split0.npz"])
    with np.load(split,allow_pickle=False) as parts:
        for c in range(4):
            ids = parts[f"client_{c}_fit"]
            ref = p["gamma0"]["refs"][str(c)]
            path = features/f"s0_c{c}_gamma00.npz"
            verify(path,ref["features"])
            def read(name):
                filename = "train_"+name+".npy"
                source = private/f"client_{c}"/filename
                verify(source,pins[f"private/client_{c}/"+filename])
                return np.load(source,allow_pickle=False)[ids]
            with np.load(path,allow_pickle=False) as z:
                require(np.array_equal(z["rows"],ids) and np.array_equal(z["sources"],read("source_indices"))
                        and np.array_equal(z["labels"],read("labels")), "fit identity")
                clients.append(FitClient(z["features"],z["labels"],z["fold"],z["sources"]))
                rows.append(ids)
    validate_partition(tuple(clients))
    return tuple(clients),rows


def approved_projection(features, private, split):
    """Only after separate approval of gamma0 scale, inputs, contract and CPU fit."""
    spec = json.loads(SPEC.read_bytes())
    bias = spec["arms"][M2]["bias"]
    require(spec["probe_fit_authorized"] is True and bias["contract_sha256"]
            and bias["input_sha256"], "LOCKED: gamma0 OOF and RMS not approved")
    from .cross_client_phase2a import fit_outer_fold
    from .cross_client_phase2a_bias import center_supported, match_rms, assert_bias
    from threadpoolctl import threadpool_limits

    clients,rows = gamma0_inputs(features,private,split)
    raw = [np.zeros((len(c.labels),10)) for c in clients]
    support = [np.zeros_like(z,dtype=bool) for z in raw]
    with threadpool_limits(limits=1):
        for f in range(5):
            bank = fit_outer_fold(clients,f)
            for c,x in enumerate(clients):
                held = x.folds==f
                ix = np.ix_(held,bank.graphs[c].nodes)
                raw[c][ix] = bank.score(c,x.features[held])[1]
                support[c][ix] = True
    tables = []
    for c,x in enumerate(clients):
        target = spec["gamma0"]["refs"][str(c)]["rms"]
        z = center_supported(raw[c],support[c],x.labels)
        b,scale,feasible = match_rms(z,target)
        assert_bias(b,support[c],x.labels,target)
        tables.append(dict(arm=M2,client_id=c,contract_sha256=bias["contract_sha256"],
                           input_fingerprints_sha256=bias["input_sha256"],sample_ids=rows[c],
                           source_ids=x.sources,labels=x.labels,active=support[c],fold=x.folds,
                           bias=b,target_rms=target,scale=scale,feasible=feasible))
    return tables
