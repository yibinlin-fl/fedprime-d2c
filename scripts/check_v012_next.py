"""CPU-only V0.12 admission checks. No experiment or probe is constructed."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.tf_saci.v012_next import ARMS, JTT, M2, SPEC, policy, data_adapter, input_pins
from experiments.tf_saci.v012_g0_offline import gamma0_inputs, approved_projection
from experiments.tf_saci.v012_next_stats import difference_in_differences, validate_draws
from experiments.tf_saci.cross_client_phase3a_train import phase3_config
from experiments.tf_saci.cross_client_phase3a_preflight import digest_identity
from experiments.tf_saci.rahfl_budget_stats import history
from experiments.tf_saci.cr_btd import core_cost
from experiments.tf_saci import external_s1_stats as stats
from fedprime.methods.rahfl_asymhfl import AsymHFLExperiment
from fedprime.utils.env import seed_everything
from scripts import openi_v012_next_s1 as cloud


def read(path):
    return json.loads(path.read_bytes())


def hs(x):
    return hashlib.sha256(x).hexdigest()


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("unexpected acceptance")


def replay(root, arm, masks, directory, plan):
    directory.mkdir()
    conf = policy(arm)
    cfg = phase3_config(root,directory,arm,Path("unused"),"cpu")
    assert cfg["train"] == conf["schedule"] and cfg["checkpoints"]["save_rounds"] == [20,30]
    adapter = data_adapter(root,masks,conf,directory)
    private,audit,_ = adapter.loaders(cfg)
    hashes,ident,counts = {},[],[0]*4
    for c, loader in audit.items():
        for batch in loader:
            pass
        name = f"audit_trace_c{c}.jsonl"
        one = (directory/name).read_bytes().replace(b"\r\n",b"\n")
        assert len(one.splitlines()) == 6
        hashes[name] = hs(one*40)
    for rnd in range(40):
        for c,loader in enumerate(private):
            torch.empty((),dtype=torch.int64).random_(generator=loader.generator)
            it = iter(loader.batch_sampler)
            rows = np.asarray([next(it) for _ in range(64)])
            assert len(next(it)) == 64
            actual = np.asarray(loader.dataset.indices,dtype="<i8")[rows]
            first,view = actual[0],adapter.views[c]
            if arm == JTT:
                counts[c] += int(adapter.tables[c][1][rows].sum())
            seed_everything(20260909 + 1000003 + 10007*rnd + 101*c)
            imgs = torch.stack([view[int(i)][0] for i in first])
            yy = torch.as_tensor(view.labels[first],dtype=torch.long)
            writer = AsymHFLExperiment._build_local_batch_trace_fn(
                SimpleNamespace(output_dir=directory),round_idx=rnd,client_id=c)
            writer(batch_idx=0,images=imgs,labels=yy)
            sums = [hs(x.tobytes()) for x in [actual,first,np.stack(
                [first,view.sources[first],view.labels[first]]).astype("<i8")]]
            ident.append(dict(zip(("rows_sha256","first_rows_sha256","first_row_source_label_sha256"),sums)))
            view.rows.clear()
            if rnd == 0:
                z = torch.linspace(-1,1,640,dtype=torch.float32).reshape(64,10).requires_grad_()
                ids = (torch.from_numpy(first),torch.as_tensor(view.sources[first].astype(np.int64)))
                result = adapter.objective(c,z,yy,ids)
                loss = torch.nn.functional.cross_entropy(z,yy,reduction="none")
                w = torch.ones_like(loss)
                if arm == JTT:
                    w += 4*torch.tensor(adapter.tables[c][1][rows[0]],dtype=z.dtype)
                    reject(adapter.objective,c,z,yy,(ids[0],ids[1]+1))
                ref = (w*loss).sum()/w.sum()
                torch.testing.assert_close(result,ref)
                torch.testing.assert_close(torch.autograd.grad(result,z)[0],torch.autograd.grad(ref,z)[0])
    name = "local_batch_trace.jsonl"
    hashes[name] = cloud.lf(directory/name)
    assert counts == conf["expected_error_exposures"]
    assert digest_identity(ident) == plan["identity_digests"]
    assert all(conf["pairing"][k]==v for k,v in hashes.items())
    return dict(ident=digest_identity(ident),pixel_traces=hashes,hits=counts,
                rows=655360,transformed_first_batches=160,audit="one deterministic traversal x40",
                objective="synthetic CPU logits and gradients, four clients")


def check(l,d,work):
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    root = d/"cle_v012_next_20261221"
    parent = d/"cle_v012_external_s1_20261219"
    g = policy(ARMS[0])
    jt = policy(JTT)
    lock_info = {}
    for arm in ARMS:
        lock = cloud.lf(cloud.lock_path(arm))
        data,p = cloud.verify_sources(arm,lock)
        assert data["launch_authorized"] is False and p["status"]=="PROPOSAL_NOT_FROZEN"
        reject(cloud.authorize,["--arm",arm,"--source_lock_sha256",lock,"--confirm_full","true"])
        reject(cloud.verify_sources,arm,cloud.lf(cloud.lock_path(ARMS[(ARMS.index(arm)+1)%3])))
        lock_info[arm] = lock
    reject(approved_projection,None,None,None)
    assert g["pairing"] == policy(M2)["pairing"]
    assert {k for k in g["pairing"] if g["pairing"][k]!=jt["pairing"][k]} == set(g["gamma0"]["pixel_traces"])
    g0 = work/"gamma00"
    pack = root/"inputs"/g["gamma0"]["name"]
    cloud.unpack_g0(pack,g0,g)
    reject(input_pins,jt | {"gamma0":g["gamma0"]})
    features = l/"tf_saci_cross_client_p1_20261210"
    split = g0/"splits/strict_cle_v2_factorial_seed0_split0.npz"
    bank,ids = gamma0_inputs(features,g0/"private",split)
    from experiments.tf_saci.cross_client_phase2a import class_graph
    graphs = []
    for f in range(5):
        ct = np.stack([np.bincount(x.labels[x.folds!=f],minlength=10) for x in bank])
        graphs.append([class_graph(ct,c).nodes.tolist() for c in range(4)])
    fit = l/"tf_saci_gate0_verified_20261123"
    check_rows = []
    for c,x in enumerate(bank):
        pin = g["gamma0"]["refs"][str(c)]
        z = fit/f"gamma00_client{c}_phi_tex.npz"
        assert hs(z.read_bytes()) == pin["gate0_phi_tex"]
        with np.load(z,allow_pickle=False) as b:
            for k,arr in zip(["source_ids","sample_ids","labels","fold"],[x.sources,ids[c],x.labels,x.folds]):
                np.testing.assert_array_equal(b[k],arr)
            assert float(np.sqrt(np.square(b["bias"]).mean()))==pin["rms"]
        check_rows.append(len(x.labels))
    mask = jt["identification"]
    err = work/"errors"
    cloud.job.unpack_sidecar(parent/"inputs"/mask["file"],err,[f"client_{c}.u8" for c in range(4)],mask["sha256"])
    orig = l/"tf_saci_gate1_pilot_20261125"
    tr = orig/"openi_input_verified"
    init = l/"tf_saci_stage5a_20261208"/cloud.job.INIT_ARCHIVE
    hist = d/"phase3a_cloud_eval_20261212"
    files = [(pack,g["gamma0"]["sha256"]),(init,jt["training"]["initialization_archive_sha256"]),
             (orig/cloud.job.TRAIN_ARCHIVE,jt["training"]["input_archive_sha256"]),
             (hist/"inputs"/cloud.dev.DEV,jt["evaluation"]["dev_sha256"]),
             (parent/"inputs"/mask["file"],mask["sha256"])]
    for path,pin in files:
        cloud.job.verify(path,pin)
    plan = read(l/"tf_saci_stage5a_20261208/cpu_full_dataflow_plan/PLAN.json")
    traces = {arm:replay(data,arm,side,work/arm,plan) for arm,data,side in [
        (ARMS[0],g0,None),(JTT,tr,err)]}
    arms,raw = history(l.parent,hist)
    acc = read(hist/"analysis_seed1/ACCEPTANCE.json")
    ev = jt["evaluation"]
    prior = read(stats.tr.PRIOR/"GRID_DSA_DIAGNOSTIC.json")
    stats.tr.dev(l/"tf_saci_cc_mix_stage1_20261201/internal_dev",prior)
    assert {k:v["row_to_source_cell_sha256"] for k,v in acc["alignment"].items()} == ev["row_order"]
    ta = read(l/"tf_saci_cross_client_phase3a_20261211/PHASE3A_TRAINING_ACCEPTANCE.json")["training_arms"]
    assert ta["m0"]["checkpoints_sha256"]["20"] == mask["checkpoints"] and ta["m0"]["archive_sha256"]==mask["archive"]
    assert ta["m2"]["pairing_sha256"]==ta["m0"]["pairing_sha256"]==jt["pairing"]
    old = read(parent/"jtt_s1/analysis_v1/RESULTS.json")
    assert old["inference"]["row_order"] == ev["row_order"] and old["receipt"]["error_exposures"] == traces[JTT]["hits"]
    assert old["receipt"]["method"] == dict(name="jtt_batch_weighted",upweight=20)
    assert jt["fit"] == old["receipt"]["fit"] and jt["auxiliary"]==old["receipt"]["auxiliary"]
    assert jt["schedule"]==policy(M2)["schedule"]==g["schedule"]
    w = raw["source_multiplicities"]
    matrix = validate_draws(w)
    reject(validate_draws,w[::-1])
    test = {}
    for i,arm in enumerate(["m0","m2",ARMS[0],M2]):
        test[arm] = dict(arm=arm,gamma=.9 if i<2 else 0,source_ids=ev["source_ids"],row_order=ev["row_order"],
                         manifest=ev["manifest_sha256"],round=40,weights=w,dsa=[.2,.1,.15,.12][i],
                         dsa_draws=np.linspace(0,.1,2000)*[1,2,3,5][i])
    did = difference_in_differences(test)
    np.testing.assert_allclose(did["draws"],np.linspace(0,.1,2000),atol=1e-14)
    assert abs(did["estimate"]-.07)<1e-14
    test[M2]["row_order"]={}
    reject(difference_in_differences,test)
    costs = [sum(core_cost([160 if c!=i else 0 for c in range(4)]).values()) for i in range(4)]
    return dict(status="CPU_PREPARATION_ONLY",protocol_lf=cloud.lf(SPEC),closed_locks=lock_info,
                input_files=[dict(path=str(path),bytes=path.stat().st_size,sha256=pin) for path,pin in files],
                gamma0=read(root/"inputs/CHECK.json"),nodes=graphs,fit_rows=check_rows,
                cpu_replay=traces,ccrd="input and graph only; no probe fitting, bias, run or RMS feasibility claim",
                historical_alignment=acc["alignment"],matrix=matrix,paired_did="synthetic sign/draws OK; wrong order rejected",
                checks="sources and cross-lock refusal, locked offline fit, wrong gamma refused, historical M0/M2 draws, M0 R20 and JTT-20 masks verified",
                core_flops_range=[min(costs),sum(core_cost([160]*4).values())],
                stage1_and_identification=jt["auxiliary"],gpu_runs=0,main_models=0,probe_fits=0)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--storage",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    result = check(args.workspace/"local_runs",args.storage,args.out)
    with (args.out/"CHECKS.json").open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print("V0.12 CPU checks complete")
