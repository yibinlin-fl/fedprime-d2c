"""CPU-only fixtures, no production prediction files or network calls."""
import hashlib
import json
import tarfile
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.tf_saci import cross_client_phase3b_decision as rules
from experiments.tf_saci import stage5a_dev_inference as dev
from experiments.tf_saci.cross_client_phase2a import class_graph
from experiments.tf_saci.cross_client_phase3b import (
    ARM, POLICY, canonical, permutation_bank, residual, verify_map, lf,
)
from experiments.tf_saci.cross_client_phase3b_audit import MAP_SHA
from experiments.tf_saci.cross_client_phase3b_train import B3Data
from scripts import openi_tf_saci_phase3b_entry as job

torch.set_num_threads(1)


def graphs():
    counts = np.full((4,10),20)
    counts[0,5] = counts[1,7:] = counts[2,2] = 19
    return [class_graph(counts,k) for k in range(4)]


def test_formal_map_and_50_independent_draws():
    g = graphs()
    t = next(permutation_bank(g))
    assert hashlib.sha256(canonical(t)).hexdigest() == MAP_SHA
    bank = list(permutation_bank(g,True))
    assert len(bank) == 50 and t not in bank
    for m in [t,*bank]:
        verify_map(m,g)


@pytest.mark.parametrize("bad", [0,5,9])
def test_reject_fixed_unreliable_or_repeated(bad):
    g = graphs()
    t = next(permutation_bank(g))
    t["0"]["0"] = bad
    with pytest.raises(ValueError):
        verify_map(t,g)


def test_peer_columns_across_targets_rows_and_folds():
    group = graphs()
    t = next(permutation_bank(group))
    for f in range(5):
        scores = np.random.default_rng(f).normal(size=(4,6,10))
        for g in group:
            scores[g.client,:,np.setdiff1d(np.arange(10),g.nodes)] = np.nan
        for g in group:
            actual = residual(g,scores,t)
            for h,((i,j),peers) in enumerate(zip(g.edges,g.peers,strict=True)):
                mean = np.mean([scores[k,:,t[str(k)][str(i)]] - scores[k,:,t[str(k)][str(j)]]
                                for k in peers],axis=0)
                np.testing.assert_array_equal(actual[:,h],scores[g.client,:,i]-scores[g.client,:,j]-mean)


def test_private_hook_and_bad_id():
    data = B3Data.__new__(B3Data)
    ids = torch.arange(64)
    y = ids % 10
    z = torch.zeros(64,10,requires_grad=True)
    b = torch.linspace(-1,1,10).repeat(64,1)
    b[0] = 0
    data.tables = {0:dict(sample_ids=ids.numpy(),source_ids=ids.numpy(),labels=y.numpy(),bias=b.numpy())}
    data.loss_rows,data.backward_calls = {},{}
    loss = data.task_loss(0,0)(z,y,(ids,ids),0,None)
    loss.backward()
    assert data.backward_calls[0] == 1 and data.loss_rows[0] == [ids.tolist()]
    torch.testing.assert_close(z.grad, (torch.softmax(.5*b,-1)-torch.nn.functional.one_hot(y,10))/64)
    with pytest.raises(ValueError):
        data.objective(0,z,y,(ids,ids+1))


def pair(d=0, lo=-.001, hi=.001, u=0, lower=0, upper=1, client=0):
    util = dict(delta=u,source_bootstrap_95=[lower,upper])
    return dict(dsa=dict(delta=d,source_bootstrap_95=[lo,hi]),clean=util,mixed=util,
                per_client_intervals={k:[dict(source_bootstrap_95=[-7,client])]*4 for k in rules.UTIL})


def run_test(main,control=None,single=None,technical=True):
    return rules.decide(main,control or pair(-.01),single or pair(),pair(-.01,u=1),
                        pair(-.02),technical_pass=technical)


def test_paths_inclusive_and_strict():
    assert rules.paths(pair(-.005,-.007,-1e-8,-.5))["A"]
    assert not rules.paths(pair(-.005,-.007,0,-.5))["A"]
    assert not rules.paths(pair(-.005,-.007,-.001,-.50001))["A"]
    assert rules.paths(pair(hi=.002,u=.8,lower=.0001))["B"]
    assert not rules.paths(pair(hi=.002,u=.8,lower=0))["B"]
    assert not rules.paths(pair(hi=.00201,u=.8,lower=.0001))["B"]


def test_tiers():
    result = rules.prospective_m0(pair(-.010,-.010,-.009,-1))
    assert result["tier1"] and not result["tier2_dsa"]
    assert rules.prospective_m0(pair(lo=-.00999))["tier2_dsa"]
    assert not any(rules.severe(pair(u=-2,lower=-4,upper=-1,client=-5)).values())
    assert not any(rules.severe(pair(u=-3,lower=-4,upper=0)).values())
    assert rules.severe(pair(u=-2.001,lower=-4,upper=-.01))["clean_pooled"]
    assert rules.severe(pair(client=-5.001))["mixed_clients"]


@pytest.mark.parametrize("control,state", [
    (pair(-.01),"ATTRIBUTION_SUPPORT"), (pair(-.009999),"INCONCLUSIVE_HOLD"),
    (pair(0),"INCONCLUSIVE_HOLD"),(pair(-.01,client=-6),"INCONCLUSIVE_HOLD")])
def test_quality_flags(control,state):
    assert run_test(pair(-.005,-.01,-.002),control)["decision"] == state


def test_reverse_necessity_and_conflicts():
    assert run_test(pair(lo=.002,hi=.004))["decision"] == "INCONCLUSIVE_HOLD"
    assert run_test(pair(lo=.00201,hi=.004))["decision"] == "ATTRIBUTION_WEAKENED"
    assert run_test(pair(.005,.001,.01))["reverse"]["A"]
    assert run_test(pair(lo=-.002,u=-.8,lower=-1,upper=-.001))["reverse"]["B"]
    challenge = pair(-.01,-.013,-.008,1)
    assert run_test(pair(),single=challenge)["decision"] == "ATTRIBUTION_WEAKENED"
    assert rules.verdict(True,False,True) == "INCONCLUSIVE_HOLD"
    assert run_test(pair(-.01,-.012,-.009),technical=False)["decision"] == "TECHNICAL_HOLD"
    assert run_test(pair(np.nan))["decision"] == "TECHNICAL_HOLD"
    assert run_test(pair(hi=-.1))["decision"] == "TECHNICAL_HOLD"


def test_synthetic_draws_and_comparison(tmp_path,monkeypatch):
    from experiments.tf_saci.stage5a_dev_metrics import score
    from experiments.tf_saci.cross_client_phase2b_evaluate import stratified_dsa
    rng = np.random.default_rng(20261201)
    idx = rng.integers(1000,size=(2000,1000))
    path = tmp_path/"fake.npz"
    np.savez(path,source_multiplicities=np.stack([np.bincount(x,minlength=1000) for x in idx]))
    with pytest.raises(ValueError):
        rules.paired_weights(path)
    monkeypatch.setitem(POLICY["evaluation"],"draws_file_sha256",job.sha(path))
    w = rules.paired_weights(path)
    assert w.shape == (2000,1000)
    labels = np.arange(1000)%10
    binding = np.tile(np.arange(10),(4,1))
    probs = np.full((4,1000,15,10),.1,np.float32)
    ok = np.ones((4,1000),bool)
    obs = score(probs,ok,np.tile(ok[:,:,None],(1,1,15)),labels,list(map(str,range(15))),binding,w,
                SimpleNamespace(observe=lambda:None),draw_block=64)
    part = stratified_dsa(probs,labels,binding,np.full((4,15,1000),"no_collision"),w)
    arms = dict.fromkeys(("m0","m1","m2",ARM),obs)
    result = rules.paired_results(arms,dict.fromkeys(arms,part),technical_pass=True)
    assert result["decision"] == "INCONCLUSIVE_HOLD" and len(result["comparisons"]) == 6
    json.dumps(result,allow_nan=False)


def test_locked_and_environment():
    assert job.check_lock(lf(job.LOCK))["launch_authorized"] is False
    with pytest.raises(ValueError):
        job.check_lock("wrong")
    env = dict(POLICY["environment_except_uuid"],gpu_uuid="new")
    job.check_env(env)
    with pytest.raises(ValueError):
        job.check_env(dict(env,torch="wrong"))


@pytest.mark.parametrize("drift",[False,True])
def test_entry_synthetic_recovery_and_inference(tmp_path,monkeypatch,drift):
    env = dict(POLICY["environment_except_uuid"],gpu_uuid="fake")
    sent = []
    def train(root,*args):
        out = root/"results"/ARM
        (out/"checkpoints").mkdir(parents=True)
        pins = dict(POLICY["training_pairing"])
        if drift:
            pins["public_trace.jsonl"] = "wrong"
        for c in range(4):
            file = out/f"checkpoints/client_{c}.pt"
            file.write_bytes(bytes([c]))
            pins["checkpoints/"+file.name] = job.sha(file)
        return dict(artifacts_sha256=pins,environment=env,rounds=40,elapsed_before_pack_seconds=1,
                    source_lock_sha256=lf(job.LOCK))
    def predict(work,views,pins,mode,dest):
        assert "recovery_outputs.tar.gz" in sent[0]
        target = dest/ARM
        target.mkdir()
        out = {}
        for ck,sha in pins[mode]["models"][ARM]["endpoints"].items():
            assert job.sha(work/ARM/ck) == sha
            f = target/(ck[:-3]+".npz")
            np.savez(f,synthetic=[0])
            out[f.name] = job.sha(f)
        return {ARM:out}
    (tmp_path/job.DEV).write_bytes(b"dummy")
    monkeypatch.setitem(POLICY["evaluation"],"dev_sha256",job.sha(tmp_path/job.DEV))
    monkeypatch.setattr(job,"train",train)
    monkeypatch.setattr(job,"environment",lambda *_:env)
    monkeypatch.setattr(job,"upload",lambda _,paths:sent.extend(p.name for p in paths))
    monkeypatch.setattr(job,"prepare_views",lambda *_:{k:SimpleNamespace(labels=range(n))
                         for k,n in zip(("clean","corrupted","grid"),[1000,15000,15000])})
    monkeypatch.setattr(job,"predict",predict)
    monkeypatch.setattr(job,"isolated_infer",job.infer)
    args = tmp_path,SimpleNamespace(dataset_path=tmp_path),lf(job.LOCK),time.monotonic()
    if drift:
        with pytest.raises(ValueError,match="Unpaired"):
            job.run(*args)
        assert any(x.endswith("_HOLD.json") for x in sent)
        assert not any("predictions" in x for x in sent)
    else:
        job.run(*args)
        with tarfile.open(tmp_path/f"{job.PREFIX}_predictions.tar.gz") as tar:
            assert len(tar.getnames()) == 5


def test_batch_order_and_remainder(monkeypatch):
    def batch(torch,model,images,*args):
        assert torch.is_inference_mode_enabled() and len(images) <= 64
        return np.eye(10,dtype=np.float32)[images%10]
    monkeypatch.setattr(dev,"probability_batch",batch)
    x = np.arange(75)
    view = SimpleNamespace(labels=x%10,images=x,row_to_source_cell=x[::-1],width=15)
    res = dev.evaluate_client(torch,None,dict(grid=view,corrupted=view),64,None,None,
                              SimpleNamespace(observe=lambda *_:None),probe=False)
    assert res["corrupted"].all()
    np.testing.assert_array_equal(res["grid"].argmax(-1).flatten(),x[::-1]%10)


def test_training_mounts_and_compute_contract(tmp_path,monkeypatch):
    """Run the real training wrapper and finish() with a synthetic producer, no models."""
    from experiments.tf_saci import cross_client_phase3b_train as train
    from experiments.tf_saci import ssa_mixstyle_data
    mounts = tmp_path/"mounts"
    mounts.mkdir()
    for name in [job.INIT_ARCHIVE,job.TRAIN_ARCHIVE]:
        (mounts/name).write_bytes(b"synthetic")
    with tarfile.open(mounts/job.BIAS,"x:gz") as tar:
        for name in train.MEMBERS:
            tar.addfile(tarfile.TarInfo(name))
    def fake_prepare(inp,cache,initial,out,device):
        assert device == "cuda" and (cache/train.RECEIPT).exists()
        assert inp.exists() and initial.exists()
        out.mkdir(parents=True)
        def fake_producer():
            for k in POLICY["training_pairing"]:
                lines = 240 if k.startswith("audit") else 160
                (out/k).write_bytes(b"synthetic\n"*lines)
            (out/"metrics.csv").write_bytes(b"round,avg_acc\n"+b"fixture,\n"*40)
            job.write(out/"config.resolved.json",{"synthetic":True})
            job.write(out/"PHASE2B_ACTUAL_COMPUTE.json",dict(
                backbone_forwards=POLICY["runtime_evidence"]["backbone_forwards_per_arm"],
                private_exposure_by_client=[163840]*4,private_backwards_by_client=[2560]*4))
            for folder in ("","round_020","round_030"):
                base = out/"checkpoints"/folder
                base.mkdir(parents=True)
                for c in range(4):
                    (base/f"client_{c}.pt").write_bytes(b"synthetic")
        return SimpleNamespace(run=fake_producer,isolated_training=SimpleNamespace(receipt={"caches":{}}))
    monkeypatch.setattr(train,"prepare",fake_prepare)
    monkeypatch.setattr(job,"unpack_sidecar",lambda _,dest,*args:dest.mkdir())
    monkeypatch.setattr(ssa_mixstyle_data,"extract",lambda _,dest,*args:dest.mkdir())
    rec = job.train(tmp_path,[mounts],{},"synthetic",job.sha(mounts/job.BIAS),time.monotonic())
    assert sum(k.endswith(".pt") for k in rec["artifacts_sha256"]) == 12
    run = tmp_path/"results"/ARM
    path = run/"PHASE2B_ACTUAL_COMPUTE.json"
    obj = json.loads(path.read_bytes())
    obj["private_backwards_by_client"][3] -= 1
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match="compute drift"):
        job.finish(run,{})
