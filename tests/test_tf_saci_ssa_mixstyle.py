"""Engineering checks for the frozen Stage 3 interaction and proxy alignment."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from experiments.tf_saci.cc_mix import PrivateMixStyle, stem_activation
from experiments.tf_saci.cc_mix_train import MODELS
from experiments.tf_saci.ssa import ssa_loss
from experiments.tf_saci.ssa_mixstyle_data import extract, frozen
from experiments.tf_saci.ssa_mixstyle_evaluate import ARMS, HISTORIC, bootstrap_scores, dense_corrupted, gates
from experiments.tf_saci.ssa_mixstyle_probe import logit_diagnostics
from experiments.tf_saci.ssa_mixstyle_train import JointPrivateBatch, blended_bias
from fedprime.models.factory import build_models, forward_logits


def test_bias_endpoints_detach_self_and_equal():
    b = torch.tensor([[1., -1.], [3., -2.], [3., -2.]], requires_grad=True)
    assert torch.equal(blended_bias(b, [1, 0, 2], [1., 1., .3]), b)
    assert torch.equal(blended_bias(b, [1, 0, 2], [0., 0., .3]), b[[1, 0, 2]])
    assert torch.equal(blended_bias(b, [0, 2, 1], [.1, .8, .3]), b)
    assert not blended_bias(b, [1, 0, 2], [.5, .5, .5]).requires_grad


def test_analytic_gradient_matches_both_directions():
    z = torch.tensor([[1., 0., -1.], [1., 0., -1.]])
    labels = torch.tensor([0, 0])
    b = torch.tensor([[2., -1., 0.], [-2., 1., 0.]], requires_grad=True)
    mixed = blended_bias(b, [1, 0], [0., 0.])
    methods, cos = logit_diagnostics(z, labels, b, mixed, .5)
    assert methods["aligned"][0][1] < methods["naive"][0][1]
    assert methods["aligned"][1][1] > methods["naive"][1][1]
    assert max(cos["aligned_vs_naive"]) < 1
    assert b.grad is None


@pytest.fixture(scope="module")
def models():
    torch.set_num_threads(2)
    return build_models(MODELS, 10)


@pytest.mark.parametrize("client", range(4))
def test_private_pair_preserves_existing_paths_and_weight_shapes(models, client):
    model = models[client].eval()
    x = torch.rand(3, 3, 32, 32)
    y = torch.tensor([0, 0, 3])
    ids = np.arange(len(y))
    src = ids + 80
    identity = torch.from_numpy(ids), torch.from_numpy(src)
    bias = np.arange(len(y)*10, dtype=np.float32).reshape(len(y), 10) % 7 - 3
    cache = ids, bias, src, y.numpy()
    stage = frozen()
    stage["mixstyle"]["probability"] = 0.0
    z = forward_logits(model, x)
    plain = ssa_loss(z, y, torch.from_numpy(bias), strength=.5)
    expected_gradient, = torch.autograd.grad(plain, z)
    for aligned in (False, True):
        pair = JointPrivateBatch(stage, aligned, client, 0, cache)
        actual = pair.forward(model, x, y, 0)
        out = pair.loss(actual, y, identity, 0, x)
        grad, = torch.autograd.grad(out, actual)
        assert torch.equal(actual, z) and torch.equal(out, plain) and torch.equal(grad, expected_gradient)
        assert pair.pending is None
    stage["mixstyle"]["probability"] = 1.0
    stage["ssa"]["strength"] = 0.0
    expected = PrivateMixStyle(stage["mixstyle"], "permutation", client, 0)(model, x, y, 0)
    torch_state = torch.get_rng_state()
    for aligned in (False, True):
        pair = JointPrivateBatch(stage, aligned, client, 0, cache)
        sizes = {k: tuple(v.shape) for k,v in model.state_dict().items()}
        actual = pair.forward(model, x, y, 0)
        out = pair.loss(actual, y, identity, 0, x)
        assert torch.equal(expected, actual) and torch.equal(out, F.cross_entropy(expected, y))
        grad = torch.autograd.grad(out, tuple(model.parameters()), allow_unused=True)
        assert any(g is not None and torch.count_nonzero(g) for g in grad)
        assert all(g is None or torch.isfinite(g).all() for g in grad)
        assert not stem_activation(model)._forward_hooks
        assert torch.equal(forward_logits(model, x), z)
        assert torch.equal(torch.get_rng_state(), torch_state)
        assert {k: tuple(v.shape) for k,v in model.state_dict().items()} == sizes


def test_pair_fails_closed_on_invalid_identity_and_cleans_error(monkeypatch, models):
    stage = frozen()
    stage["mixstyle"]["probability"] = 1.0
    x, y = torch.rand(2,3,32,32), torch.tensor([0,1])
    ids = np.arange(2)
    pair = JointPrivateBatch(stage, True, 0, 0, (ids, np.zeros((2,10)), ids, y.numpy()))
    logits = pair.forward(models[0], x, y, 9)
    with pytest.raises(ValueError, match="row/source/label"):
        pair.loss(logits, y, (torch.tensor([0,1]), torch.tensor([0,9])), 9, x)
    assert pair.pending is None
    def fail(*_args):
        raise RuntimeError("test failure")
    monkeypatch.setattr(models[0], "forward", fail)
    with pytest.raises(RuntimeError, match="test failure"):
        pair.forward(models[0], x, y, 10)
    assert pair.pending is None and not stem_activation(models[0])._forward_hooks


def test_archive_refuses_different_pins_before_writing(tmp_path):
    target = tmp_path / "target"
    with pytest.raises(ValueError, match="exact frozen"):
        extract(tmp_path / "missing", target, "wrong", "wrong")
    assert not target.exists()


def test_source_bootstrap_preserves_operator_pairs_and_arm_weight():
    labels = np.array([0,0,1,1])
    clean = np.array([[1,0,1,1],[1,0,0,1]], dtype=bool)
    corrupted = np.array([[[1,0],[0,0],[0,1],[1,1]],[[1,1],[0,1],[0,0],[1,0]]], dtype=bool)
    weights = np.array([[1,1,1,1],[2,0,0,2]], dtype=float)
    effect = np.array([[[.1,.1,-.3,.2],[np.nan]*4], [[.3,.3,-.1,.4],[.5,.2,.4,.1]]])
    est = bootstrap_scores(weights, labels, clean, corrupted, corrupted, SimpleNamespace(source_effects=effect))
    np.testing.assert_allclose(est["clean"], [62.5,100])
    np.testing.assert_allclose(est["corrupted"], [50,75])
    np.testing.assert_allclose(est["operator_grid"], est["corrupted"])
    np.testing.assert_allclose(est["wcca"], [50,50])
    np.testing.assert_allclose(est["cfg"], [0,50])
    np.testing.assert_allclose(est["dsa"], [.14375,.2375])
    source = np.repeat(np.arange(4), 2)
    op = np.tile(np.arange(2), 4)
    order = [4,6,3,0,7,5,1,2]
    flat = corrupted.reshape(2, -1)
    np.testing.assert_array_equal(dense_corrupted(flat[:,order], source[order], op[order], 4, 2), corrupted)


def test_stage3_frozen_gates_require_both_utility_and_direction():
    stage = frozen()
    before = {"dsa": {"delta": -.021, "source_bootstrap_95": [-.025,-.012]},
              "clean": {"delta": .6}, "mixed": {"delta": .6},
              "per_client": {"clean": [0]*4, "mixed": [0]*4}}
    pair = {arm: copy.deepcopy(before) for arm in (*HISTORIC, ARMS[0])}
    assert all(gates(stage, ARMS[1], pair).values())
    pair[ARMS[0]]["mixed"]["delta"] = -.51
    assert not gates(stage, ARMS[1], pair)["E_alignment"]
    pair[HISTORIC[0]]["per_client"]["clean"][3] = -3.01
    assert not any(gates(stage, ARMS[1], pair).values())


@pytest.mark.parametrize("arm", ARMS)
def test_openi_entry_returns_interim_and_final_for_each_arm(tmp_path, monkeypatch, arm):
    import json
    import sys
    import tarfile
    import scripts.openi_tf_saci_ssa_mixstyle_entry as entry
    from experiments.tf_saci import ssa_mixstyle_data, ssa_mixstyle_train

    stage = frozen()
    source = tmp_path / ssa_mixstyle_data.ARCHIVE
    source.touch()
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    context = object()
    monkeypatch.setattr(entry, "prepare_c2net", lambda: context)
    monkeypatch.setattr(entry, "require_upload_context", lambda actual: actual is context)
    monkeypatch.setattr(entry, "candidate_roots", lambda args, actual: [source])
    calls = []
    def extract_mock(path, target, archive, manifest):
        assert path == source and (archive, manifest) == (stage["archive_sha256"], stage["input_manifest_sha256"])
        target.mkdir()
    def train_mock(training, run, selected, mode, device, *, confirm_full, milestone):
        assert training.is_dir() and (selected, mode, device, confirm_full) == (arm, "full", "cuda", True)
        run.mkdir(parents=True)
        for filename in entry.TRACE_FILES:
            (run / filename).write_text("test", encoding="utf-8")
        for round_id in (20, 30, 40):
            name = f"round_{round_id:03d}"
            folder = run / "checkpoints" / (name if round_id < 40 else "")
            folder.mkdir(parents=True, exist_ok=True)
            for client in range(4):
                (folder / f"client_{client}.pt").write_text("weight", encoding="utf-8")
            if round_id < 40:
                milestone(run, name)
        (run / "TRAINING_COMPLETE.json").write_text(json.dumps({"arm": arm, "completed_rounds":40}), encoding="utf-8")
    def upload_mock(actual, paths):
        assert actual is context and all(path.is_file() for path in paths)
        calls.append(tuple(paths))

    monkeypatch.setattr(ssa_mixstyle_data, "extract", extract_mock)
    monkeypatch.setattr(ssa_mixstyle_train, "train", train_mock)
    monkeypatch.setattr(entry, "upload", upload_mock)
    monkeypatch.setattr(sys, "argv", [
        "entry", "--arm", arm, "--confirm_full", "true", "--skip_install", "true",
        "--input_sha256", stage["archive_sha256"], "--manifest_sha256", stage["input_manifest_sha256"],
    ])
    entry.main()
    prefix = f"tf_saci_stage3_{arm}"
    assert [path[0].name for path in calls] == [
        f"{prefix}_round_020_weights.tar.gz", f"{prefix}_round_030_weights.tar.gz",
        f"{prefix}_recovery_outputs.tar.gz",
    ]
    recovery, log, status = calls[-1]
    with tarfile.open(recovery) as f:
        names = set(f.getnames())
    for folder in ("", "round_020/", "round_030/"):
        assert all(f"outputs/{arm}/checkpoints/{folder}client_{client}.pt" in names for client in range(4))
    assert log.name == f"{prefix}_TRAIN.log" and status.name == f"{prefix}_STATUS.json"
    assert json.loads(status.read_text(encoding="utf-8")) == {"arm": arm, "completed_rounds": 40}
