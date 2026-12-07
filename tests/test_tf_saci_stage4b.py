"""Contract and failure-path tests for Stage 4B."""

import json
import sys
import tarfile

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fedprime.models.factory import build_models, forward_logits
from experiments.tf_saci import ssa_mixstyle_data, stage4b_policy, stage4b_train
from experiments.tf_saci.cc_mix import stem_activation
from experiments.tf_saci.cc_mix_train import MODELS
from experiments.tf_saci.ssa_mixstyle_train import JointPrivateBatch
from experiments.tf_saci.stage4b_evaluate import recommendation, upgrade_gate
from scripts import openi_tf_saci_stage4b_entry as entry


@pytest.mark.parametrize("prior,nll,expected,reason", [
    (1.0, 1.1, .25, None), (1.0, .8, .5, None), (1.0, .1, 1.25, None),
    (float("nan"), 1.0, .5, "nonfinite_nll"), (1.0, float("inf"), .5, "nonfinite_nll"),
    (1e-12, 0, .5, "prior_nll_too_small"),
])
def test_frozen_lambda_formula_and_fallback(prior, nll, expected, reason):
    coefficient, _, status = stage4b_policy.strength(prior, nll)
    assert coefficient == pytest.approx(expected, abs=2e-12) and status == reason


def test_mean_match_uses_exposure_weights():
    assert stage4b_policy.mean_match([.25, 1.25], [3, 1]) == .5
    with pytest.raises(ValueError):
        stage4b_policy.mean_match([.25, 1.25], [3, 0])


def test_prior_uses_training_fold_only():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 1])
    folds = np.repeat(np.arange(5), 2)
    active = np.tile([True, True, *([False]*8)], (len(y), 1))
    raw = np.zeros_like(active, dtype=float)
    prior, nll = stage4b_policy.oof_statistics({"labels": y, "fold": folds, "active": active, "raw": raw})
    expected = -(8 * np.log(3/8) + 2 * np.log(4/8)) / 10
    assert prior == pytest.approx(expected)
    assert nll == pytest.approx(prior)
    with pytest.raises(ValueError, match="training-fold support"):
        stage4b_policy.oof_statistics({"labels": y, "fold": folds, "active": ~active, "raw": raw})


def test_missing_or_invalid_immutable_cache_fails_closed(monkeypatch, tmp_path):
    def invalid(_):
        raise ValueError("cache SHA256 invalid")
    monkeypatch.setattr(stage4b_policy, "check_training", invalid)
    with pytest.raises(ValueError, match="cache SHA256 invalid"):
        stage4b_policy.verified_coefficients(tmp_path, stage4b_policy.freeze())


def test_real_fallback_from_valid_cache_proposals_blocks_formal_run(monkeypatch, tmp_path):
    monkeypatch.setattr(stage4b_policy, "inspect_fit", lambda _: ([{"fallback": "nonfinite_nll"}], {}))
    with pytest.raises(ValueError, match="requires review of actual fallback"):
        stage4b_policy.verified_coefficients(tmp_path, stage4b_policy.freeze())


@pytest.fixture(scope="module")
def models():
    torch.set_num_threads(2)
    return build_models(MODELS, 10)


@pytest.mark.parametrize("client", range(4))
@pytest.mark.parametrize("active", (False, True))
def test_a6_regression_and_new_client_loss_and_gradient(models, client, active):
    model = models[client].eval()
    stage = ssa_mixstyle_data.frozen()
    stage["mixstyle"]["probability"] = float(active)
    allocation = stage4b_policy.freeze()["static_lambda"][client]
    x = torch.rand(4, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 3])
    ids = np.arange(len(y))
    bias = (np.arange(len(y)*10, dtype=np.float32).reshape(len(y), 10) % 7) - 3
    identity = torch.from_numpy(ids), torch.from_numpy(ids + 50)
    cache = ids, bias, ids + 50, y.numpy()
    ordinary = forward_logits(model, x)
    a6 = JointPrivateBatch(stage, False, client, 0, cache)
    z0 = a6.forward(model, x, y, 0)
    base = a6.loss(z0, y, identity, 0, x)
    base_grad, = torch.autograd.grad(base, z0)
    norms = stage4b_policy.centered_bias_norms(bias)
    for lam in (.5, allocation):
        pair = stage4b_train.StaticPrivateBatch(stage, client, 0, cache, None, False, lam, norms)
        z = pair.forward(model, x, y, 0)
        loss = pair.loss(z, y, identity, 0, x)
        expected = F.cross_entropy(z + lam * torch.as_tensor(bias), y)
        grad, = torch.autograd.grad(loss, z, retain_graph=True)
        expected_grad, = torch.autograd.grad(expected, z, retain_graph=True)
        assert torch.equal(z, z0) and torch.equal(loss, expected) and torch.equal(grad, expected_grad)
        if lam == .5:
            assert torch.equal(loss, base) and torch.equal(grad, base_grad)
        else:
            model_grad = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
            assert any(g is not None and torch.count_nonzero(g) for g in model_grad)
            assert all(g is None or torch.isfinite(g).all() for g in model_grad)
        exposure = pair.exposure(1, len(y))
        assert exposure["sum_lambda"] == lam * len(y)
        assert exposure["sum_lambda_centered_bias_l2"] == pytest.approx(lam * norms.sum())
        assert not stem_activation(model)._forward_hooks
    assert torch.equal(forward_logits(model, x), ordinary)


def pair(dsa, upper, clean, mixed, mixed_lower, worst=-3.0):
    return {"dsa": {"delta": dsa, "source_bootstrap_95": [-1, upper]},
            "clean": {"delta": clean}, "mixed": {"delta": mixed, "source_bootstrap_95": [mixed_lower, 3]},
            "per_client": {"clean": [0, 0, 0, worst], "mixed": [0, 0, 0, worst]}}


@pytest.mark.parametrize("values,basic,branches", [
    ((-.005, -.0001, -.5, -.5, -1), True, (True, False)),
    ((-.005, 0, -.5, -.5, -1), True, (False, False)),
    ((0, .002, .8, .8, .0001), True, (False, True)),
    ((0, .002, .8, .8, 0), True, (False, False)),
    ((0, .0020001, .8, .8, .0001), True, (False, False)),
    ((0, .002, .79999, .8, .0001), True, (False, False)),
    ((0, .002, .8, .8, .0001, -3.0001), True, (False, False)),
    ((-.006, -.001, 1, 1, .5), False, (False, False)),
    ((-.006, -.001, 1, 1, .5), True, (True, True)),
])
def test_f_and_g_share_exact_boundary_branches(values, basic, branches):
    result = upgrade_gate(pair(*values), basic, stage4b_policy.freeze()["fg"])
    assert (result["branch1_pass"], result["branch2_pass"]) == branches
    assert result["pass"] == any(branches)


@pytest.mark.parametrize("f,g8,g9,prefix", [
    (True, True, False, "confirm_static"), (False, True, True, "confirm_fixed"),
    (False, True, False, "mixed_outcome"), (False, False, False, "retain_fixed"),
])
def test_frozen_decision_branches(f, g8, g9, prefix):
    assert recommendation(f, g8, g9).startswith(prefix)


@pytest.mark.parametrize("arm,fail", [("static_prop", False), ("mean_match", False), ("static_prop", True)])
def test_openi_milestones_recovery_and_failure_status(monkeypatch, tmp_path, arm, fail):
    stage = ssa_mixstyle_data.frozen()
    source = tmp_path / ssa_mixstyle_data.ARCHIVE
    source.touch()
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    context = object()
    monkeypatch.setattr(entry, "prepare_c2net", lambda: context)
    monkeypatch.setattr(entry, "require_upload_context", lambda c: c is context)
    monkeypatch.setattr(entry, "candidate_roots", lambda args, c: [source])
    calls = []
    def extract_mock(path, target, archive, manifest):
        assert path == source and (archive, manifest) == (stage["archive_sha256"], stage["input_manifest_sha256"])
        target.mkdir()
    def train_mock(training, run, selected, mode, device, *, confirm_full, milestone):
        assert training.is_dir() and (selected, mode, device, confirm_full) == (arm, "full", "cuda", True)
        run.mkdir(parents=True)
        for filename in ("RUN_STARTED.json", "config.resolved.json", "metrics.csv", *stage4b_train.TRACES.values()):
            (run / filename).write_text("test", encoding="utf-8")
        for r in (20, 30, 40):
            key = f"round_{r:03d}"
            path = run / "checkpoints" / (key if r < 40 else "")
            path.mkdir(parents=True, exist_ok=True)
            for c in range(4):
                (path / f"client_{c}.pt").write_bytes(b"weight")
            if r < 40:
                milestone(run, key)
            if fail:
                raise RuntimeError("intentional interrupted training")
        (run / "TRAINING_COMPLETE.json").write_text(json.dumps({"arm": arm, "completed_rounds": 40}), encoding="utf-8")
    def upload_mock(actual, paths):
        assert actual is context and all(path.is_file() for path in paths)
        calls.append(tuple(paths))

    monkeypatch.setattr(ssa_mixstyle_data, "extract", extract_mock)
    monkeypatch.setattr(stage4b_train, "train", train_mock)
    monkeypatch.setattr(entry, "upload", upload_mock)
    monkeypatch.setattr(sys, "argv", [
        "entry", "--arm", arm, "--confirm_full", "true", "--skip_install", "true",
        "--input_sha256", stage["archive_sha256"], "--manifest_sha256", stage["input_manifest_sha256"],
        "--freeze_sha256", stage4b_policy.text_hash(stage4b_policy.FREEZE),
    ])
    prefix = f"tf_saci_stage4b_{arm}"
    if fail:
        with pytest.raises(RuntimeError, match="interrupted training"):
            entry.main()
        assert calls[0][0].name == f"{prefix}_round_020_weights.tar.gz"
        assert calls[-1][-1].name == f"{prefix}_partial_outputs.tar.gz"
        payload = json.loads(calls[-1][1].read_text(encoding="utf-8"))
        assert payload["status"] == "training_incomplete" and not payload["scientific_evidence"]
    else:
        entry.main()
        assert [paths[0].name for paths in calls] == [
            f"{prefix}_round_020_weights.tar.gz", f"{prefix}_round_030_weights.tar.gz",
            f"{prefix}_recovery_outputs.tar.gz"]
        recovery, log, status = calls[-1]
        with tarfile.open(recovery) as archive:
            names = set(archive.getnames())
        for folder in ("", "round_020/", "round_030/"):
            assert all(f"outputs/{arm}/checkpoints/{folder}client_{c}.pt" in names for c in range(4))
        assert f"outputs/{arm}/exposure_trace.jsonl" in names
        assert log.name == f"{prefix}_TRAIN.log" and status.name == f"{prefix}_STATUS.json"
        assert json.loads(status.read_text(encoding="utf-8")) == {"arm": arm, "completed_rounds": 40}
