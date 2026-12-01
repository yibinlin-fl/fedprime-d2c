import copy
import io
import tarfile

import numpy as np
import pytest
import torch

from experiments.tf_saci.cc_mix import PrivateMixStyle, donor_indices, mix_features, mixed_forward, stem_activation
from experiments.tf_saci.cc_mix_data import select_sources
from experiments.tf_saci.cc_mix_evaluate import gate_decisions, normalized_config, resolve_recovery
from experiments.tf_saci.cc_mix_probe import weights
from experiments.tf_saci.cc_mix_train import MODELS, training_config
from fedprime.models.factory import build_models, forward_logits


SETTINGS = {"seed": 20261201, "probability": 1.0, "beta": 0.1, "epsilon": 1e-6}


@pytest.mark.parametrize("strategy", ["permutation", "class_uniform"])
def test_donor_strategy_is_reproducible_and_allows_self(strategy):
    y = np.array([1, 1, 1, 4])
    rng = np.random.default_rng(42)
    donors = np.stack([donor_indices(y, strategy, rng) for _ in range(2000)])
    second = np.random.default_rng(42)
    assert np.array_equal(donors, np.stack([donor_indices(y, strategy, second) for _ in range(2000)]))
    assert np.any(donors == np.arange(4))
    expected = 0.25 if strategy == "permutation" else 0.5
    assert np.all(np.abs((y[donors] == 4).mean(0) - expected) < 0.04)


def test_detached_statistics_and_one_sample_behavior():
    x = torch.arange(16.0).reshape(2, 2, 2, 2).requires_grad_()
    actual = mix_features(x, [1, 0], [0.0, 0.0], 1e-6)
    assert torch.allclose(actual.mean((2, 3)), x.flip(0).mean((2, 3)))
    actual.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))
    mixed = PrivateMixStyle(SETTINGS, "class_uniform", 0, 0)
    identity = torch.nn.Identity()
    sample = torch.ones(1, 3, 4, 4)
    assert torch.equal(mixed(identity, sample, torch.tensor([4]), 0), sample)
    assert donor_indices(np.full(2, 9), "class_uniform", np.random.default_rng(6)).shape == (2,)


@pytest.fixture(scope="module")
def models():
    torch.set_num_threads(2)
    return build_models(MODELS, 10)


@pytest.mark.parametrize("client", range(4))
def test_model_single_forward_scope_and_weight_shapes(models, client):
    model = models[client].eval()
    x = torch.rand(2, 3, 32, 32)
    y = torch.tensor([0, 4])
    unmodified = forward_logits(model, x)
    plain = PrivateMixStyle({**SETTINGS, "probability": 0}, "permutation", client, 0)
    assert torch.equal(plain(model, x, y, 0), unmodified)
    shape = {name: tensor.shape for name, tensor in model.state_dict().items()}
    rng_before = torch.get_rng_state()
    sizes = []
    callback = lambda before, after: sizes.append((tuple(before.shape), tuple(after.shape)))
    actual = mixed_forward(model, x, [1, 0], [.3, .3], SETTINGS["epsilon"], observe=callback)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert sizes[0][0] == sizes[0][1] and len(sizes) == 1
    loss = torch.nn.functional.cross_entropy(actual, y)
    grads = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
    assert torch.isfinite(loss)
    assert any(g is not None and torch.count_nonzero(g) for g in grads)
    assert all(g is None or torch.isfinite(g).all() for g in grads)
    assert {name: t.shape for name, t in model.state_dict().items()} == shape
    assert torch.equal(forward_logits(model, x), unmodified)
    def fail(*_args):
        raise RuntimeError("probe")
    with pytest.raises(RuntimeError, match="probe"):
        mixed_forward(model, x, [1, 0], [.3, .3], SETTINGS["epsilon"], observe=fail)
    assert not stem_activation(model)._forward_hooks


def test_stage2_budget_and_reduced_smoke_config(tmp_path):
    full = training_config(tmp_path, tmp_path / "full", "full", "cuda")
    smoke = training_config(tmp_path, tmp_path / "smoke", "smoke", "cpu")
    assert (full["train"]["rounds"], full["train"]["max_local_batches"]) == (40, 64)
    assert full["checkpoints"]["save_rounds"] == [20, 30]
    assert smoke["train"]["rounds"] == smoke["train"]["max_local_batches"] == 2
    variant = copy.deepcopy(full)
    variant["experiment_name"] = "another_arm"
    assert normalized_config(full, "") == normalized_config(variant, "")


def test_dev_selection_falls_back_to_common_class_support():
    labels = np.repeat(np.arange(10), [2] + [4] * 9)
    selection = select_sources(labels, np.arange(len(labels)), {
        "selection_seed": 6, "minimum_per_class": 2, "max_per_class": 100,
    })
    assert np.bincount(labels[selection]).tolist() == [2] * 10


def test_ber_factorial_shares_support():
    y = np.array([0, 0, 0, 1, 1])
    groups = np.array([0, 0, 1, 0, 0])
    primary = dict(weights(y, groups, 1))
    sensitivity = dict(weights(y, groups, 2))
    assert np.allclose(primary["erm"], np.full(5, 1 / 5))
    assert np.allclose(primary["class_balanced_ce"], [1 / 6] * 3 + [.25, .25])
    assert all(v[2] == 0 for v in sensitivity.values())
    assert all(np.isclose(v.sum(), 1) for v in (*primary.values(), *sensitivity.values()))


def test_gates_require_utility_and_incremental_gain():
    limits = {"a_min_dsa_reduction": .01, "max_pooled_utility_drop_pp": 1,
              "max_client_utility_drop_pp": 3, "b_min_dsa_reduction_vs_vanilla": .005,
              "b_max_utility_drop_pp": .5, "c_min_utility_gain_vs_ber_pp": .5}
    pair = {"dsa_delta": -.02, "dsa_source_bootstrap_95": [-.025, -.01],
            "clean_delta_pp": .6, "mixed_delta_pp": .3,
            "clean_client_delta_pp": [0, 0, 0, 0], "mixed_client_delta_pp": [0, 0, 0, 0]}
    comparisons = {"cc_mix": {k: copy.deepcopy(pair)
                              for k in ("asymhfl_erm", "asymhfl_pew_ber", "mixstyle_vanilla")}}
    assert all(gate_decisions(comparisons, "cc_mix", limits).values())
    comparisons["cc_mix"]["asymhfl_erm"]["clean_client_delta_pp"][3] = -3.2
    assert not any(gate_decisions(comparisons, "cc_mix", limits).values())


def test_recovery_requires_all_three_rounds_and_ignores_unrelated_members(tmp_path):
    members = {"TRAINING_COMPLETE.json", "config.resolved.json", "metrics.csv",
               "local_batch_trace.jsonl", "cc_mix_trace.jsonl"}
    members |= {f"checkpoints/{prefix}client_{c}.pt"
                for prefix in ("", "round_020/", "round_030/") for c in range(4)}
    archive_path = tmp_path / "recovery.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        ignored = tarfile.TarInfo("outputs/cc_mix/../../irrelevant")
        archive.addfile(ignored, io.BytesIO())
        for name in members:
            member = tarfile.TarInfo(f"outputs/cc_mix/{name}")
            member.size = 1
            archive.addfile(member, io.BytesIO(b"x"))
    output = resolve_recovery(archive_path, tmp_path / "unpacked", "cc_mix")
    assert {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} == members
    assert not (tmp_path / "irrelevant").exists()
    with pytest.raises(ValueError, match="missing required files"):
        resolve_recovery(archive_path, tmp_path / "failed", "mixstyle_vanilla")
