"""Prepare CPU assets and exercise Stage 5A without opening any evaluation data."""

import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
from pathlib import Path
import random
import shutil
import tarfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from fedprime.data import strict_fit_audit
from fedprime.data.loaders import _private_train_transform
from fedprime.methods import local_fedease, rahfl_asymhfl
from fedprime.methods.fedease import FedEASEExperiment
from fedprime.models.factory import build_models
from fedprime.utils.env import seed_everything
from scripts.run_cle_v2_moderate import moderate_arm_config

from .cc_mix import PrivateMixStyle, donor_indices
from .cc_mix_train import MODELS
from .gate0 import SPLIT, read_json, sha256, verify, write_json
from .pilot_train import TracedIterator, TracedLoader, append, tensor_hash
from .ssa_mixstyle_data import ARCHIVE, check_training, frozen
from .stage4b_policy import freeze, text_hash
from .stage5a_train import (ARMS, CANDIDATES, Stage5Data, Stage5Experiment, jsonl, load_pew, make_config,
                            mix_generators, sources, state_digest, train, verified_initialization)


LOCAL = Path("local_runs")
GATE1 = LOCAL / "tf_saci_gate1_pilot_20261125"
MODERATE = LOCAL / "cle_v2_moderate_alpha10_rho05" / "cle_hfl_v2_moderate_alpha10_rho05_map2_seed0_split0"
INIT_ARCHIVE = "tf_saci_stage5a_seed1_initialization.tar.gz"
PEW_ARCHIVE = "tf_saci_stage5a_a1_frozen_learned_pew.tar.gz"
SIDECARS = {
    INIT_ARCHIVE: ["manifest.json", *(f"client_{c}.pt" for c in range(4))],
    PEW_ARCHIVE: ["manifest.json", *(f"client_{c}.npz" for c in range(4))],
}


def prepare(workspace, output):
    root = workspace / GATE1 / "openi_input_verified"
    stage = frozen()
    old_archive = root.parent / ARCHIVE
    verify(old_archive, stage["archive_sha256"])
    training = check_training(root)
    old_pew = workspace / MODERATE / "pew_standard/annotations/gamma09"
    load_pew(old_pew, root / "private")
    output.mkdir(parents=True, exist_ok=True)
    initial, pew = output / "initial_states_seed1", output / "frozen_pew"
    initial.mkdir()
    pew.mkdir()
    seed_everything(0)
    baseline = build_models(MODELS, num_classes=10)
    replay_init = {}
    for c, model in baseline.items():
        old = root / "initial_states" / f"client_{c}.pt"
        original = torch.load(old, map_location="cpu", weights_only=True)
        generated = state_digest(model.state_dict())
        replay_init[str(c)] = {"original": state_digest(original), "generated": generated,
                              "match": state_digest(original) == generated, "file_sha256": sha256(old)}
    del baseline
    seed_everything(1)
    clients = {}
    for c, model in build_models(MODELS, num_classes=10).items():
        path = initial / f"client_{c}.pt"
        state = model.state_dict()
        torch.save(state, path)
        clients[str(c)] = {"model": MODELS[c], "sha256": sha256(path), "tensor_sha256": state_digest(state),
                           "bytes": path.stat().st_size}
    write_json(initial / "manifest.json", {"training_seed": 1, "clients": clients})
    verified_initialization(initial, 1)
    for name in SIDECARS[PEW_ARCHIVE]:
        shutil.copyfile(old_pew / name, pew / name)
    packages = {}
    for name, location in ((INIT_ARCHIVE, initial), (PEW_ARCHIVE, pew)):
        path = output / name
        with tarfile.open(path, "x:gz", compresslevel=3) as archive:
            for filename in SIDECARS[name]:
                archive.add(location / filename, arcname=filename)
        packages[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path),
                          "manifest_sha256": sha256(location / "manifest.json")}
    write_json(output / "ASSET_MANIFEST.json", {
        "training_input_path": str(old_archive), "training_input_bytes": old_archive.stat().st_size,
        "training_input_sha256": stage["archive_sha256"], "training_input_manifest_sha256": stage["input_manifest_sha256"],
        "training_input_files": training["files"], "seed0_regenerated_initialization": replay_init,
        "seed1_initialization": clients, "sidecars": packages,
        "public_members_sha256": "f714aa338b22ebc63b653c3b2c422581518ab1bdd5339c9fe6eadff0ce1b57ed",
        "environment": {"torch": str(torch.__version__), "numpy": np.__version__},
    })


def plan(workspace, output):
    root = workspace / GATE1 / "openi_input_verified"
    directory = output / "cpu_full_dataflow_plan"
    directory.mkdir()
    probe = SimpleNamespace(output_dir=directory)
    transform = _private_train_transform(False)
    stage = frozen()
    arrays = []
    with np.load(root / SPLIT, allow_pickle=False) as splits:
        for c in range(4):
            source = root / "private" / f"client_{c}"
            arrays.append((splits[f"client_{c}_fit"], *(
                np.load(source / f"train_{key}.npy", allow_pickle=False, mmap_mode="r")
                for key in ("images", "labels", "source_indices")
            )))
    loaders = [
        DataLoader(fit.tolist(), batch_size=64, shuffle=True, drop_last=True,
                   generator=torch.Generator().manual_seed(20260910 * 1009 + c), num_workers=0)
        for c, (fit, *_rest) in enumerate(arrays)
    ]
    planned = []
    seed0_streams = True
    different_seed_streams = False
    mix_settings = stage["mixstyle"]
    for r in range(40):
        for c, (_, images, labels, source) in enumerate(arrays):
            # Advance the real sampler through the legacy 65th yielded batch.
            sampler = iter(loaders[c])
            rows = torch.stack([next(sampler) for _ in range(64)]).numpy().astype("<i8")
            extra = next(sampler)
            if len(extra) != 64 or np.unique(rows).size != rows.size:
                raise ValueError("Unplanned epoch budget or duplicate sample")
            seed_everything(20260909 + 1000003 + 10007 * r + 101 * c)
            image_batch = torch.stack([transform(images[i].copy()) for i in rows[0]])
            label_batch = torch.as_tensor(labels[rows[0]], dtype=torch.long)
            writer = rahfl_asymhfl.AsymHFLExperiment._build_local_batch_trace_fn(probe, round_idx=r, client_id=c)
            writer(batch_idx=0, images=image_batch, labels=label_batch)
            planned.append({"round": r + 1, "client": c,
                            "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
                            "first_rows_sha256": hashlib.sha256(rows[0].tobytes()).hexdigest(),
                            "first_row_source_label_sha256": hashlib.sha256(np.stack(
                                (rows[0], source[rows[0]], labels[rows[0]])
                            ).astype("<i8").tobytes()).hexdigest()})
            legacy = PrivateMixStyle(mix_settings, "permutation", c, r)
            seed0_coeff, seed0_donors = mix_generators(mix_settings, 0, c, r)
            seed0_streams &= (legacy.coefficients.bit_generator.state == seed0_coeff.bit_generator.state
                              and legacy.donors.bit_generator.state == seed0_donors.bit_generator.state)
            g, donors = mix_generators(mix_settings, 1, c, r)
            seed2, _ = mix_generators(mix_settings, 2, c, r)
            different_seed_streams |= g.bit_generator.state != seed2.bit_generator.state
            for i, batch in enumerate(rows):
                active = bool(g.random() < mix_settings["probability"])
                beta = mix_settings["beta"]
                keep = g.beta(beta, beta, len(batch)) if active else None
                permutation = donor_indices(labels[batch], "permutation", donors) if active else None
                append(directory / "cc_mix_trace.jsonl", {
                    "round": r + 1, "client": c, "batch": i, "active": active,
                    "donor_rows": permutation.tolist() if active else None, "keep": keep.tolist() if active else None,
                })
    write_json(directory / "FIRST_PRIVATE_IDENTITIES.json", planned)
    if not seed0_streams or not different_seed_streams:
        raise RuntimeError("MixStyle random streams did not match the frozen seed protocol")
    write_json(directory / "PLAN.json", {
        "private_first_records": len(planned), "private_examples": len(planned) * 64 * 64,
        "mix_records": len(planned) * 64, "seed0_mix_unchanged": seed0_streams,
        "seed1_seed2_mix_streams_differ": different_seed_streams,
        "local_first_trace_sha256": text_hash(directory / "local_batch_trace.jsonl"),
        "mix_trace_sha256": text_hash(directory / "cc_mix_trace.jsonl"),
        "identity_digests": {key: hashlib.sha256("".join(row[key] for row in planned).encode()).hexdigest()
                             for key in ("rows_sha256", "first_rows_sha256", "first_row_source_label_sha256")},
    })


def assert_training_path(path, *, forbid_true_ids):
    """Reject evaluation-file reads in the CPU checks, before any filesystem IO."""
    if isinstance(path, (str, bytes, Path)):
        absolute = str(path).replace("\\", "/").lower()
        name = absolute.rsplit("/", 1)[-1]
        if (any(part.startswith(("test_", "sealed", "cinic")) for part in absolute.split("/"))
                or name in ("test", "test_batch", "dev_results.json")
                or (forbid_true_ids and name == "train_corruption_ids.npy")):
            raise RuntimeError(f"Disallowed data read: {path}")


def smoke(workspace, output, assets, arm):
    root = workspace / GATE1 / "openi_input_verified"
    with file_guard(forbid_true_ids=True):
        train(root, output / f"seed1_{arm}", arm, assets / "initial_states_seed1",
              assets / "frozen_pew" if arm == "pew_ber" else None, mode="smoke", device="cpu")


def file_guard(*, forbid_true_ids=False):
    import builtins
    import io

    guard = ExitStack()
    for module in (builtins, io):
        original = module.open

        def guarded(path, *args, _open=original, **kwargs):
            if isinstance(path, (str, Path)):
                assert_training_path(path, forbid_true_ids=forbid_true_ids)
            return _open(path, *args, **kwargs)

        guard.enter_context(patch.object(module, "open", guarded))
    archive_extract = tarfile.TarFile.extractfile

    def guarded_member(archive, member):
        name = member.name if isinstance(member, tarfile.TarInfo) else member
        assert_training_path(name, forbid_true_ids=forbid_true_ids)
        return archive_extract(archive, member)

    guard.enter_context(patch.object(tarfile.TarFile, "extractfile", guarded_member))
    return guard


def rng_record():
    return {"torch": tensor_hash(torch.random.get_rng_state()),
            "numpy": hashlib.sha256(repr(np.random.get_state()).encode()).hexdigest(),
            "python": hashlib.sha256(repr(random.getstate()).encode()).hexdigest()}


def replay_tensor_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode() + str(tensor.dtype).encode() + repr(tuple(tensor.shape)).encode())
        digest.update(memoryview(tensor.detach().cpu().contiguous().numpy()))
    return digest.hexdigest()


class ReplaySamples:
    def __init__(self, dataset, rows):
        self.dataset, self.rows = dataset, rows

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, row):
        self.rows.append(int(row))
        return self.dataset[row]


class ReplayProbe:
    def _record(self, name, row):
        append(self.output_dir / f"probe_{name}.jsonl", row)

    def _load_models_if_configured(self, models):
        super()._load_models_if_configured(models)
        self.clients = {id(model): c for c, model in models.items()}
        self._record("initial", {"rng": rng_record(), "client_hashes": {
            c: state_digest(m.state_dict()) for c, m in models.items()
        }})

    def _build_optimizer(self, model):
        optimizer = super()._build_optimizer(model)
        client = self.clients[id(model)]

        def pre_step(_optimizer, _args, _kwargs):
            grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
            self._record("gradient", {"client": client, "sha256": replay_tensor_digest(grads)})

        def post_step(optim, _args, _kwargs):
            state = {f"{i}.{key}": value for i, item in optim.state_dict()["state"].items()
                     for key, value in item.items()}
            group = [{k: v for k, v in values.items() if k != "params"} for values in optim.param_groups]
            bn = {key: value for key, value in model.named_buffers()
                  if key.endswith(("running_mean", "running_var", "num_batches_tracked"))}
            self._record("updates", {"client": client, "model": replay_tensor_digest(model.state_dict()),
                                     "adam": replay_tensor_digest(state), "bn": replay_tensor_digest(bn), "groups": group})

        optimizer.register_step_pre_hook(pre_step)
        optimizer.register_step_post_hook(post_step)
        return optimizer

    def _evaluate_private_loaders(self, models, loaders):
        observed = {c: TracedLoader(loader, lambda h, client=c: self._record("audit", [client, h]))
                    for c, loader in loaders.items()}
        scores = super()._evaluate_private_loaders(models, observed)
        self._record("routes", {"scores": scores, "rng_after_audit": rng_record()})
        return scores

    def _collaborative_phase(self, **kwargs):
        def record(digest):
            self._record("public", digest)
        if not hasattr(self, "replay_public"):
            self.replay_public = TracedIterator(kwargs["public_iter"], record)
        kwargs["public_iter"] = self.replay_public
        kwargs["public_loader"] = TracedLoader(kwargs["public_loader"], record)
        teacher_ids = self._communication_strategy.teacher_ids

        def record_teachers(client, client_ids, accuracy):
            selected = teacher_ids(client, client_ids, accuracy)
            self._record("teacher_edges", [client, selected])
            return selected

        with patch.object(self._communication_strategy, "teacher_ids", record_teachers):
            value = super()._collaborative_phase(**kwargs)
        self._record("public_loss", {"round": kwargs["round_idx"], "loss": value, "rng": rng_record()})
        return value

    def _build_local_batch_trace_fn(self, **kwargs):
        trace = super()._build_local_batch_trace_fn(**kwargs)

        def record(*, batch_idx, images, labels):
            trace(batch_idx=batch_idx, images=images, labels=labels)
            self._record("private_batches", {**kwargs, "batch": batch_idx, "sha256": tensor_hash(images, labels)})

        return record

    def _local_phase(self, **kwargs):
        rows = None
        if self.isolated_training is None:
            rows = {}
            for c, loader in enumerate(kwargs["private_loaders"]):
                records = rows[c] = []
                subset = loader.dataset
                if isinstance(subset.dataset, ReplaySamples):
                    subset.dataset = subset.dataset.dataset
                subset.dataset = ReplaySamples(subset.dataset, records)

        ce, ber = torch.nn.functional.cross_entropy, local_fedease.balanced_environment_risk

        def record_ce(*args, **kw):
            value = ce(*args, **kw)
            self._record("private_ce", {"sha256": tensor_hash(value), "mean": value.detach().mean().item()})
            return value

        def record_ber(values, labels, envs, *, group_counts, support_gamma, count_cap, min_group_count):
            value, stats = ber(values, labels, envs, group_counts=group_counts, support_gamma=support_gamma,
                               count_cap=count_cap, min_group_count=min_group_count)
            weights, = torch.autograd.grad(value, values, retain_graph=True)
            self._record("ber", {"group_counts": group_counts.int().tolist(), "learned_ids": envs.tolist(),
                                 "weight_sha256": tensor_hash(weights), "loss": value.detach().item(),
                                 "all_groups": stats["valid_groups"].item()})
            return value, stats

        with patch.object(torch.nn.functional, "cross_entropy", record_ce), patch.object(
                local_fedease, "balanced_environment_risk", record_ber):
            value = super()._local_phase(**kwargs)
        if rows is None:
            exposures = jsonl(self.output_dir / "exposure_trace.jsonl")[-4:]
            hashes = [row["rows_sha256"] for row in exposures]
        else:
            budget = kwargs["train_cfg"]["max_local_batches"] * kwargs["train_cfg"]["batch_size"]
            hashes = [hashlib.sha256(np.asarray(items[:budget], dtype="<i8").tobytes()).hexdigest()
                      for items in rows.values()]
        self._record("private_loss", {"round": kwargs["round_idx"], "loss": value, "rows": hashes,
                                      "rng": rng_record()})
        return value


class LegacyERM(ReplayProbe, rahfl_asymhfl.AsymHFLExperiment):
    pass


class LegacyBER(ReplayProbe, FedEASEExperiment):
    pass


class NewReplay(ReplayProbe, Stage5Experiment):
    pass


def replay(workspace, output, arm):
    if arm not in ("erm", "pew_ber"):
        raise ValueError("Seed 0 legacy replay accepts only A0 or A1")
    root = workspace / GATE1 / "openi_input_verified"
    old = workspace / MODERATE
    seed0_initial = root / "initial_states"
    pew = old / "pew_standard/annotations/gamma09"
    full = check_training(root)
    for name, digest in full["files"].items():
        if name.startswith("private/"):
            verify(old / "data/gamma09" / name.removeprefix("private/"), digest)
    legacy_output, new_output = (output / f"seed0_{variant}_{arm}" for variant in ("legacy", "isolated"))
    if legacy_output.exists() or new_output.exists():
        raise FileExistsError("Replay output already exists; choose a fresh output folder")
    cfg = make_config(root, new_output, arm, 0, seed0_initial, pew, "cpu", smoke=True)
    new = Stage5Data(root, new_output, arm, 0, pew, None)
    official = moderate_arm_config(f"asymhfl_{arm}", package_root=old, mode="formal",
                                   output_root=output, device="cpu")
    official["experiment_name"] = legacy_output.name
    official["train"].update(rounds=2, max_local_batches=2)
    official["data"]["public_root"] = cfg["data"]["public_root"]
    official["checkpoints"]["load_dir"] = str(seed0_initial)
    official["method"]["strict_fit_audit"]["split_path"] = str(root / SPLIT)

    actual_dataset = strict_fit_audit.CorruptionSkewClientDataset

    class SyntheticBalanced(actual_dataset):
        def __init__(self):
            self.data = np.zeros((15, 32, 32, 3), dtype=np.uint8)
            self.targets = np.arange(15) % 10
            self.corruption_ids = np.arange(15)
            self.corruption_names = {i: f"synthetic_{i}" for i in range(15)}
            self.transform = lambda image: torch.from_numpy(image.copy()).permute(2, 0, 1).float()
            self.return_corruption = True

    synthetic = []

    def test_standin(*args, **kwargs):
        if kwargs.get("train", True):
            return actual_dataset(*args, **kwargs)
        synthetic.append("legacy synthetic balanced dataset")
        return SyntheticBalanced()

    def extended_standin(**kwargs):
        synthetic.append("legacy extended-evaluation initialization replaced")
        # Extended evaluation runs only after the checkpoints are saved and has no training consumer.
        return {}

    load = np.load

    def map_legacy_images(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).name == "train_images.npy":
            kwargs["mmap_mode"] = "c"
        return load(path, *args, **kwargs)

    with file_guard(), patch.object(strict_fit_audit, "CorruptionSkewClientDataset", test_standin), patch.object(
            rahfl_asymhfl, "build_fedease_evaluation_loaders", extended_standin), patch.object(
            rahfl_asymhfl, "load_operator_metadata", lambda _root: None), patch.object(np, "load", map_legacy_images):
        legacy = (LegacyBER if arm == "pew_ber" else LegacyERM)(official)
        legacy.run()
        final_old_rng = rng_record()
        old_counts = legacy._client_class_environment_counts
    del legacy
    gc.collect()
    with file_guard(forbid_true_ids=True):
        isolated = NewReplay(cfg, new, None)
        isolated.run()
        final_new_rng = rng_record()
    matches = {}
    names = ("initial", "public", "public_loss", "audit", "routes", "teacher_edges", "private_batches",
             "gradient", "updates", "private_ce", "private_loss")
    if arm == "pew_ber":
        names += ("ber",)
    for name in names:
        a = legacy_output / f"probe_{name}.jsonl"
        b = new_output / f"probe_{name}.jsonl"
        old_rows, new_rows = jsonl(a), jsonl(b)
        matches[name] = {"match": old_rows == new_rows, "old_rows": len(old_rows), "new_rows": len(new_rows),
                         "old_sha256": text_hash(a), "new_sha256": text_hash(b)}
    checks = {
        "round_final_rng": final_old_rng == final_new_rng,
        "first_trace_file": text_hash(legacy_output / "local_batch_trace.jsonl") == text_hash(new_output / "local_batch_trace.jsonl"),
        "synthetic_balanced_count": synthetic.count("legacy synthetic balanced dataset") == 1,
        "extended_substitute_count": synthetic.count("legacy extended-evaluation initialization replaced") == int(arm == "pew_ber"),
        "new_forward_budget": isolated.calls == {"public": 64, "routing": 48, "private": 16, "other": 0},
        "frozen_fit_counts": arm != "pew_ber" or all(
            int(old_counts[c].sum().item()) == [8501, 8500, 8496, 8498][c]
            and torch.equal(old_counts[c], new.environment_counts[c]) for c in range(4)),
    }
    passed = all(checks.values()) and all(row["match"] for row in matches.values())
    write_json(output / f"SEED0_REPLAY_{arm.upper()}.json", {
        "arm": arm, "status": "PASS" if passed else "TECHNICAL_HOLD",
        "models_rounds": 2, "private_batches_per_client_round": 2, "synthetic_substitutes": synthetic,
        "checks": checks, "trace_matches": matches, "legacy_final_rng": final_old_rng, "new_final_rng": final_new_rng,
        "legacy_path": str(legacy_output), "new_path": str(new_output),
    })
    if not passed:
        raise RuntimeError(f"Seed 0 replay mismatch in {arm}")


def compare(workspace, output, assets, replay_dir):
    root = workspace / GATE1 / "openi_input_verified"
    asset = read_json(assets / "ASSET_MANIFEST.json")
    plan_root = assets / "cpu_full_dataflow_plan"
    planned = read_json(plan_root / "PLAN.json")
    expected_init = {c: row["tensor_sha256"] for c, row in asset["seed1_initialization"].items()}
    records, checks, full_protocols = {}, {}, {}
    common = {}
    first_planned = jsonl(plan_root / "local_batch_trace.jsonl")[:8]
    identity_planned = read_json(plan_root / "FIRST_PRIVATE_IDENTITIES.json")[:8]
    mix_planned = [row for row in jsonl(plan_root / "cc_mix_trace.jsonl")
                   if row["round"] <= 2 and row["batch"] < 2]
    for arm in ARMS:
        run = output / f"seed1_{arm}"
        receipt = read_json(run / "TRAINING_COMPLETE.json")
        expected_src = sources()
        replay_driver = "experiments/tf_saci/stage5a_preflight.py"
        cfg = read_json(run / "config.resolved.json")
        names = ("local_batch_trace", "public_trace", *(f"audit_trace_c{c}" for c in range(4)))
        traces = {name: jsonl(run / f"{name}.jsonl") for name in names}
        exposures = jsonl(run / "exposure_trace.jsonl")
        checks[arm] = {
            "training_source_matches_executed": all(
                receipt["source_sha256"].get(name) == digest
                for name, digest in expected_src.items() if name != replay_driver),
            "data_and_init_manifest": receipt["input_files"] == asset["training_input_files"] and
            receipt["initialization"] == read_json(assets / "initial_states_seed1" / "manifest.json"),
            "loaded_init": read_json(run / "LOADED_INITIALIZATION.json") == expected_init,
            "first_augmented_batches": traces["local_batch_trace"] == first_planned,
            "first_rows_sources_labels": [r["first_row_source_label_sha256"] for r in exposures] ==
            [r["first_row_source_label_sha256"] for r in identity_planned],
            "identities_and_public_peer_match": (
                traces == common.get("traces", traces) and
                [r["rows_sha256"] for r in exposures] == common.get("rows", [r["rows_sha256"] for r in exposures])),
            "forward_and_exposure": receipt["backbone_forwards"] ==
            {"public": 64, "routing": 48, "private": 16, "other": 0} and receipt["exposure_by_client"] == [256] * 4,
            "cpu_guarded_training": receipt["status"] == "cpu_smoke_complete" and receipt["device"] == "cpu",
            "public_batch_count": len(traces["public_trace"]) == 8,
            "method_shell": cfg["method"]["cl_module"] == "none" and cfg["method"]["local_loader_mode"] == "standard"
            and cfg["method"]["lambda_jsd"] == 0 and cfg["stage5a"]["assign_test_loader"] is False,
        }
        common.setdefault("traces", traces)
        common.setdefault("rows", [r["rows_sha256"] for r in exposures])
        checks[arm]["mix_plan"] = arm not in CANDIDATES or (
            jsonl(run / "cc_mix_trace.jsonl") == mix_planned
            and all(row["original_bias_sha256"] == row["used_bias_sha256"] and row["changed_rows"] == 0
                    for row in jsonl(run / "alignment_trace.jsonl"))
        )
        full_config = make_config(root, run, arm, 1, assets / "initial_states_seed1",
                                  assets / "frozen_pew" if arm == "pew_ber" else None, "cuda")
        full_config["output_root"] = "<run_root>"
        full_config["data"]["private_root"] = "<verified_training_input>/private"
        full_config["data"]["public_root"] = "<verified_training_input>/public"
        full_config["checkpoints"]["load_dir"] = "<verified_seed1_init>"
        full_config["method"]["strict_fit_audit"]["split_path"] = "<verified_training_input>/" + SPLIT
        if arm == "pew_ber":
            local = full_config["stage5a"]["fedease"]
            local["pew"]["annotation_root"] = "<verified_original_learned_pew>"
            hard = local["ber"]
            checks[arm]["a1_frozen_hard_loss"] = (
                local["objective"] == "ce_ber" and local["environment_mode"] == "learned"
                and local["num_environments"] == 6 and hard["enabled"] and hard.get("assignment", "hard") == "hard"
                and hard["support_gamma"] == .5 and hard["count_cap"] == 32 and hard["min_group_count"] == 2)
        full_protocols[arm] = full_config
        records[arm] = {"training_receipt": str(run / "TRAINING_COMPLETE.json"), "config_sha256": receipt["config_sha256"],
                        "seconds": receipt["training_seconds"], "loss_objective": receipt["declared_objective"],
                        "lambda_by_client": receipt["lambda_by_client"], "trace_sha256": receipt["trace_sha256"],
                        "cpu_driver_sha256_at_run": receipt["source_sha256"][replay_driver]}
    arm_shells = [{k: v for k, v in cfg.items() if k not in ("stage5a", "experiment_name")}
                 for cfg in full_protocols.values()]
    full_train = full_protocols["erm"]["train"]
    full_calls = {"private": full_train["rounds"] * 4 * full_train["max_local_batches"],
                  "public": full_train["rounds"] * full_train["public_batches_per_round"] * 8,
                  "routing": full_train["rounds"] * 24, "other": 0}
    contract_ok = (
        all(shell == arm_shells[0] for shell in arm_shells) and full_train["rounds"] == 40
        and full_train["max_local_batches"] == 64 and full_train["batch_size"] == 64
        and full_train["public_batches_per_round"] == 4 and full_train["public_batch_size"] == 128
        and full_train["pretrain_epochs"] == 0 and full_calls == freeze()["full_backbone_forwards"]
        and planned["private_first_records"] == 160 and planned["private_examples"] == 655360
        and planned["mix_records"] == 10240 and planned["seed0_mix_unchanged"] and planned["seed1_seed2_mix_streams_differ"]
    )
    corruption_checks = {}
    invalid = output / "invalid_pew_fixture"
    invalid.mkdir(exist_ok=False)
    for name in SIDECARS[PEW_ARCHIVE]:
        if name != "client_0.npz":
            shutil.copyfile(assets / "frozen_pew" / name, invalid / name)
    with file_guard(forbid_true_ids=True):
        for case in ("missing", "bad_hash"):
            if case == "bad_hash":
                (invalid / "client_0.npz").write_bytes(b"invalid synthetic fixture")
            try:
                load_pew(invalid, root / "private")
            except (FileNotFoundError, ValueError) as exc:
                corruption_checks[case] = {"rejected": True, "exception": type(exc).__name__}
            else:
                corruption_checks[case] = {"rejected": False}
    replay = {arm: read_json(replay_dir / f"SEED0_REPLAY_{arm.upper()}.json")["status"] for arm in ("erm", "pew_ber")}
    seed0_public = jsonl(replay_dir / "seed0_isolated_erm" / "probe_public.jsonl")
    public_seed_response = seed0_public != common["traces"]["public_trace"]
    passed = (all(all(check.values()) for check in checks.values()) and contract_ok
              and public_seed_response
              and all(item["rejected"] for item in corruption_checks.values())
              and all(status == "PASS" for status in replay.values())
              and all(item["match"] for item in asset["seed0_regenerated_initialization"].values()))
    write_json(output / "FROZEN_TRAINING_CONFIGS.json", full_protocols)
    write_json(output / "SEED1_CPU_PREFLIGHT.json", {
        "status": "PASS" if passed else "TECHNICAL_HOLD", "arms": records, "checks": checks,
        "formal_budget_contract": contract_ok, "formal_forward_budget": full_calls,
        "seed1_public_stream_differs_from_seed0": public_seed_response,
        "seed0_replay": replay, "bad_learned_pew": corruption_checks, "full_cpu_dataflow_plan": planned,
        "data_access": "training_assets_and_synthetic_legacy_test_only",
    })
    if not passed:
        raise RuntimeError("CPU pairing or replay requirements failed")


def run_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--replay-dir", type=Path)
    parser.add_argument("--phase", choices=("prepare", "plan", "smoke", "replay", "compare"), required=True)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    workspace, output = args.workspace.resolve(), args.output.resolve()
    assets = args.assets.resolve() if args.assets else output
    if args.phase == "prepare":
        prepare(workspace, output)
    elif args.phase == "plan":
        with file_guard():
            plan(workspace, output)
    elif args.phase == "smoke":
        smoke(workspace, output, assets, args.arm)
    elif args.phase == "replay":
        replay(workspace, output, args.arm)
    else:
        compare(workspace, output, assets, args.replay_dir.resolve() if args.replay_dir else output)


if __name__ == "__main__":
    run_cli()
