"""Training-only Stage 5A adapter around the frozen AsymHFL local objectives."""

import argparse
import copy
import csv
import hashlib
from importlib import import_module
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset

from fedprime.data.fedease import EnvironmentAnnotatedDataset, load_client_class_environment_counts
from fedprime.data.loaders import (NumpyImageClassificationDataset, _cifar100_train_from_tar,
                                  _private_test_transform, _private_train_transform)
from fedprime.data.strict_fit_audit import StrictClientSplit, _load_split_file, _validate_split, build_client_audit_loaders
from fedprime.methods import rahfl_asymhfl
from fedprime.models.factory import build_models
from fedprime.utils.env import add_vendor_paths, seed_everything
from scripts.run_cle_v2_moderate import moderate_arm_config

from .cc_mix_train import training_config
from .gate0 import FIT_FILES, HERE, REPO, SPLIT, read_json, sha256, verify, write_json
from .pilot_data import load_aligned_cache
from .pilot_train import PrivateView, TracedLoader, append, tensor_hash
from .ssa_mixstyle_data import check_training, frozen
from .ssa_mixstyle_train import JointExperiment
from .stage4b_policy import centered_bias_norms, freeze, source_hashes as stage4b_sources, text_hash, verified_coefficients
from .stage4b_train import StaticPrivateBatch


PROTOCOL = HERE / "STAGE5A_PROTOCOL.json"
LOCK = HERE / "STAGE5A_ENGINEERING_LOCK.json"
ARMS = tuple(read_json(PROTOCOL)["core_arms"])
CANDIDATES = ("naive", "static_prop")
INPUTS = ("stage5a_train.py", "stage5a_preflight.py", "stage5a_decision.py", "STAGE5A_PROTOCOL.json")
ADDITIONAL_SOURCES = (
    "scripts/openi_tf_saci_stage5a_entry.py", "scripts/run_cle_v2_moderate.py",
    "scripts/run_cle_v2_factorial.py", "fedprime/data/fedease.py",
    "fedprime/methods/fedease.py", "fedprime/methods/local_fedease.py",
    "fedprime/methods/balanced_environment_risk.py", "fedprime/communication/public_logits.py",
    "fedprime/utils/env.py", "RAHFL-master/Dataset/utils.py", "RAHFL-master/Dataset/cifar.py",
    "RAHFL-master/Dataset/dataaug.py", "RAHFL-master/Dataset/init_dataset.py",
)


def sources():
    names = tuple(f"experiments/tf_saci/{name}" for name in INPUTS) + ADDITIONAL_SOURCES
    return {**stage4b_sources(), **{name: text_hash(REPO / name) for name in names}}


def state_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode() + str(tensor.dtype).encode() + repr(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verified_initialization(root, seed):
    manifest = read_json(root / "manifest.json")
    if manifest["training_seed"] != seed or set(manifest["clients"]) != set(map(str, range(4))):
        raise ValueError("Initialization seed or client list differs")
    for client, item in manifest["clients"].items():
        path = root / f"client_{client}.pt"
        verify(path, item["sha256"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not all(torch.isfinite(value).all().item() for value in state.values()):
            raise ValueError(f"Nonfinite initialization client {client}")
        if state_digest(state) != item["tensor_sha256"]:
            raise ValueError(f"Initialization tensor fingerprint differs for client {client}")
    return manifest


def load_pew(root, private_root):
    settings = read_json(PROTOCOL)
    verify(root / "manifest.json", settings["pew_manifest_sha256"])
    annotations = {}
    for client, expected in enumerate(settings["pew_sha256"]):
        path = root / f"client_{client}.npz"
        verify(path, expected)
        size = len(np.load(private_root / f"client_{client}" / "train_labels.npy", allow_pickle=False))
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {"environment_ids", "confidence", "embedding"}:
                raise ValueError(f"Unexpected frozen learned PEW fields for client {client}")
            ids, confidence, features = (data[name] for name in ("environment_ids", "confidence", "embedding"))
        if (ids.shape != (size,) or ids.dtype.kind not in "iu" or not np.isin(ids, np.arange(6)).all()
                or confidence.shape != (size,) or features.ndim != 2 or len(features) != size
                or not np.isfinite(confidence).all() or not np.isfinite(features).all()):
            raise ValueError(f"Invalid frozen learned PEW annotation for client {client}")
        annotations[client] = dict(environment_ids=ids, confidence=confidence, embedding=features)
    return annotations


def make_config(root, output, arm, seed, initial, pew, device, *, smoke=False):
    cfg = training_config(root, output, "full", device)
    cfg["seed"] = seed
    cfg["checkpoints"]["load_dir"] = str(initial)
    cfg["method"]["strict_fit_audit"]["loader_seed"] += seed
    cfg["stage5a"] = {"arm": arm, "assign_test_loader": False, "public_membership_seed": 0}
    if arm == "pew_ber":
        old = moderate_arm_config("asymhfl_pew_ber", package_root=root, mode="formal",
                                  output_root=output.parent, device=device)
        fedease = copy.deepcopy(old["method"]["fedease"])
        fedease["pew"]["annotation_root"] = str(pew)
        cfg["stage5a"]["local_objective"] = "ce_ber"
        cfg["stage5a"]["fedease"] = fedease
    else:
        cfg["stage5a"]["local_objective"] = "ssa_poe" if arm in CANDIDATES else "ce"
    if smoke:
        cfg["train"].update(rounds=2, max_local_batches=2)
        cfg["checkpoints"]["save_rounds"] = []
    return cfg


def mix_generators(settings, seed, client, round_idx):
    entropy = [settings["seed"], client, round_idx]
    if seed:
        entropy.insert(1, seed)
    return tuple(np.random.default_rng(child) for child in np.random.SeedSequence(entropy).spawn(2))


def fixed_public_loader(**kwargs):
    settings = read_json(PROTOCOL)
    if (kwargs["public_dataset"] != "cifar100" or kwargs["public_views"] != "tensor"
            or kwargs["download"] or kwargs["num_workers"]):
        raise ValueError("Expected fixed CIFAR-100 archive and standard training view")
    images, labels = _cifar100_train_from_tar(kwargs["cifar100_root"])
    dataset = NumpyImageClassificationDataset(images, labels, transform=torchvision.transforms.ToTensor())
    rng = np.random.default_rng(settings["public_membership_seed"])
    members = rng.choice(np.arange(len(dataset)), size=kwargs["public_size"], replace=False).astype("<i8")
    if len(members) != 5000 or hashlib.sha256(members.tobytes()).hexdigest() != settings["public_membership_sha256"]:
        raise ValueError("Public subset has drifted")
    return DataLoader(Subset(dataset, members.tolist()), batch_size=kwargs["batch_size"], shuffle=True,
                      drop_last=True, num_workers=0, pin_memory=torch.cuda.is_available())


class RecordedView(PrivateView):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows = []

    def __getitem__(self, row):
        self.rows.append(int(row))
        return super().__getitem__(row)


class SeededPair(StaticPrivateBatch):
    def __init__(self, stage, seed, client, round_idx, cache, output, coefficient, norms):
        super().__init__(stage, client, round_idx, cache, output, True, coefficient, norms)
        self.mix.coefficients, self.mix.donors = mix_generators(stage["mixstyle"], seed, client, round_idx)


class Stage5Data:
    def __init__(self, root, output, arm, seed, pew, coefficients):
        self.root, self.output, self.arm, self.seed = root, output, arm, seed
        self.coefficients = coefficients
        self.stage = frozen()
        self.smoke = True  # Traced public and candidate batches also in formal training.
        self.annotations = load_pew(pew, root / "private") if arm == "pew_ber" else {}
        self.views, self.caches, self.pairs = {}, {}, {}
        self.exposures = [0] * 4

    def loaders(self, cfg):
        split = cfg["method"]["strict_fit_audit"]
        settings = {key: split[key] for key in ("audit_ratio", "min_audit_per_class", "min_fit_per_class", "seed")}
        rows = _load_split_file(self.root / SPLIT, num_clients=4, **settings)
        local, splits, counts = [], {}, {}
        for client, (fit, audit) in rows.items():
            directory = self.root / "private" / f"client_{client}"
            images, labels, sources = (np.load(directory / name, allow_pickle=False) for name in FIT_FILES)
            _validate_split(labels=labels, fit_indices=fit, audit_indices=audit, client_id=client)
            indexed = self.arm in CANDIDATES
            if indexed:
                ids, bias = load_aligned_cache(self.root / "cache" / f"client_{client}.npz", fit, sources, labels)
                self.caches[client] = (ids, bias, sources, labels), centered_bias_norms(bias)
            view = RecordedView(images, labels, sources, _private_train_transform(False), indexed)
            self.views[client] = view
            dataset = view
            if self.annotations:
                values = self.annotations[client]
                dataset = EnvironmentAnnotatedDataset(view, values["environment_ids"],
                                                      environment_features=values["embedding"],
                                                      confidence=values["confidence"])
            generator = torch.Generator().manual_seed(int(split["loader_seed"]) * 1009 + client)
            loader = DataLoader(Subset(dataset, fit.tolist()), batch_size=cfg["train"]["batch_size"],
                                shuffle=True, drop_last=True, num_workers=0,
                                pin_memory=torch.cuda.is_available(), generator=generator)
            audit_view = PrivateView(images, labels, sources, _private_test_transform("cifar10"), False)
            splits[client] = StrictClientSplit(client, fit, audit, labels, loader, audit_view)
            counts[client] = torch.bincount(torch.as_tensor(labels[fit], dtype=torch.long), minlength=10).float()
            local.append(loader)
        if self.annotations:
            self.environment_counts = load_client_class_environment_counts(
                self.root / "private", 4, 10, 6, self.annotations, {c: row[0] for c, row in rows.items()},
            )
        else:
            self.environment_counts = {}
        routing = build_client_audit_loaders(splits, batch_size=int(split["audit_batch_size"]), num_workers=0)
        routing = {
            c: TracedLoader(loader, lambda digest, client=c: append(self.output / f"audit_trace_c{client}.jsonl", digest))
            for c, loader in routing.items()
        }
        return local, routing, counts

    def task_loss(self, client, round_idx):
        if self.arm not in CANDIDATES:
            return None
        cache, norms = self.caches[client]
        pair = SeededPair(self.stage, self.seed, client, round_idx, cache, self.output, self.coefficients[client], norms)
        if client in self.pairs:
            raise RuntimeError("Repeated private objective")
        self.pairs[client] = pair
        return pair.loss

    def private_forward(self, client, round_idx):
        if self.arm not in CANDIDATES:
            return None
        pair = self.pairs[client]
        if pair.round != round_idx + 1:
            raise RuntimeError("Wrong private pair round")
        return pair.forward

    def finish_round(self, round_idx, train_cfg):
        batches, size = train_cfg["max_local_batches"], train_cfg["batch_size"]
        used = batches * size
        for c, view in self.views.items():
            # The legacy bounded epoch pulls one additional batch before breaking.
            if len(view.rows) != used + size or len(set(view.rows)) != len(view.rows):
                raise RuntimeError(f"Unexpected fit loading/exposure for client {c}")
            actual = np.asarray(view.rows[:used], dtype="<i8").reshape(batches, size)
            self.exposures[c] += actual.size
            record = {"round": round_idx + 1, "client": c, "samples": used,
                      "rows_sha256": hashlib.sha256(actual.tobytes()).hexdigest(),
                      "first_rows_sha256": hashlib.sha256(actual[0].tobytes()).hexdigest(),
                      "first_row_source_label_sha256": hashlib.sha256(np.stack(
                          (actual[0], view.sources[actual[0]], view.labels[actual[0]])
                      ).astype("<i8").tobytes()).hexdigest(),
                      "pulled_untrained": size}
            if self.arm in CANDIDATES:
                pair = self.pairs.pop(c)
                exposure = pair.exposure(batches, size)
                if exposure.pop("batches") != actual.tolist():
                    raise ValueError("SSA loss rows differ from consumed private rows")
                record.update(exposure)
            append(self.output / "exposure_trace.jsonl", record)
            view.rows.clear()


class Stage5Experiment(JointExperiment):
    def __init__(self, config, data, milestone=None):
        # Vendor model imports reset global RNG to 0 on first use. For a new seed,
        # complete them before the inherited constructor seeds the experiment.
        if config["seed"] > 0:
            add_vendor_paths()
            import_module("Dataset.utils")
        super().__init__(config, data, milestone)

    def run(self):
        with patch.object(rahfl_asymhfl, "build_public_loader", fixed_public_loader), patch.object(
                rahfl_asymhfl, "build_models", self._build_seed_matched_models):
            return super().run()

    def _build_seed_matched_models(self, model_names, num_classes):
        # Preserve the old cold-import timing for Seed 0, including when a CPU
        # replay has already run the legacy arm in this interpreter.
        if self.config["seed"] == 0:
            seed_everything(0)
        return build_models(model_names, num_classes)

    def _load_models_if_configured(self, models):
        if torch.initial_seed() != self.config["seed"]:
            raise ValueError("The model factory changed the configured training RNG seed")
        super()._load_models_if_configured(models)
        directory = Path(self.config["checkpoints"]["load_dir"])
        manifest_path = directory / "manifest.json"
        actual = {str(client): state_digest(model.state_dict()) for client, model in models.items()}
        if manifest_path.is_file():
            manifest = read_json(manifest_path)
            expected = {client: row["tensor_sha256"] for client, row in manifest["clients"].items()}
            if actual != expected:
                raise ValueError("Loaded model initialization differs from the frozen tensors")
        write_json(self.output_dir / "LOADED_INITIALIZATION.json", actual)

    def _local_phase(self, **kwargs):
        data = self.isolated_training
        if data.arm == "pew_ber":
            kwargs["method_cfg"] = {**kwargs["method_cfg"], "cl_module": "fedease",
                                    "fedease": self.config["stage5a"]["fedease"]}
            self._client_class_environment_counts = data.environment_counts
        result = super()._local_phase(**kwargs)
        data.finish_round(kwargs["round_idx"], kwargs["train_cfg"])
        return result


def jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def train(root, output, arm, initial, pew, *, mode, device, confirm_full=False, milestone=None, experiment_type=Stage5Experiment):
    if arm not in ARMS or mode not in ("smoke", "full"):
        raise ValueError("Unknown Stage 5A arm or mode")
    full = mode == "full"
    if full and (not confirm_full or device != "cuda" or not torch.cuda.is_available()
                 or "V100" not in torch.cuda.get_device_name() or torch.version.cuda != "11.8"):
        raise ValueError("Explicit approval and CUDA 11.8 V100 are required for formal training")
    settings = read_json(PROTOCOL)
    seed = settings["training_seed"]
    manifest = verified_initialization(initial, seed)
    input_manifest = check_training(root)
    source = sources()
    if full:
        lock = read_json(LOCK)
        if (source != lock["sources"] or sha256(initial / "manifest.json") != lock["initialization_manifest_sha256"]
                or sha256(root / "TRAINING_INPUT.json") != lock["training_input_manifest_sha256"]):
            raise ValueError("Stage 5A source or input fingerprint differs from the engineering lock")
    if (arm == "pew_ber") != (pew is not None):
        raise ValueError("Only A1 may receive the frozen learned PEW sidecar, which is required for A1")
    allocations = {"naive": [0.5] * 4}
    if arm == "static_prop":
        _, _, static = verified_coefficients(root, freeze())
        allocations.update(static)
    cfg = make_config(root, output, arm, seed, initial, pew, device, smoke=not full)
    output.mkdir(parents=True, exist_ok=False)
    data = Stage5Data(root, output, arm, seed, pew, allocations.get(arm))
    experiment = experiment_type(cfg, data, milestone)
    receipt = {
        "arm": arm, "training_seed": seed, "mode": mode, "lambda_by_client": allocations.get(arm),
        "declared_objective": cfg["stage5a"]["local_objective"], "source_sha256": source,
        "input_files": input_manifest["files"], "initialization": manifest,
        "pew_annotation_sha256": settings["pew_sha256"] if pew else None,
        "config_sha256": sha256(output / "config.resolved.json"),
        "public_membership_sha256": settings["public_membership_sha256"],
        "torch": str(torch.__version__), "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name() if full else device,
    }
    write_json(output / "RUN_STARTED.json", receipt)
    print(f"[stage5a] arm={arm} training_seed={seed} lambda_by_client={allocations.get(arm)}", flush=True)
    start = perf_counter()
    experiment.run()
    with (output / "metrics.csv").open(encoding="utf-8", newline="") as handle:
        metrics = list(csv.DictReader(handle))
    rounds = cfg["train"]["rounds"]
    batches = cfg["train"]["max_local_batches"]
    if ([int(row["round"]) for row in metrics] != list(range(rounds))
            or any(row["avg_acc"] or row["wcca"] or row["cfg"] for row in metrics)
            or not all(math.isfinite(float(row[k])) for row in metrics for k in ("local_loss", "col_loss"))):
        raise ValueError("Training metrics incomplete, nonfinite or unexpectedly evaluated")
    calls = {"public": rounds * 32, "routing": rounds * 24, "private": rounds * 4 * batches, "other": 0}
    if experiment.calls != calls or data.exposures != [rounds * batches * 64] * 4:
        raise ValueError(f"Forward or exposure budget mismatch: {experiment.calls}, {data.exposures}")
    trace = ("exposure_trace", "local_batch_trace", "public_trace", *(f"audit_trace_c{c}" for c in range(4)))
    if arm in CANDIDATES:
        trace += ("cc_mix_trace", "alignment_trace")
    trace_hash = {name: sha256(output / f"{name}.jsonl") for name in trace}
    if full:
        planned = lock["full_cpu_plan"]
        exposure = jsonl(output / "exposure_trace.jsonl")
        for column, expected in planned["identity_digests"].items():
            actual = hashlib.sha256("".join(row[column] for row in exposure).encode()).hexdigest()
            if expected != actual:
                raise ValueError(f"Actual full private trajectory mismatch: {column}")
        if text_hash(output / "local_batch_trace.jsonl") != planned["local_first_trace_sha256"]:
            raise ValueError("Actual full first augmented batch trace differs from the CPU plan")
        if arm in CANDIDATES and text_hash(output / "cc_mix_trace.jsonl") != planned["mix_trace_sha256"]:
            raise ValueError("Actual full MixStyle trace differs from the CPU plan")
    shas = {
        str(r): {f"client_{c}.pt": sha256(output / "checkpoints" / (f"round_{r:03d}" if r != rounds else "")
                                        / f"client_{c}.pt") for c in range(4)}
        for r in [*cfg["checkpoints"]["save_rounds"], rounds]
    }
    result = {**receipt, "status": "training_complete_dev_pending" if full else "cpu_smoke_complete",
              "completed_rounds": rounds, "checkpoint_sha256_by_round": shas, "trace_sha256": trace_hash,
              "loaded_initialization_sha256": sha256(output / "LOADED_INITIALIZATION.json"),
              "exposure_by_client": data.exposures, "backbone_forwards": experiment.calls,
              "training_seconds": perf_counter() - start}
    write_json(output / "TRAINING_COMPLETE.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--pew", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.input.resolve(), args.output.resolve(), args.arm, args.initialization.resolve(),
          args.pew.resolve() if args.pew else None, mode="smoke", device="cpu")
