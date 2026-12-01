"""Run one CC-Mix arm in sealed, standard-view AsymHFL training."""

import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset

from fedprime.data.loaders import _private_test_transform, _private_train_transform
from fedprime.data.strict_fit_audit import StrictClientSplit, _load_split_file, _validate_split, build_client_audit_loaders
from scripts.run_cle_v2_moderate import moderate_arm_config

from .cc_mix import PrivateMixStyle
from .cc_mix_data import MANIFEST, SETUP, STAGE, validate_training
from .gate0 import FIT_FILES, SPLIT, read_json, sha256, write_json
from .pilot_train import PilotExperiment, PrivateView, TracedLoader, append


ARMS = tuple(read_json(STAGE)["donors"])
MODELS = ["ResNet10", "ResNet12", "ShuffleNet", "Mobilenetv2"]
FIT_AUDIT = [(8501, 1499), (8500, 1500), (8496, 1504), (8498, 1502)]


def training_config(root, output, mode, device):
    cfg = moderate_arm_config("asymhfl_erm", package_root=root, mode="formal", output_root=output.parent, device=device)
    cfg["experiment_name"] = output.name
    cfg["data"]["private_root"] = str(root / "private")
    cfg["method"]["strict_fit_audit"]["split_path"] = str(root / SPLIT)
    cfg["checkpoints"]["save_rounds"] = read_json(STAGE)["checkpoint_rounds"][:-1]
    frozen = read_json(SETUP)["backbone_protocol"]
    expected = {key: frozen[key] for key in ("pretrain_epochs", "rounds", "local_epochs",
                                              "public_batch_size", "public_batches_per_round")}
    expected.update(batch_size=frozen["private_batch_size"],
                    max_local_batches=frozen["max_local_batches_per_client_per_round"],
                    optimizer={"name": "adam", "lr": 0.001, "weight_decay": 0.0}, max_grad_norm=5.0)
    if (any(cfg["train"].get(key) != value for key, value in expected.items())
            or cfg["seed"] != frozen["training_seed"] or cfg["models"]["names"] != MODELS
            or cfg["method"]["communication"] != frozen["communication"]
            or cfg["method"]["local_loader_mode"] != "standard"
            or cfg["method"]["cl_module"] != "none" or cfg["method"]["lambda_jsd"] != 0
            or cfg["method"]["strict_fit_audit"]["loader_seed"] != frozen["fit_loader_seed"]
            or cfg["data"]["public_size"] != 5000):
        raise ValueError("Runner drifted from the frozen moderate protocol")
    if mode == "smoke":
        smoke = read_json(STAGE)["smoke"]
        cfg["train"].update({k: smoke[k] for k in ("rounds", "max_local_batches")})
        cfg["data"]["public_size"] = smoke["public_size"]
        cfg["checkpoints"]["save_rounds"] = []
    return cfg


class CCMixData:
    def __init__(self, root, output, arm, smoke):
        self.root = root
        self.output = output
        self.smoke = smoke
        stage = read_json(STAGE)
        self.settings = stage["mixstyle"]
        self.strategy = stage["donors"][arm]

    def loaders(self, cfg):
        split_cfg = cfg["method"]["strict_fit_audit"]
        settings = {key: split_cfg[key] for key in ("audit_ratio", "min_audit_per_class", "min_fit_per_class", "seed")}
        rows = _load_split_file(self.root / SPLIT, num_clients=len(MODELS), **settings)
        loaders, splits, counts = [], {}, {}
        for c, (fit_count, audit_count) in enumerate(FIT_AUDIT):
            directory = self.root / "private" / f"client_{c}"
            images, labels, sources = (np.load(directory / name, allow_pickle=False) for name in FIT_FILES)
            fit, audit = rows[c]
            _validate_split(labels=labels, fit_indices=fit, audit_indices=audit, client_id=c)
            if (len(fit), len(audit)) != (fit_count, audit_count):
                raise ValueError(f"Wrong frozen split sizes for client {c}")
            fit_view = PrivateView(images, labels, sources, _private_train_transform(False), False)
            audit_view = PrivateView(images, labels, sources, _private_test_transform("cifar10"), False)
            gen = torch.Generator().manual_seed(int(split_cfg["loader_seed"]) * 1009 + c)
            loader = DataLoader(Subset(fit_view, fit.tolist()), batch_size=cfg["train"]["batch_size"],
                                shuffle=True, drop_last=True, num_workers=0, generator=gen,
                                pin_memory=cfg["device"] == "cuda")
            loaders.append(loader)
            splits[c] = StrictClientSplit(c, fit, audit, labels, loader, audit_view)
            counts[c] = torch.bincount(torch.as_tensor(labels[fit], dtype=torch.long), minlength=10).float()
        routing = build_client_audit_loaders(splits, batch_size=int(split_cfg["audit_batch_size"]), num_workers=0)
        if self.smoke:
            for c, loader in routing.items():
                path = self.output / f"audit_trace_c{c}.jsonl"
                routing[c] = TracedLoader(loader, lambda digest, f=path: append(f, digest))
        return loaders, routing, counts

    def task_loss(self, client, round_idx):
        return None  # The parent runner will use ordinary mean CE.

    def private_forward(self, client, round_idx):
        def trace(batch, active, donors, keep):
            if batch == 0 or self.smoke:
                append(self.output / "cc_mix_trace.jsonl", {
                    "round": round_idx + 1, "client": client, "batch": batch, "active": active,
                    "donor_rows": donors.tolist() if active else None,
                    "keep": keep.tolist() if active else None,
                })
        return PrivateMixStyle(self.settings, self.strategy, client, round_idx, trace)


def train(root, output, arm, mode, device, *, confirm_full=False, milestone=None):
    if arm not in ARMS or mode not in ("smoke", "full"):
        raise ValueError("Unknown CC-Mix arm or mode")
    if mode == "full" and (not confirm_full or device != "cuda" or not torch.cuda.is_available()
                           or "V100" not in torch.cuda.get_device_name()):
        raise ValueError("The full run requires explicit approval and a CUDA V100")
    validate_training(root)
    if output.exists():
        raise FileExistsError(output)
    config = training_config(root, output, mode, device)
    stage = read_json(STAGE)
    data = CCMixData(root, output, arm, mode == "smoke")
    experiment = PilotExperiment(config, data, milestone)
    source_paths = [Path(__file__), STAGE.parent / "cc_mix.py", STAGE.parent / "cc_mix_data.py",
                    STAGE.parent / "pilot_train.py", STAGE.parents[2] / "fedprime/methods/rahfl_asymhfl.py",
                    STAGE.parents[2] / "fedprime/methods/local_rahfl.py"]
    receipt = {
        "arm": arm, "mode": mode, "stage_sha256": sha256(STAGE), "input_manifest_sha256": sha256(root / MANIFEST),
        "config_sha256": sha256(output / "config.resolved.json"),
        "source_sha256": {p.name: sha256(p) for p in source_paths},
        "donor_strategy": stage["donors"][arm], "mixstyle": stage["mixstyle"],
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": str(torch.__version__), "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
        "scientific_evidence": False,
    }
    write_json(output / "RUN_STARTED.json", receipt)
    started = perf_counter()
    experiment.run()
    with (output / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if ([int(row["round"]) for row in rows] != list(range(config["train"]["rounds"]))
        or any(row["avg_acc"] or row["wcca"] or row["cfg"] for row in rows)
        or not all(math.isfinite(float(row[key])) for row in rows for key in ("local_loss", "col_loss"))):
        raise RuntimeError("Missing rounds, non-finite losses, or evaluation during training")
    trace_sha = sha256(output / "local_batch_trace.jsonl")
    if mode == "full" and trace_sha != stage["frozen_first_fit_batch_sha256"]:
        raise RuntimeError("First-fit-batch trajectory differs from the frozen baselines")
    names = [f"client_{c}.pt" for c in range(len(MODELS))]
    checkpoint_shas = {
        str(r): {name: sha256(output / "checkpoints" / (f"round_{r:03d}" if r < len(rows) else "") / name)
                 for name in names}
        for r in (stage["checkpoint_rounds"] if mode == "full" else [len(rows)])
    }
    write_json(output / "TRAINING_COMPLETE.json", {
        **receipt, "status": "training_complete_dev_pending", "completed_rounds": len(rows),
        "checkpoint_sha256_by_round": checkpoint_shas, "fit_trace_sha256": trace_sha,
        "mix_trace_sha256": sha256(output / "cc_mix_trace.jsonl"),
        "training_seconds": perf_counter() - started,
        "peak_cuda_memory_mb": max(float(row["peak_cuda_memory_mb"] or 0) for row in rows),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--confirm-full", action="store_true")
    args = parser.parse_args()
    train(args.input.resolve(), args.output.resolve(), args.arm, args.mode, args.device, confirm_full=args.confirm_full)


if __name__ == "__main__":
    main()
