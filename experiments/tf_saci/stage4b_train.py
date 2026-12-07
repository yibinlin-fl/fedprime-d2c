"""Run A8 or A9 through the frozen A6 forward and private classification path."""

import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision

from .cc_mix_train import training_config
from .gate0 import sha256, write_json
from .pilot_train import append
from .ssa_mixstyle_data import frozen
from .ssa_mixstyle_train import JointData, JointExperiment, JointPrivateBatch
from .stage4b_policy import ARMS, FREEZE, centered_bias_norms, freeze, source_hashes, text_hash, verified_coefficients


TRACES = {"fit": "local_batch_trace.jsonl", "mix": "cc_mix_trace.jsonl",
          "alignment": "alignment_trace.jsonl", "exposure": "exposure_trace.jsonl"}


class StaticPrivateBatch(JointPrivateBatch):
    def __init__(self, stage, client, round_idx, cache, output, smoke, coefficient, norms):
        super().__init__(stage, False, client, round_idx, cache, output, smoke)
        self.ssa = {**self.ssa, "strength": coefficient}
        self.norms = norms
        self.batches = []

    def loss(self, logits, labels, identity, batch, images):
        value = super().loss(logits, labels, identity, batch, images)
        if batch != len(self.batches):
            raise ValueError("Nonconsecutive private classification batches")
        self.batches.append(identity[0].detach().cpu().numpy().tolist())
        return value

    def exposure(self, expected_batches, batch_size):
        if len(self.batches) != expected_batches or any(len(b) != batch_size for b in self.batches):
            raise ValueError("Unexpected private exposure count or batch size")
        rows = np.asarray(self.batches, dtype=np.int64)
        if len(np.unique(rows)) != rows.size:
            raise ValueError("Private rows repeated within a one-epoch round")
        # batch_bias already verifies each row, source ID, and label against the cache.
        indices = np.searchsorted(self.cache[0], rows)
        coefficient = self.ssa["strength"]
        return {
            "round": self.round, "client": self.client, "lambda": coefficient, "batches": self.batches,
            "samples": rows.size, "sum_lambda": coefficient * rows.size,
            "sum_lambda_centered_bias_l2": coefficient * float(self.norms[indices].sum()),
        }


class StaticData(JointData):
    def __init__(self, root, output, stage, coefficients, smoke):
        super().__init__(root, output, stage, "ssa_mixstyle_naive", smoke)
        self.coefficients = tuple(coefficients)
        self.pairs = {}
        self.totals = {c: dict(samples=0, sum_lambda=0.0, sum_lambda_centered_bias_l2=0.0) for c in range(4)}

    def loaders(self, cfg):
        result = super().loaders(cfg)
        self.norms = {c: centered_bias_norms(cache[1]) for c, cache in self.cache.items()}
        return result

    def task_loss(self, client, round_idx):
        if client in self.pairs or client in self.awaiting_forward:
            raise RuntimeError("Previous private pair was not consumed")
        pair = StaticPrivateBatch(self.stage, client, round_idx, self.cache[client], self.output,
                                  self.smoke, self.coefficients[client], self.norms[client])
        self.awaiting_forward[client] = self.pairs[client] = pair
        return pair.loss

    def finish_round(self, train_cfg):
        if self.awaiting_forward or set(self.pairs) != set(self.totals):
            raise RuntimeError("Round did not consume exactly one private pair per client")
        for client, pair in self.pairs.items():
            row = pair.exposure(train_cfg["max_local_batches"], train_cfg["batch_size"])
            report = self.totals[client]
            for key in report:
                report[key] += row[key]
            append(self.output / TRACES["exposure"], row)
        self.pairs.clear()


class StaticExperiment(JointExperiment):
    def _local_phase(self, **kwargs):
        value = super()._local_phase(**kwargs)
        self.isolated_training.finish_round(kwargs["train_cfg"])
        return value


def train(root, output, arm, mode, device, *, confirm_full=False, milestone=None):
    settings, stage = freeze(), frozen()
    if arm not in ARMS or mode not in ("smoke", "full"):
        raise ValueError("Unknown Stage 4B arm or mode")
    if mode == "full" and (not confirm_full or device != "cuda" or not torch.cuda.is_available()
                           or "V100" not in torch.cuda.get_device_name() or torch.version.cuda != "11.8"):
        raise ValueError("Full Stage 4B training requires explicit approval and a CUDA 11.8 V100")
    if output.exists():
        raise FileExistsError(output)
    fit, _, allocations = verified_coefficients(root, settings)
    cfg = training_config(root, output, mode, device)
    data = StaticData(root, output, stage, allocations[arm], mode == "smoke")
    experiment = StaticExperiment(cfg, data, milestone)
    receipt = {
        "arm": arm, "mode": mode, "aligned": False, "stage_sha256": text_hash(FREEZE),
        "input_manifest_sha256": stage["input_manifest_sha256"], "archive_sha256": stage["archive_sha256"],
        "source_sha256": source_hashes(), "config_sha256": sha256(output / "config.resolved.json"),
        "mixstyle": stage["mixstyle"], "ssa": {"feature": stage["ssa"]["feature"], "eta": stage["ssa"]["eta"]},
        "lambda_by_client": allocations[arm], "fit_statistics": fit,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": str(torch.__version__), "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda, "scientific_evidence": False,
    }
    write_json(output / "RUN_STARTED.json", receipt)
    print(f"[stage4b] {arm} frozen lambda_by_client={allocations[arm]}", flush=True)
    started = perf_counter()
    experiment.run()
    duration = perf_counter() - started
    with (output / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        metrics = list(csv.DictReader(stream))
    rounds = cfg["train"]["rounds"]
    if ([int(row["round"]) for row in metrics] != list(range(rounds))
        or any(row["avg_acc"] or row["wcca"] or row["cfg"] for row in metrics)
        or not all(math.isfinite(float(r[k])) for r in metrics for k in ("local_loss", "col_loss"))):
        raise RuntimeError("Training trace is incomplete, nonfinite or unexpectedly evaluated")
    hashes = {f"{key}_trace_sha256": sha256(output / name) for key, name in TRACES.items()}
    count = rounds * cfg["train"]["max_local_batches"] * cfg["train"]["batch_size"]
    if any(row["samples"] != count for row in data.totals.values()):
        raise RuntimeError("Private exposure violated the per-client budget")
    calls = experiment.calls
    if calls["private"] != rounds * 4 * cfg["train"]["max_local_batches"] or calls["other"] != 0:
        raise RuntimeError("Backbone forwards violated the train contract")
    if mode == "full" and (
        hashes["fit_trace_sha256"] != stage["frozen_first_fit_batch_sha256"]
        or hashes["mix_trace_sha256"] != stage["frozen_vanilla_mix_trace_sha256"]
        or [row["samples"] for row in data.totals.values()] != settings["planned_exposures"]
        or calls != settings["full_backbone_forwards"]
    ):
        raise RuntimeError("Training violated the frozen full trajectories or budget")
    checkpoint_rounds = stage["checkpoint_rounds"] if mode == "full" else [rounds]
    shas = {
        str(r): {f"client_{c}.pt": sha256(output / "checkpoints" / (f"round_{r:03d}" if r != rounds else "")
                                        / f"client_{c}.pt") for c in range(4)}
        for r in checkpoint_rounds
    }
    write_json(output / "TRAINING_COMPLETE.json", {
        **receipt, **hashes, "status": "training_complete_dev_pending", "completed_rounds": rounds,
        "checkpoint_sha256_by_round": shas, "exposure_by_client": data.totals, "backbone_forwards": calls,
        "training_seconds": duration, "peak_cuda_memory_mb": max(float(r["peak_cuda_memory_mb"] or 0) for r in metrics),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--confirm-full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.input.resolve(), args.output.resolve(), args.arm, args.mode, args.device, confirm_full=args.confirm_full)
