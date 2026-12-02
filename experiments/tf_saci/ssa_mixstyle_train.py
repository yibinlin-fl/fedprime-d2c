"""Train either Stage 3 joint arm with the unchanged strict AsymHFL loop."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision

from .cc_mix import PrivateMixStyle
from .cc_mix_train import MODELS, training_config
from .gate0 import REPO, sha256, write_json
from .pilot_train import PilotData, PilotExperiment, append, tensor_hash
from .ssa import ssa_loss
from .ssa_mixstyle_data import PROTOCOL, check_training, frozen


ARMS = ("ssa_mixstyle_naive", "ssa_mixstyle_aligned")


def blended_bias(bias, donors, keep):
    """Interpolate the two detached, fixed class-logit vectors with the real mix."""
    bias = bias.detach()
    donors = torch.as_tensor(donors, device=bias.device, dtype=torch.long)
    keep = torch.as_tensor(keep, device=bias.device, dtype=bias.dtype).detach().reshape(-1, 1)
    return torch.lerp(bias[donors], bias, keep)


def batch_bias(cache, identity, labels, logits):
    ids, bias, sources, targets = cache
    rows, source = (value.detach().cpu().numpy() for value in identity)
    indices = np.searchsorted(ids, rows)
    if (
        np.any(indices >= len(ids)) or not np.array_equal(ids[indices], rows)
        or not np.array_equal(sources[rows], source)
        or not np.array_equal(targets[rows], labels.detach().cpu().numpy())
    ):
        raise ValueError("SSA fit row/source/label mismatch in Stage 3")
    return torch.as_tensor(bias[indices], device=logits.device, dtype=logits.dtype)


class JointPrivateBatch:
    """Pair a private forward with its classification loss for one client/round."""

    def __init__(self, stage, aligned, client, round_idx, cache, output=None, smoke=False):
        self.ssa = stage["ssa"]
        self.aligned = aligned
        self.client = client
        self.round = round_idx + 1
        self.cache = cache
        self.output = output
        self.smoke = smoke
        self.pending = None
        self.mix = PrivateMixStyle(stage["mixstyle"], "permutation", client, round_idx, self.capture)

    def capture(self, batch, active, donors, keep):
        self.pending = batch, active, donors, keep

    def forward(self, model, images, labels, batch):
        if self.pending is not None:
            raise RuntimeError("Previous private mix has no matching classification loss")
        try:
            return self.mix(model, images, labels, batch)
        except BaseException:
            self.pending = None
            raise

    def loss(self, logits, labels, identity, batch, images):
        record, self.pending = self.pending, None
        if record is None or record[0] != batch:
            raise RuntimeError("Classification loss received no matching private mix")
        _, active, donors, keep = record
        original = batch_bias(self.cache, identity, labels, logits)
        used = blended_bias(original, donors, keep) if self.aligned and active else original
        value = ssa_loss(logits, labels, used, strength=self.ssa["strength"], poe_weight=self.ssa["eta"])
        if self.output is not None and (batch == 0 or self.smoke):
            append(self.output / "cc_mix_trace.jsonl", {
                "round": self.round, "client": self.client, "batch": batch, "active": active,
                "donor_rows": donors.tolist() if active else None, "keep": keep.tolist() if active else None,
            })
            append(self.output / "alignment_trace.jsonl", {
                "round": self.round, "client": self.client, "batch": batch,
                "identity_sha256": tensor_hash(*identity, labels),
                "original_bias_sha256": tensor_hash(original), "used_bias_sha256": tensor_hash(used),
                "changed_rows": int((used != original).any(dim=1).sum().item()),
            })
        return value


class JointData(PilotData):
    def __init__(self, root, output, stage, arm, smoke):
        super().__init__(root, output, stage["ssa"]["strength"], stage["ssa"]["eta"], smoke)
        self.stage = stage
        self.aligned = stage["arms"][arm]
        self.awaiting_forward = {}

    def task_loss(self, client, round_idx):
        if client in self.awaiting_forward:
            raise RuntimeError("Previous private classification loss has no matching forward")
        pair = JointPrivateBatch(self.stage, self.aligned, client, round_idx, self.cache[client],
                                 self.output, self.smoke)
        self.awaiting_forward[client] = pair
        return pair.loss

    def private_forward(self, client, round_idx):
        pair = self.awaiting_forward.pop(client)
        if pair.round != round_idx + 1:
            raise RuntimeError("Private pair belongs to another round")
        return pair.forward



class JointExperiment(PilotExperiment):
    def __init__(self, config, data, milestone):
        super().__init__(config, data, milestone)
        self.calls = dict.fromkeys(("public", "routing", "private", "other"), 0)
        self.phase = "other"
        self.forward_hooks = []

    def run(self):
        try:
            return super().run()
        finally:
            for hook in self.forward_hooks:
                hook.remove()

    def _load_models_if_configured(self, models):
        super()._load_models_if_configured(models)
        def count_backbone(_module, _args):
            self.calls[self.phase] += 1
        self.forward_hooks = [
            model.backbone.register_forward_pre_hook(count_backbone) for model in models.values()
        ]

    def _count_phase(self, phase, function, *args, **kwargs):
        previous, self.phase = self.phase, phase
        try:
            return function(*args, **kwargs)
        finally:
            self.phase = previous

    def _evaluate_private_loaders(self, *args, **kwargs):
        return self._count_phase("routing", super()._evaluate_private_loaders, *args, **kwargs)

    def _collaborative_phase(self, **kwargs):
        return self._count_phase("public", super()._collaborative_phase, **kwargs)

    def _local_phase(self, **kwargs):
        return self._count_phase("private", super()._local_phase, **kwargs)


def source_hashes():
    paths = (
        "experiments/tf_saci/ssa_mixstyle_train.py", "experiments/tf_saci/ssa_mixstyle_data.py",
        "experiments/tf_saci/ssa.py", "experiments/tf_saci/cc_mix.py", "experiments/tf_saci/cc_mix_train.py",
        "experiments/tf_saci/pilot_train.py", "experiments/tf_saci/pilot_data.py",
        "fedprime/methods/local_rahfl.py", "fedprime/methods/rahfl_asymhfl.py",
        "scripts/run_cle_v2_moderate.py", "scripts/openi_tf_saci_ssa_mixstyle_entry.py",
    )
    return {p: hashlib.sha256((REPO / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


def train(root, output, arm, mode, device, *, confirm_full=False, milestone=None):
    stage = frozen()
    if arm not in ARMS or arm not in stage["arms"] or mode not in ("smoke", "full"):
        raise ValueError("Unknown Stage 3 arm or mode")
    if mode == "full" and (not confirm_full or device != "cuda" or not torch.cuda.is_available()
                           or "V100" not in torch.cuda.get_device_name()):
        raise ValueError("Full Stage 3 training requires explicit approval and a CUDA V100")
    check_training(root)
    if output.exists():
        raise FileExistsError(output)
    cfg = training_config(root, output, mode, device)
    data = JointData(root, output, stage, arm, mode == "smoke")
    experiment = JointExperiment(cfg, data, milestone)
    receipt = {
        "arm": arm, "mode": mode, "aligned": stage["arms"][arm], "stage_sha256": sha256(PROTOCOL),
        "input_manifest_sha256": stage["input_manifest_sha256"], "source_sha256": source_hashes(),
        "config_sha256": sha256(output / "config.resolved.json"), "ssa": stage["ssa"],
        "mixstyle": stage["mixstyle"], "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": str(torch.__version__), "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda, "scientific_evidence": False,
    }
    write_json(output / "RUN_STARTED.json", receipt)
    started = perf_counter()
    experiment.run()
    calls = experiment.calls
    duration = perf_counter() - started
    with (output / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rounds = cfg["train"]["rounds"]
    if ([int(row["round"]) for row in rows] != list(range(rounds))
        or any(row["avg_acc"] or row["wcca"] or row["cfg"] for row in rows)
        or not all(math.isfinite(float(r[k])) for r in rows for k in ("local_loss", "col_loss"))):
        raise RuntimeError("Stage 3 training trace is incomplete, nonfinite or unexpectedly evaluated")
    fit = sha256(output / "local_batch_trace.jsonl")
    mix = sha256(output / "cc_mix_trace.jsonl")
    if mode == "full" and (fit != stage["frozen_first_fit_batch_sha256"]
                           or mix != stage["frozen_vanilla_mix_trace_sha256"]):
        raise RuntimeError("Private inputs or MixStyle draws differ from the frozen full trajectories")
    if calls["private"] != rounds * len(MODELS) * cfg["train"]["max_local_batches"]:
        raise RuntimeError("Private training did not perform exactly one backbone forward per batch")
    checkpoint_rounds = stage["checkpoint_rounds"] if mode == "full" else [rounds]
    shas = {
        str(r): {
            name: sha256(output / "checkpoints" / (f"round_{r:03d}" if r != rounds else "") / name)
            for name in (f"client_{c}.pt" for c in range(len(MODELS)))
        } for r in checkpoint_rounds
    }
    write_json(output / "TRAINING_COMPLETE.json", {
        **receipt, "status": "training_complete_dev_pending", "completed_rounds": rounds,
        "checkpoint_sha256_by_round": shas, "fit_trace_sha256": fit, "mix_trace_sha256": mix,
        "alignment_trace_sha256": sha256(output / "alignment_trace.jsonl"),
        "training_seconds": duration, "peak_cuda_memory_mb": max(float(r["peak_cuda_memory_mb"] or 0) for r in rows),
        "backbone_forwards": calls,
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
