"""Fit-only fixed-model gradient diagnosis for the two Stage 3 PoE inputs."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fedprime.models.factory import build_models, forward_logits
from scripts.analyze_cle_v2_factorial import load_state

from .cc_mix import PrivateMixStyle
from .cc_mix_train import MODELS, training_config
from .gate0 import verify, write_json
from .pilot_train import PilotData, tensor_hash
from .ssa_mixstyle_data import check_training, frozen
from .ssa_mixstyle_evaluate import locked_history
from .ssa_mixstyle_train import batch_bias, blended_bias


def logit_diagnostics(logits, labels, original, mixed, strength):
    truth = F.one_hot(labels, num_classes=logits.shape[1])
    methods = {}
    grads = {}
    for name, offset in (("ce", torch.zeros_like(original)), ("naive", original), ("aligned", mixed)):
        controlled = logits.detach().requires_grad_(True)
        adjusted = controlled + strength * offset.detach()
        probability = adjusted.detach().softmax(dim=1)
        grad, = torch.autograd.grad(F.cross_entropy(adjusted, labels, reduction="sum"), (controlled,))
        torch.testing.assert_close(grad, probability - truth, atol=2e-7, rtol=2e-6)
        methods[name] = torch.stack(
            ((probability * truth).sum(dim=1), (grad * truth).sum(dim=1), grad.norm(dim=1)), dim=1
        ).tolist()
        grads[name] = grad
    cos = {}
    for a, b in (("naive", "ce"), ("aligned", "ce"), ("aligned", "naive")):
        cos[f"{a}_vs_{b}"] = F.cosine_similarity(grads[a], grads[b], dim=1).clamp(-1, 1).tolist()
    return methods, cos


def statistics_rows(rows, stage):
    settings = stage["diagnostic"]
    bins = ("inactive", "active", "keep_low", "keep_mid", "keep_high", "same_label", "different_label")
    result = {}
    for name in bins:
        selected = []
        for row in rows:
            if not row["active"]:
                actual = ("inactive",)
            else:
                t = row["keep"]
                bucket = ("keep_low" if t <= settings["keep_low_max"]
                          else "keep_high" if t >= settings["keep_high_min"] else "keep_mid")
                actual = ("active", bucket, "same_label" if row["y"] == row["donor_y"] else "different_label")
            if name in actual:
                selected.append(row)
        if not selected:
            result[name] = {"n": 0}
            continue
        values = np.asarray([[r["methods"][name] for name in ("ce", "naive", "aligned")] for r in selected])
        directions = {name: float(np.mean([r["gradient_cosine"][name] for r in selected]))
                      for name in selected[0]["gradient_cosine"]}
        dy = values[:, 2, 1] - values[:, 1, 1]
        result[name] = {
            "n": len(selected), "mean_prob_dy_gradnorm": dict(zip(("ce", "naive", "aligned"), values.mean(0).tolist())),
            "mean_aligned_minus_naive_target_gradient": float(dy.mean()),
            "fraction_abs_target_gradient_larger": float((np.abs(values[:, 2, 1]) > np.abs(values[:, 1, 1]) + 1e-7).mean()),
            "mean_gradient_cosine": directions,
        }
    return result


def diagnose(training, stage2_freeze, output):
    stage = frozen()
    check_training(training)
    lock = locked_history(stage2_freeze, stage)["asymhfl_erm"]
    cfg = training_config(training, output, "smoke", "cpu")
    batches = stage["diagnostic"]["fit_batches_per_client"]
    torch.manual_seed(stage["diagnostic"]["seed"])
    pilot_data = PilotData(training, output.parent, stage["ssa"]["strength"], stage["ssa"]["eta"], False)
    loaders, _, _ = pilot_data.loaders(cfg)
    models = build_models(MODELS, 10)
    result = []
    for client, loader in enumerate(loaders):
        model = models[client]
        tag = f"client_{client}.pt"
        path = Path(lock["checkpoint_root"]) / tag
        verify(path, lock["sha256"][tag])
        model.load_state_dict(load_state(path), strict=True)
        model.eval()
        before = tensor_hash(*model.state_dict().values())
        fit = iter(loader)
        for batch in range(batches):
            images, labels, identity = next(fit)
            event = []
            def capture(_batch, active, donors, keep):
                if not active:
                    raise ValueError("Conditional active probe unexpectedly disabled")
                event.append((donors, keep))
            conditional = PrivateMixStyle({**stage["mixstyle"], "probability": 1.0}, "permutation",
                                          client, batch, capture)
            with torch.no_grad():
                original_logits = forward_logits(model, images)
                mixed_logits = conditional(model, images, labels, batch)
            (donors, keep), = event
            original = batch_bias(pilot_data.cache[client], identity, labels, original_logits)
            donor = original[donors]
            synced = blended_bias(original, donors, keep)
            for active, logits, used in ((False, original_logits, original), (True, mixed_logits, synced)):
                methods, cosine = logit_diagnostics(logits, labels, original, used, stage["ssa"]["strength"])
                for row in range(len(labels)):
                    donor_index = int(donors[row]) if active else None
                    result.append({
                        "client": client, "batch": batch, "row": int(identity[0][row]), "source": int(identity[1][row]),
                        "y": int(labels[row]), "active": active, "keep": float(keep[row]) if active else None,
                        "donor_index": donor_index, "donor_y": int(labels[donor_index]) if active else None,
                        "bias_i": original[row].tolist(), "bias_j": donor[row].tolist() if active else None,
                        "bias_mix": used[row].tolist(), "methods": {k: v[row] for k,v in methods.items()},
                        "gradient_cosine": {k: v[row] for k,v in cosine.items()},
                    })
        if tensor_hash(*model.state_dict().values()) != before or any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Fit-only diagnostic altered a model")
    write_json(output, {
        "scope": "fixed round-40 ERM, fit only, one original and one conditionally active forward per batch, no update",
        "units": "per-sample unreduced logit gradients; columns are correct-class probability, gradient and full norm",
        "buckets": stage["diagnostic"], "summary": statistics_rows(result, stage),
        "per_client": {str(c): statistics_rows([r for r in result if r["client"] == c], stage) for c in range(4)},
        "rows": result,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "stage2-freeze", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.input.resolve(), args.stage2_freeze.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
