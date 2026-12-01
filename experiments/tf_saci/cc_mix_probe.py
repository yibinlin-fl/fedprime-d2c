"""Bounded, fit-only feature and BER gradient probes with frozen checkpoints."""

import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from fedprime.data.loaders import dataset_stats, normalize_batch
from fedprime.models.factory import build_models, forward_logits
from scripts.analyze_cle_v2_factorial import load_state

from .cc_mix import donor_indices, mixed_forward, stem_activation, style_stats
from .cc_mix_data import STAGE, load_moderate, validate_training
from .cc_mix_train import MODELS
from .gate0 import SPLIT, read_json, verify, write_json
from .ssa import fit_oof


BER_OBJECTIVES = ("erm", "class_balanced_ce", "environment_only_ber", "full_ber")
PROBE_KEEP = (0.2, 0.5, 0.8)
FOCAL = (0, 6, 8)  # airplane, frog, ship


def weights(y, groups, minimum):
    counts = np.bincount(y * 6 + groups, minlength=60).reshape(10, 6)
    valid = counts >= minimum
    eligible = np.where(valid, counts, 0)
    class_counts = eligible.sum(1, keepdims=True)
    empirical_class = class_counts / class_counts.sum()
    uniform_class = (class_counts > 0) / (class_counts > 0).sum()
    support = np.sqrt(np.minimum(eligible, 32))
    empirical_env = np.divide(eligible, class_counts, out=np.zeros_like(counts, dtype=float),
                              where=class_counts > 0)
    ber_env = support / np.maximum(support.sum(1, keepdims=True), 1)
    for objective, cls, env in zip(BER_OBJECTIVES, (empirical_class, uniform_class) * 2,
                                   (empirical_env,) * 2 + (ber_env,) * 2, strict=True):
        mass = cls * env
        sample = (mass / np.maximum(counts, 1))[y, groups]
        if not np.isclose(sample.sum(), 1):
            raise ValueError("Risk mass must sum to one")
        yield objective, sample


def vector_norm(tensors):
    return sum(float(t.detach().square().sum()) for t in tensors if t is not None) ** 0.5


def gradient_cos(a, b, norm_a, norm_b):
    if not norm_a or not norm_b:
        return None
    dot = sum(float((x * y).sum()) for x, y in zip(a, b, strict=True) if x is not None and y is not None)
    return float(np.clip(dot / (norm_a * norm_b), -1, 1))


def gradient_probe(model, fix, images, y, ids, groups):
    records = {}
    params = tuple(model.parameters())
    for slot, batch in enumerate(fix[:2]):
        logits = forward_logits(model, images(batch))
        ce = F.cross_entropy(logits, torch.from_numpy(y[batch]), reduction="none")
        objectives = [(m, arm, sample) for m in (1, 2) for arm, sample in weights(y, groups, m)]
        batch_rows = {}
        for idx, (minimum, name, sample) in enumerate(objectives):
            effective = sample[batch] * len(y)
            loss = (ce * torch.as_tensor(effective, dtype=ce.dtype)).mean()
            logit_grad, *params_grad = torch.autograd.grad(
                loss, (logits, *params), allow_unused=True, retain_graph=idx < len(objectives) - 1
            )
            value = vector_norm(params_grad)
            if name == "erm":
                ref_grad, ref_norm = params_grad, value
            factor = min(1.0, 5.0 / (value + 1e-6))
            batch_rows[f"min{minimum}_{name}"] = {
                "fit_ess": float(1 / np.square(sample).sum()),
                "batch_effective_weights": effective.tolist(),
                "batch_weight_sum": float(effective.sum()),
                "ce_loss": float(loss.detach()), "logit_grad_l2": vector_norm([logit_grad]),
                "param_grad_l2": value, "cosine_vs_same_support_erm": gradient_cos(
                    params_grad, ref_grad, value, ref_norm),
                "clip_factor_if_used": factor, "postclip_param_l2_if_used": value * factor,
            }
        records[str(slot)] = {"source_ids": ids[batch].tolist(), "diagnostics": batch_rows}
    return records


def margin(logits, y):
    y = torch.as_tensor(y, dtype=torch.long)
    return (logits.gather(1, y[:, None])[:, 0]
            - logits.masked_fill(F.one_hot(y, logits.shape[1]).bool(), -torch.inf).max(1).values).numpy()


def summarise_probe(rows, group=None):
    data = np.concatenate([row if group is None else row[row[:, 0] == group] for row in rows])
    if not len(data):
        return {"n": 0}
    return {"n": len(data), "original_accuracy_percent": float(100 * data[:, 1].mean()),
            "mixed_accuracy_percent": float(100 * data[:, 2].mean()),
            "prediction_agreement_percent": float(100 * data[:, 3].mean()),
            "true_margin_delta": float(data[:, 4].mean())}


@torch.inference_mode()
def feature_probe(model, fix, images, y, ids, client, config):
    seed = config["mixstyle"]["seed"]
    epsilon = config["mixstyle"]["epsilon"]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2, client]))
    supported = [np.flatnonzero(y == c) for c in np.unique(y)]
    # A compact stratified fit sample for OOF prediction, with natural minibatches below.
    stratified = np.sort(np.concatenate([rng.choice(g, min(len(g), 24), replace=False) for g in supported if len(g) >= 2]))
    features, shapes = [], []

    def capture(_module, _args, output):
        mean, sigma = style_stats(output, epsilon)
        features.append(torch.cat((mean.flatten(1), sigma.flatten(1)), dim=1).numpy())
        shapes.append(list(output.shape))

    handle = stem_activation(model).register_forward_hook(capture)
    try:
        for idx in np.array_split(stratified, max(1, int(np.ceil(len(stratified) / 64)))):
            forward_logits(model, images(idx))
    finally:
        handle.remove()
    oof = fit_oof(np.concatenate(features), y[stratified], stratified, ids[stratified],
                  classes=10, folds=5, fold_seed=seed, l2=0.01, clip=3.0)
    yy = y[stratified]
    supported_y = np.unique(yy)
    per_class = {
        int(c): {"n": int((yy == c).sum()), "acc_percent": float(100 * np.mean(oof.prediction[yy == c] == c))}
        for c in supported_y
    }
    styles = defaultdict(list)
    shifts = defaultdict(list)
    donor_tables = {arm: np.zeros((10, 10), dtype=np.int64) for arm in config["donors"]}
    donor_expected = {arm: np.zeros((10, 10), dtype=np.float64) for arm in config["donors"]}
    for i, batch in enumerate(fix):
        labels = y[batch]
        x = images(batch)
        plain = forward_logits(model, x)
        plain_hat = plain.argmax(1).numpy()
        for arm, strategy in config["donors"].items():
            r = np.random.default_rng(np.random.SeedSequence([seed, 9, client, i]))
            count = np.bincount(labels, minlength=10)
            nominal = count / len(labels) if strategy == "permutation" else (count > 0) / (count > 0).sum()
            donor_expected[arm] += 64 * count[:, None] * nominal
            for _ in range(64):
                idx = donor_indices(labels, strategy, r)
                np.add.at(donor_tables[arm], (labels, labels[idx]), 1)
            donor = donor_indices(labels, strategy, r)
            for keep in PROBE_KEEP:
                key = f"{arm}_keep_{keep}"
                def observe(before, after):
                    mu, sigma = style_stats(before, epsilon)
                    mixed_mu, mixed_sigma = style_stats(after, epsilon)
                    shifts[key].append([float((mu - mixed_mu).abs().mean()),
                                        float((sigma - mixed_sigma).abs().mean())])
                mixed = mixed_forward(model, x, donor, np.full(len(labels), keep), epsilon, observe=observe)
                pred = mixed.argmax(1).numpy()
                styles[key].append(np.column_stack(
                    (labels, plain_hat == labels, pred == labels, plain_hat == pred, margin(mixed, labels) - margin(plain, labels))
                ))
    return {
        "post_stem_shape": shapes[0][1:],
        "oof_n": len(yy),
        "balanced_accuracy_percent": float(np.mean([x["acc_percent"] for x in per_class.values()])),
        "fold_prior_baseline_percent": float(100 * np.mean([np.mean(oof.prior_prediction[yy == c] == c) for c in supported_y])),
        "oof_by_class": per_class,
        "fixed_fit_batch_sources": [ids[batch].tolist() for batch in fix],
        "donors": {arm: {
            "recipient_by_donor_counts": values.tolist(), "donor_classes": values.sum(0).tolist(),
            "expected_recipient_by_donor_counts_given_batch": donor_expected[arm].tolist(),
            "joint_total_variation_from_conditional_on_batch_expected": float(
                np.abs(values - donor_expected[arm]).sum() / (2 * values.sum())),
        } for arm, values in donor_tables.items()},
        "changes": {key: {**summarise_probe(rows), "by_class": {
            c: summarise_probe(rows, c) for c in range(10)
        }, "focal_classes": FOCAL,
            "mean_absolute_change_mu_sigma": np.mean(shifts[key], axis=0).tolist()} for key, rows in styles.items()},
    }


def diagnose(training, package, reuse_lock, output):
    validate_training(training)
    load_moderate(package)
    config = read_json(STAGE)
    locked = read_json(reuse_lock)
    selected = locked["arms"]["asymhfl_erm"]
    annotations = package / "pew_standard/annotations/gamma09"
    annotation_manifest = read_json(annotations / "manifest.json")
    models = build_models(MODELS, 10)
    summary = {}
    with np.load(training / SPLIT, allow_pickle=False) as split:
        for c, model in models.items():
            ckpt = Path(selected["checkpoint_root"]) / f"client_{c}.pt"
            verify(ckpt, selected["sha256"][ckpt.name])
            model.load_state_dict(load_state(ckpt), strict=True)
            model.eval()
            buffers = {name: value.clone() for name, value in model.named_buffers()}
            fit = split[f"client_{c}_fit"]
            private = training / f"private/client_{c}"
            labels = np.load(private / "train_labels.npy", allow_pickle=False)[fit].astype(np.int64)
            ids = np.load(private / "train_source_indices.npy", allow_pickle=False)[fit]
            x = np.load(private / "train_images.npy", mmap_mode="r", allow_pickle=False)
            def images(batch):
                value = torch.from_numpy(x[fit[batch]]).permute(0, 3, 1, 2).float().div_(255)
                return normalize_batch(value, dataset_stats("cifar10"))
            pew = annotations / f"client_{c}.npz"
            verify(pew, annotation_manifest["clients"][str(c)]["sha256"])
            with np.load(pew, allow_pickle=False) as cache:
                group = cache["environment_ids"][fit]
            rng = np.random.default_rng(np.random.SeedSequence([config["mixstyle"]["seed"], 0, c]))
            batches = rng.choice(len(fit), size=4 * 64, replace=False).reshape(4, 64)
            summary[c] = {"ber": gradient_probe(model, batches, images, labels, ids, group),
                          "mixstyle": feature_probe(model, batches, images, labels, ids, c, config)}
            if any(not torch.equal(old, value) for name, value in model.named_buffers() for old in (buffers[name],)):
                raise RuntimeError("Frozen model buffers changed")
            if any(p.grad is not None for p in model.parameters()):
                raise RuntimeError("Offline probes should not populate parameter .grad")
    write_json(output, {"mode": "fit_only_no_updates", "weights": selected["sha256"],
                        "clip": 5.0, "batches_per_client": 4, "gradient_batches_per_client": 2,
                        "rows": summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "package", "reuse-lock", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    diagnose(args.training, args.package, args.reuse_lock, args.output)


if __name__ == "__main__":
    main()
