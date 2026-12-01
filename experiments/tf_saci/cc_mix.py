"""Parameter-free style interpolation scoped to one private single-view forward."""

import numpy as np
import torch

from fedprime.models.factory import forward_logits


def donor_indices(labels, strategy, rng):
    """Both strategies allow self-donors and same-class donors."""
    if strategy == "permutation":
        return rng.permutation(len(labels))
    if strategy == "class_uniform":
        groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
        classes = rng.integers(len(groups), size=len(labels))
        return np.array([rng.choice(groups[c]) for c in classes], dtype=np.int64)
    raise ValueError(f"Unknown donor strategy: {strategy}")


def style_stats(features, epsilon):
    with torch.no_grad():
        variance, mean = torch.var_mean(features, dim=(2, 3), unbiased=False, keepdim=True)
        return mean, (variance + epsilon).sqrt()


def mix_features(features, donors, keep, epsilon):
    if features.ndim != 4 or len(donors) != len(features) or len(keep) != len(features):
        raise ValueError("Expected one donor and coefficient for each NCHW sample")
    mean, scale = style_stats(features, epsilon)
    donors = torch.as_tensor(donors, dtype=torch.long, device=features.device)
    keep = torch.as_tensor(keep, dtype=features.dtype, device=features.device).view(-1, 1, 1, 1)
    mixed_mean = torch.lerp(mean[donors], mean, keep)
    mixed_scale = torch.lerp(scale[donors], scale, keep)
    return ((features - mean) / scale) * mixed_scale + mixed_mean


def stem_activation(model):
    """All four frozen CIFAR backbones use conv, BN, ReLU before their first block."""
    stem = model.backbone
    if not isinstance(stem[0], torch.nn.Conv2d) or not isinstance(stem[1], torch.nn.BatchNorm2d):
        raise ValueError("Unexpected convolutional stem")
    if not isinstance(stem[2], torch.nn.ReLU):
        raise ValueError("Missing post-stem ReLU")
    return stem[2]


def mixed_forward(model, images, donors, keep, epsilon, *, observe=None):
    """Install and remove a hook even if the private forward raises."""
    def replace(_module, _args, features):
        mixed = mix_features(features, donors, keep, epsilon)
        if observe is not None:
            observe(features, mixed)
        return mixed

    handle = stem_activation(model).register_forward_hook(replace)
    try:
        return forward_logits(model, images)
    finally:
        handle.remove()


class PrivateMixStyle:
    def __init__(self, settings, strategy, client, round_idx, trace=None):
        seed = np.random.SeedSequence([settings["seed"], client, round_idx])
        activation_seed, donor_seed = seed.spawn(2)
        self.coefficients = np.random.default_rng(activation_seed)
        self.donors = np.random.default_rng(donor_seed)
        self.settings = settings
        self.strategy = strategy
        self.trace = trace

    def __call__(self, model, images, labels, batch_idx):
        active = len(images) > 1 and self.coefficients.random() < self.settings["probability"]
        if not active:
            if self.trace is not None:
                self.trace(batch_idx, False, None, None)
            return forward_logits(model, images)
        beta = self.settings["beta"]
        keep = self.coefficients.beta(beta, beta, len(images))
        donors = donor_indices(labels.detach().cpu().numpy(), self.strategy, self.donors)
        if self.trace is not None:
            self.trace(batch_idx, True, donors, keep)
        return mixed_forward(model, images, donors, keep, self.settings["epsilon"])
