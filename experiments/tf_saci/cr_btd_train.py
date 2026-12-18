"""M2 data, optimizer, forward, trace and backward paths; only private reduction changes."""
import json
import time

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from .cr_btd import ARM, build, core_cost, exposure, policy, require
from .cross_client_phase2a_train import Phase2Data, Phase2Experiment, sha
from .cross_client_phase3a_train import phase3_config, verified_initialization


def weighted_poe(z, y, b, w):
    require(z.shape == b.shape and y.shape == w.shape == (len(z),) and len(z) > 0, "PoE shape")
    losses = cross_entropy(z + 0.5*b.detach(), y, reduction="none")
    return (losses*w.detach()).sum()/len(y)


class TailData(Phase2Data):
    def __init__(self, root, cache, out):
        self.spec = policy()
        super().__init__(root, cache, self.spec["training"]["cache_receipt_sha256"], "m2", out)
        self.observed = [[] for _ in range(4)]
        self.weight_pins = {}
        self.weight_seconds = 0.

    def load_bias(self, client, fit, sources, labels):
        super().load_bias(client, fit, sources, labels)
        table = self.tables[client]
        start = time.process_time()
        with np.load(self.cache_root/f"m2/client_{client}.npz", allow_pickle=False) as z:
            w, q, pins = build(client, table, z["active"], z["fold"])
        require(pins == self.spec["fit"][str(client)], "CR-BTD fit mismatch")
        self.weight_pins[str(client)] = pins
        table.update(weights=w.astype("<f4"), quartile=q)
        self.weight_seconds += time.process_time() - start

    def objective(self, client, logits, labels, identity):
        table = self.tables[client]
        ids = table["sample_ids"]
        rows, sources = (x.detach().cpu().numpy() for x in identity)
        pos = np.searchsorted(ids, rows)
        require(rows.ndim == 1 and np.all(pos < len(ids)) and np.array_equal(ids[pos], rows)
                and np.array_equal(table["source_ids"][pos], sources)
                and np.array_equal(table["labels"][pos], labels.detach().cpu().numpy()), "fit identity")
        require(logits.dtype == torch.float32, "FP32 required")
        b, w = (torch.as_tensor(table[k][pos], device=logits.device, dtype=logits.dtype)
                for k in ("bias", "weights"))
        self.observed[client].append(pos)
        return weighted_poe(logits, labels, b, w)

    def verify_exposure(self):
        actual = {str(c): exposure(self.tables[c], self.observed[c]) for c in range(4)}
        require(actual == self.spec["exposure"], "ordered loss weights differ from replay")
        return actual


class TailExperiment(Phase2Experiment):
    # Count public student steps for the historical FLOP proxy without changing routing.
    def _collaborative_phase(self, **kw):
        if not hasattr(self, "public_steps"):
            self.public_steps = [0]*4
            for c, opt in kw["optimizers"].items():
                def record(opt, args, kwargs, client=c):
                    if self.phase == "public":
                        self.public_steps[client] += 1
                self.forward_hooks.append(opt.register_step_post_hook(record))
        return super()._collaborative_phase(**kw)

    def extra_receipt(self):
        d = self.isolated_training
        parts = core_cost(self.public_steps)
        return dict(fit=d.weight_pins, exposure=d.verify_exposure(), weight_cpu_seconds=d.weight_seconds,
                    public_steps=self.public_steps, core_proxy_flops=parts, core_total=sum(parts.values()))


def prepare(root, cache, initial, out, device):
    manifest = root/"TRAINING_INPUT.json"
    sha(manifest, policy()["training"]["train_manifest_sha256"])
    for name, digest in json.loads(manifest.read_bytes())["files"].items():
        sha(root/name, digest)
    verified_initialization(initial, 1)
    cfg = phase3_config(root, out, ARM, initial, device)
    cfg["stage5a"]["local_objective"] = "cr_btd_weighted_m2_poe"
    return TailExperiment(cfg, TailData(root, cache, out))
