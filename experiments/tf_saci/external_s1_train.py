"""External baselines. Keep the Phase 3A sampler, traces and isolated loss hook."""
import hashlib
import json

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from fedprime.methods.spurious_baselines import cvar_dro_loss, jtt_reweighted_loss
from .cr_btd import core_cost, require
from .cr_btd_train import TailExperiment  # inherited public optimizer counter only
from .cross_client_phase2a_train import Phase2Data, sha
from .cross_client_phase3a_train import phase3_config, verified_initialization


def risk(logits, labels, errors, method):
    losses = cross_entropy(logits, labels, reduction="none")
    if method["name"] == "cvar_dro":
        require(errors is None, "CVaR must not use a mask")
        return cvar_dro_loss(losses, tail_fraction=method["tail_fraction"])
    require(method["name"] == "jtt_batch_weighted" and errors.dtype == torch.bool, "fixed JTT mask")
    return jtt_reweighted_loss(losses, errors, upweight=method["upweight"])


class ExternalData(Phase2Data):
    def __init__(self, root, masks, spec, output):
        # Explicit initialization: Phase2Data.__init__ would require a bias sidecar.
        self.root, self.output, self.spec, self.masks = root, output, spec, masks
        self.arm = spec["arm"]
        require((self.arm, spec["method"]["name"]) in
                {("cvar_dro_s1","cvar_dro"), ("jtt_s1","jtt_batch_weighted")}, "arm mismatch")
        self.smoke = True  # inherited public batch tracing flag
        self.views, self.tables = {}, {}
        self.loss_rows, self.backward_calls = {}, {}
        self.exposures, self.backward_totals = [0]*4, [0]*4
        self.error_exposures = [0]*4
        require((masks is None) == (self.arm == "cvar_dro_s1"), "wrong mask scope")

    def load_bias(self, client, fit, sources, labels):
        # This hook receives the exact indices used to construct Subset. No bias loaded.
        pin = self.spec["fit"][str(client)]
        ids = np.stack((fit, sources[fit], labels[fit]), axis=1).astype("<i8")
        require(len(ids) == pin["rows"] and np.all(np.diff(fit) > 0)
                and hashlib.sha256(ids.tobytes()).hexdigest() == pin["identity"], "fit identity")
        mask = None
        if self.masks is not None:
            path = self.masks/f"client_{client}.u8"
            sha(path, pin["mask"])
            mask = np.fromfile(path, dtype=np.uint8)
            require(len(mask) == len(ids) and mask.max() <= 1 and mask.sum() == pin["errors"], "mask")
        self.tables[client] = ids, mask

    def objective(self, client, logits, labels, identity):
        ids, mask = self.tables[client]
        rows, src = (v.detach().cpu().numpy() for v in identity)
        pos = np.searchsorted(ids[:, 0], rows)
        require(logits.shape == (len(rows), 10) and logits.dtype == torch.float32
                and np.all(pos < len(ids)) and np.array_equal(ids[pos], np.stack(
                    (rows, src, labels.detach().cpu().numpy()), axis=1)), "private identity mismatch")
        errors = None
        if mask is not None:
            self.error_exposures[client] += int(mask[pos].sum())
            errors = torch.as_tensor(mask[pos], dtype=torch.bool, device=logits.device)
        return risk(logits, labels, errors, self.spec["method"])


class ExternalExperiment(TailExperiment):
    def _collaborative_phase(self, **kw):
        if not hasattr(self, "public_steps"):
            opts = kw["optimizers"]
            require(len(opts) == 4 and all(isinstance(o, torch.optim.Adam) and not o.state
                                           for o in opts.values()), "expected fresh Adam")
            self.fresh_adam = True
        return super()._collaborative_phase(**kw)

    def extra_receipt(self):
        data = self.isolated_training
        parts = core_cost(self.public_steps)
        aux = data.spec["auxiliary"]
        return dict(fit=data.spec["fit"], method=data.spec["method"], fresh_adam=self.fresh_adam,
                    error_exposures=data.error_exposures, public_steps=self.public_steps,
                    core_proxy_flops=parts, main_core=sum(parts.values()), auxiliary=aux,
                    complete_core=sum(parts.values())+aux["stage1_core"]+aux["identification_core"],
                    public_upload_bytes=3276800, merged_download_bytes=5120*sum(self.public_steps))


def prepare(root, masks, initial, out, device, spec):
    manifest = root/"TRAINING_INPUT.json"
    sha(manifest, spec["training"]["train_manifest_sha256"])
    for key, pin in json.loads(manifest.read_bytes())["files"].items():
        sha(root/key, pin)
    verified_initialization(initial, 1)
    cfg = phase3_config(root, out, spec["arm"], initial, device)
    cfg["stage5a"]["local_objective"] = spec["method"]["name"]
    require(cfg["train"] == spec["schedule"] and cfg["models"]["names"] == spec["training"]["architectures"]
            and cfg["method"]["cl_module"] == "none" and cfg["method"]["lambda_jsd"] == 0
            and cfg["method"]["communication"] == "asymhfl_val" and not cfg["method"]["use_prime"]
            and cfg["method"]["strict_fit_audit"]["loader_seed"] == 20260910, "M0 config drift")
    return ExternalExperiment(cfg, ExternalData(root, masks, spec, out))
