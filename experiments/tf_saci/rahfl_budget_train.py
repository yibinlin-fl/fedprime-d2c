"""History-preserving RAHFL-fidelity S1 prefix, using the Phase 3A train-only shell."""
from collections import Counter
import json

import torch
from torch.utils.data import DataLoader

from fedprime.data.loaders import TwoViewTransform, _rahfl_augmix_view_transforms
from fedprime.engine.round_recovery import rng_state
from fedprime.utils.env import add_vendor_paths
from scripts.run_cle_v2_moderate import moderate_arm_config
from .cross_client_phase2a_train import Phase2Data, sha
from .cross_client_phase3a_train import phase3_config, verified_initialization
from .pilot_train import append
from .stage5a_train import Stage5Data, Stage5Experiment
from .rahfl_budget import ARM, B, N, POLICY, cost, require


class PrefixData(Phase2Data):
    def __init__(self, root, output):
        self.root, self.output, self.arm = root, output, ARM
        self.smoke = True  # inherited public digest tracing flag
        self.views, self.exposures = {}, [0]*4

    def load_bias(self, *args):
        pass

    def task_loss(self, *args):
        return None  # local_rahfl owns CE, JSD and DCL

    finish_round = Stage5Data.finish_round

    def loaders(self, cfg):
        from Dataset.dataaug import AugMixDataset
        loaders, audit, counts = super().loaders(cfg)
        base, weak, preprocess = _rahfl_augmix_view_transforms("cifar10")
        for c, loader in enumerate(loaders):
            view = self.views[c]
            view.transform, view.indexed = TwoViewTransform(base, weak), False
            # Keep the original Subset, private generator, sampler, and the discarded 65th batch.
            loaders[c] = DataLoader(AugMixDataset(loader.dataset, preprocess, jsd_or_nojsd="jsd"),
                                    batch_sampler=loader.batch_sampler, generator=loader.generator,
                                    num_workers=0, pin_memory=loader.pin_memory)
        return loaders, audit, counts


def configuration(root, initial, output, device):
    cfg = phase3_config(root, output, ARM, initial, device)
    old = moderate_arm_config("rahfl_fidelity", package_root=root, mode="formal",
                              output_root=output.parent, device=device)
    method = old["method"]
    require(old["train"] == cfg["train"] == POLICY["historical"]["train"]
            and old["models"] == cfg["models"]
            and {k:v for k,v in method.items() if k != "strict_fit_audit"} == POLICY["historical"]["method"],
            "Axis II method changed")
    split = cfg["method"]["strict_fit_audit"]
    require({**method["strict_fit_audit"], "loader_seed":20260910} == split
            and cfg["seed"] == 1 and split["loader_seed"] == POLICY["training"]["fit_loader_seed"],
            "Seed 1 fit contract")
    cfg["train"]["rounds"] = N  # the only use of train.rounds is the outer range
    cfg["checkpoints"]["save_rounds"] = []
    # method is the guarded loader shell. As in Stage 5A, pass the actual local method separately.
    cfg["stage5a"].update(local_objective="augmix_jsd_dcl", effective_method={**method,"strict_fit_audit":split})
    return cfg


class PrefixExperiment(Stage5Experiment):
    def _load_models_if_configured(self, models):
        super()._load_models_if_configured(models)
        self.rows, self.counts = [], [Counter() for _ in range(4)]

        def count(c, images, output):
            phase, n = self.phase, len(images)
            require(phase in ("private","public","routing"), "unexpected forward")
            counts = self.counts[c]
            counts[phase] += 1
            if phase == "routing":
                counts["audit_images"] += n
            else:
                require(n == (192 if phase == "private" else 128), "wrong batch shape")
                if phase == "private":
                    counts["private_views"] += n
                if output.requires_grad:
                    output.register_hook(lambda grad: counts.update([phase+"_backward"]))
        for c, model in models.items():
            self.forward_hooks.append(model.backbone.register_forward_hook(
                lambda module, args, output, c=c: count(c, args[0], output)))

    def _collaborative_phase(self, **kw):
        self.audit = list(kw["accs"])
        self.teachers = [self._communication_strategy.teacher_ids(c, list(range(4)), self.audit)
                         for c in range(4)]
        for c, opt in kw["optimizers"].items():
            self.counts[c].update(public_step=0, public_backward=0)
            if not self.rows:
                self.forward_hooks.append(opt.register_step_post_hook(
                    lambda opt, args, kwargs, c=c: self.counts[c].update([self.phase+"_step"])))
        return super()._collaborative_phase(**kw)

    def _local_phase(self, **kw):
        kw["method_cfg"] = self.config["stage5a"]["effective_method"]
        value = super()._local_phase(**kw)
        parts = cost([x["public_step"] for x in self.counts])
        row = dict(round=kw["round_idx"]+1, audit_accuracy=self.audit, teachers=self.teachers,
                   counts=self.counts, flops=parts, cumulative=sum(parts.values()) +
                   (self.rows[-1]["cumulative"] if self.rows else 0))
        require(row["cumulative"] <= B["cap"], "budget exceeded")
        self.rows.append(row)
        append(self.output_dir/"work.jsonl", row)
        self.counts = [Counter() for _ in range(4)]
        self.optimizers = kw["optimizers"]
        self.generators = [loader.generator for loader in kw["private_loaders"]]
        return value

    def _save_models(self, models, subdirectory=None):
        require(not subdirectory and len(self.rows) == N, "terminal weights only")
        for model in models.values():
            for x in model.state_dict().values():
                require(torch.isfinite(x).all().item(), "nonfinite endpoint")
        super()._save_models(models)
        torch.save(dict(round=N, optimizer={k:v.state_dict() for k,v in self.optimizers.items()},
                        rng=rng_state(), private_generators=[g.get_state() for g in self.generators],
                        public_batches=4*N), self.output_dir/"terminal_state.pt")


def prepare(root, initial, output, device):
    add_vendor_paths()
    import Dataset.dataaug  # vendor import resets RNG. Finish before Stage5Experiment seeds S1.
    manifest = root/"TRAINING_INPUT.json"
    sha(manifest, POLICY["training"]["train_manifest_sha256"])
    for name, expected in json.loads(manifest.read_bytes())["files"].items():
        sha(root/name, expected)
    verified_initialization(initial, 1)
    return PrefixExperiment(configuration(root, initial, output, device), PrefixData(root, output))
