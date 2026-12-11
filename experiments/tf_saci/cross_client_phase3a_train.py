"""Seed 1 replication using the existing AsymHFL training and Phase 2B loss implementations."""
import json

from torch.nn.functional import cross_entropy

from .cross_client_phase2a_audit import sha
from .cross_client_phase2a_train import TRAIN_INPUT_SHA256, Phase2Data, Phase2Experiment
from .stage5a_train import make_config, verified_initialization


ARMS = ("m0", "m1", "m2")


class Phase3Data(Phase2Data):
    def __init__(self, train_root, cache_root, receipt_sha256, arm, output):
        if arm not in ARMS:
            raise ValueError("Expected Phase 3A M0, M1 or M2")
        # Initialize the same input tracing and verify the shared cache receipt.
        super().__init__(train_root, cache_root, receipt_sha256, "m1" if arm == "m0" else arm, output)
        self.arm = arm

    def load_bias(self, client, fit, sources, labels):
        if self.arm != "m0":
            super().load_bias(client, fit, sources, labels)

    def objective(self, client, logits, labels, identity):
        if self.arm == "m0":
            return cross_entropy(logits, labels)
        return super().objective(client, logits, labels, identity)


def phase3_config(root, output, arm, initial, device):
    cfg = make_config(root, output, "erm", 1, initial, None, device)
    cfg["stage5a"].update(arm=arm, local_objective="ce" if arm == "m0" else "ssa_poe_cached")
    return cfg


def prepare_experiment(train_root, cache_root, receipt_sha256, arm, initial, output, device, milestone=None):
    manifest=train_root/"TRAINING_INPUT.json"
    sha(manifest, TRAIN_INPUT_SHA256)
    for path, expected in json.loads(manifest.read_bytes())["files"].items():
        sha(train_root/path, expected)
    verified_initialization(initial, 1)
    return Phase2Experiment(phase3_config(train_root, output, arm, initial, device),
                            Phase3Data(train_root, cache_root, receipt_sha256, arm, output), milestone)
