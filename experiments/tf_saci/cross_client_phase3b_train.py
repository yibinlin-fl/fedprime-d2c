"""One new bias sidecar. Private lookup, budget hooks and optimizer are inherited."""
import json

from .cross_client_phase2a_audit import sha
from .cross_client_phase2a_train import Phase2Data, Phase2Experiment, TRAIN_INPUT_SHA256
from .cross_client_phase3a_train import phase3_config, verified_initialization
from .cross_client_phase3b import ARM, POLICY, PROTO, lf

RECEIPT = "B3_RECEIPT.json"
RECEIPT_SHA = "ade82422386c544c2a807d2c5f29e0e239761166f7992cc8bc56c0ee09a0cca6"
MEMBERS = [RECEIPT, "permutation.json", *(f"{ARM}/client_{c}.npz" for c in range(4))]


class B3Data(Phase2Data):
    def __init__(self, train_root, cache, output):
        self.root, self.cache_root, self.output, self.arm = train_root, cache, output, ARM
        sha(cache/RECEIPT, RECEIPT_SHA)
        self.receipt = json.loads((cache/RECEIPT).read_bytes())
        sha(cache/"permutation.json", self.receipt["permutation_sha256"])
        self.input_fingerprints = self.receipt["input_fingerprints_sha256"]
        if (self.receipt["contract_sha256"] != lf(PROTO)
                or self.input_fingerprints != POLICY["frozen"]["input_fingerprints_sha256"]
                or set(self.receipt["caches"]) != set(MEMBERS[2:])):
            raise ValueError("B3 sidecar identity drift")
        self.smoke = True  # enables the same public tracer as Phase 3A
        self.views, self.tables = {}, {}
        self.loss_rows, self.backward_calls = {}, {}
        self.exposures, self.backward_totals = [0]*4, [0]*4


def prepare(train, cache, initial, output, device):
    manifest = train/"TRAINING_INPUT.json"
    sha(manifest, TRAIN_INPUT_SHA256)
    for path, expected in json.loads(manifest.read_bytes())["files"].items():
        sha(train/path, expected)
    verified_initialization(initial, 1)
    cfg = phase3_config(train, output, ARM, initial, device)
    return Phase2Experiment(cfg, B3Data(train, cache, output))
