"""Three separately identified V0.12 candidates. No training on import."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .cr_btd import require

HERE = Path(__file__).parent
SPEC = HERE / "v012_next_s1.json"
ARMS = ("erm_g0_s1", "ccrd_g0_s1", "jtt5_s1")
BASE = HERE / "jtt_s1.json"
M2 = ARMS[1]
JTT = ARMS[2]


def policy(arm):
    require(arm in ARMS, "unexpected arm")
    base = json.loads(BASE.read_bytes())
    proposal = json.loads(SPEC.read_bytes())
    selected = proposal["arms"][arm]
    require(base["arm"] == "jtt_s1" and base["method"]["upweight"] == 20, "JTT parent")
    base.update(arm=arm, name="CLE-HFL V0.12 next", status=proposal["status"],
                method=selected["method"], objective=selected["objective"],
                proposal=proposal["decision_candidates"])
    base["evaluation"].update(primary=selected["primary"], references=selected["references"])
    if arm == JTT:
        require(base["method"] == dict(name="jtt_batch_weighted", upweight=5), "JTT-5")
    else:
        g0 = proposal["gamma0"]
        base.pop("identification")
        base.update(auxiliary=dict(stage1_core=0, identification_core=0),
                    expected_error_exposures=[0]*4, gamma0=g0)
        base["fit"] = {k:dict(rows=v["rows"], identity=v["identity"]) for k,v in base["fit"].items()}
        base["pairing"].update(g0["pixel_traces"])
        base["training"].update(gamma=0, input_archive_sha256=g0["sha256"],
                                train_manifest_sha256=g0["manifest_sha256"])
        if arm == M2:
            require(selected["method"] == {"name":"ssa_poe_cached","strength":0.5,"poe_weight":1}, "PoE")
            base["bias"] = selected["bias"]
        else:
            require(selected["method"] == {"name":"ce"}, "ERM")
    return base


def input_pins(p):
    """Archive paths are fixed by the candidate, never by a mounted manifest."""
    g = p["gamma0"]
    names = {"public/cifar-100-python.tar.gz","splits/strict_cle_v2_factorial_seed0_split0.npz"}
    names.update(f"private/client_{c}/train_{part}.npy" for c in range(4)
                 for part in ("images","labels","source_indices"))
    require(set(g["members"]) == names and p["training"]["gamma"] == 0, "gamma0 files")
    return dict(g["members"], **{"TRAINING_INPUT.json":g["manifest_sha256"]})


def check_bias(cache, c, fit, sources, labels, p):
    from .cross_client_phase2a_bias import verify_cache
    a = p["bias"]
    ref = p["gamma0"]["refs"][str(c)]
    verify_cache(cache, arm=M2, client=c, sample_ids=fit, source_ids=sources[fit], labels=labels[fit],
                 contract_sha=a["contract_sha256"], input_fingerprints_sha=a["input_sha256"])
    require(hashlib.sha256(cache["fold"].astype("<i8").tobytes()).hexdigest()==ref["fold_i8"]
            and float(cache["target_rms"])==ref["rms"], "gamma0 folds or scale")
    for f in range(5):
        held = cache["fold"] == f
        support = np.bincount(labels[fit][~held].astype(int), minlength=10) >= 20
        require(np.all(cache["active"][held] == support), "support drift")


def data_adapter(root, side, spec, out):
    from .external_s1_train import ExternalData
    from .cross_client_phase2a_train import private_objective, sha
    from torch.nn.functional import cross_entropy

    class Candidate(ExternalData):
        def __init__(self):
            self.root, self.output, self.spec, self.arm = root, out, spec, spec["arm"]
            require(self.arm in ARMS and (side is None)==(self.arm == ARMS[0]), "sidecar mismatch")
            self.masks = side if self.arm == JTT else None
            self.smoke = True  # inherited public trace switch, not a change in budget
            self.views, self.tables, self.loss_rows, self.backward_calls = {}, {}, {}, {}
            self.exposures, self.backward_totals, self.error_exposures = [0]*4, [0]*4, [0]*4

        def load_bias(self, client, fit, sources, labels):
            super().load_bias(client, fit, sources, labels)
            if self.arm == M2:
                path = side/f"client_{client}.npz"
                sha(path, spec["bias"]["clients"][str(client)])
                with np.load(path, allow_pickle=False) as cache:
                    check_bias(cache,client,fit,sources,labels,spec)
                    self.tables[client] = {k:cache[k] for k in ("sample_ids","source_ids","labels","bias")}

        def objective(self, client, logits, labels, identity):
            if self.arm == M2:
                return private_objective(logits,labels,identity,self.tables[client])
            if self.arm == JTT:
                return super().objective(client,logits,labels,identity)
            return cross_entropy(logits,labels)

    return Candidate()
