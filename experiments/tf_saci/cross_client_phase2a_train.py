"""Phase 2A's training adapter. This module builds an experiment; it has no launch entry."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from fedprime.data.loaders import _private_test_transform, _private_train_transform
from fedprime.data.strict_fit_audit import StrictClientSplit, _load_split_file, _validate_split, build_client_audit_loaders

from .cross_client_phase2a_audit import sha
from .cross_client_phase2a_bias import ARMS, CONTRACT, verify_cache
from .gate0 import FIT_FILES, SPLIT, write_json
from .pilot_train import PrivateView, TracedLoader, append
from .ssa import ssa_loss
from .stage5a_train import RecordedView, Stage5Data, Stage5Experiment, make_config


TRAIN_INPUT_SHA256 = "f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1"
STRENGTH = 0.5


def private_objective(logits, labels, identity, table):
    """Identify private fit rows explicitly, then apply the frozen A2 PoE loss."""
    rows, sources = (x.detach().cpu().numpy() for x in identity)
    ids = table["sample_ids"]
    pos = np.searchsorted(ids, rows)
    if (rows.ndim != 1 or sources.shape != rows.shape or np.any(pos == len(ids))
            or not np.array_equal(ids[pos], rows) or not np.array_equal(table["source_ids"][pos], sources)
            or not np.array_equal(table["labels"][pos], labels.detach().cpu().numpy())):
        raise ValueError("Phase 2A bias lookup: unexpected private row, source, or task label")
    b = torch.as_tensor(table["bias"][pos], dtype=logits.dtype, device=logits.device)
    return ssa_loss(logits, labels, b, strength=STRENGTH, poe_weight=1.0)


class Phase2Data:
    def __init__(self, train_root, cache_root, receipt_sha256, arm, output):
        if arm not in ARMS:
            raise ValueError("Expected M1 or M2")
        self.root, self.cache_root, self.arm, self.output = train_root, cache_root, arm, output
        receipt = cache_root / "PHASE2A_CACHE_RECEIPT.json"
        sha(receipt, receipt_sha256)
        self.receipt = json.loads(receipt.read_bytes())
        self.input_fingerprints = sha(cache_root/"PHASE2A_INPUT_FINGERPRINTS.json",
                                      self.receipt["input_fingerprints_sha256"])
        if self.receipt["status"] != "FROZEN_M1_M2_BIAS_BUILT" or self.receipt["contract_sha256"] != sha(CONTRACT):
            raise ValueError("Bias receipt is incompatible with the current Phase 2A contract")
        self.smoke = True  # The inherited public tracer uses this flag for every new arm.
        self.views, self.tables = {}, {}
        self.loss_rows, self.backward_calls = {}, {}
        self.exposures = [0]*4
        self.backward_totals = [0]*4

    def loaders(self, cfg):
        split = cfg["method"]["strict_fit_audit"]
        settings = {key: split[key] for key in ("audit_ratio","min_audit_per_class","min_fit_per_class","seed")}
        rows = _load_split_file(self.root/SPLIT,num_clients=4,**settings)
        local, splits, counts = [], {}, {}
        for client,(fit,audit) in rows.items():
            directory = self.root/"private"/f"client_{client}"
            images, labels, sources = (np.load(directory/name,mmap_mode="r",allow_pickle=False) for name in FIT_FILES)
            _validate_split(labels=labels, fit_indices=fit, audit_indices=audit, client_id=client)
            self.load_bias(client, fit, sources, labels)
            view=RecordedView(images,labels,sources,_private_train_transform(False),True)
            self.views[client]=view
            generator=torch.Generator().manual_seed(int(split["loader_seed"])*1009+client)
            local.append(DataLoader(Subset(view,fit.tolist()),batch_size=cfg["train"]["batch_size"],
                                    shuffle=True,drop_last=True,num_workers=0,
                                    pin_memory=torch.cuda.is_available(),generator=generator))
            audit_view=PrivateView(images,labels,sources,_private_test_transform("cifar10"),False)
            splits[client]=StrictClientSplit(client,fit,audit,labels,local[-1],audit_view)
            counts[client]=torch.bincount(torch.as_tensor(labels[fit],dtype=torch.long),minlength=10).float()
        routing=build_client_audit_loaders(splits,batch_size=int(split["audit_batch_size"]),num_workers=0)
        return local,{c:TracedLoader(loader,lambda dig,cid=c: append(
            self.output/f"audit_trace_c{cid}.jsonl",dig)) for c,loader in routing.items()},counts

    def load_bias(self, client, fit, sources, labels):
        key=f"{self.arm}/client_{client}.npz"
        path=self.cache_root/key
        sha(path,self.receipt["caches"][key]["sha256"])
        with np.load(path,allow_pickle=False) as cache:
            verify_cache(cache,arm=self.arm,client=client,sample_ids=fit,source_ids=sources[fit],
                         labels=labels[fit],contract_sha=self.receipt["contract_sha256"],
                         input_fingerprints_sha=self.input_fingerprints)
            self.tables[client]={k:cache[k] for k in ("sample_ids","source_ids","labels","bias")}

    def objective(self, client, logits, labels, identity):
        return private_objective(logits, labels, identity, self.tables[client])

    def task_loss(self, client, round_idx):
        if client in self.loss_rows:
            raise ValueError("Repeated private loss hook within a round")
        self.loss_rows[client]=[]
        self.backward_calls[client]=0

        def count_backward(gradient):
            self.backward_calls[client]+=1

        def loss(logits, labels, identity, batch, images):
            objective=self.objective(client, logits, labels, identity)
            self.loss_rows[client].append(identity[0].detach().cpu().tolist())
            objective.register_hook(count_backward)
            return objective

        return loss

    def finish_round(self, round_idx, train_cfg):
        batches,size=train_cfg["max_local_batches"],train_cfg["batch_size"]
        for c,view in self.views.items():
            observed=np.asarray(self.loss_rows.pop(c))
            updates=self.backward_calls.pop(c)
            expected=np.asarray(view.rows[:batches*size]).reshape(batches,size)
            if updates!=batches or not np.array_equal(observed,expected):
                raise ValueError(f"C{c} loss/backward work or exposure drifted")
            self.backward_totals[c] += updates
            append(self.output/"phase2a_private_backward.jsonl",
                   {"round":round_idx+1,"client":c,"callbacks":batches,"backwards":updates})
        Stage5Data.finish_round(self,round_idx,train_cfg)


class Phase2Experiment(Stage5Experiment):
    def run(self):
        super().run()
        expected = {"private": 10240, "public": 1280, "routing": 960, "other": 0}
        exposures = self.isolated_training.exposures
        backwards = self.isolated_training.backward_totals
        if self.calls != expected or exposures != [163840] * 4 or backwards != [2560] * 4:
            raise ValueError(f"Phase 2B actual computation drift: {self.calls}, exposure {exposures}, backward {backwards}")
        write_json(self.output_dir/"PHASE2B_ACTUAL_COMPUTE.json",
                   {"backbone_forwards": self.calls, "private_exposure_by_client": exposures,
                    "private_backwards_by_client": backwards,
                    "backward_evidence": "Completed a checked loss/backward receipt for every client and round"})


def prepare_experiment(train_root: Path, cache_root: Path, receipt_sha256: str, arm: str,
                       output: Path, device: str, milestone=None) -> Phase2Experiment:
    """Construct the frozen-budget adapter for a future authorized Phase 2B runner."""
    manifest=train_root/"TRAINING_INPUT.json"
    sha(manifest,TRAIN_INPUT_SHA256)
    pinned=json.loads(manifest.read_bytes())["files"]
    for path, expected in pinned.items():
        if not path.startswith("cache/"):
            sha(train_root/path,expected)
    initial=train_root/"initial_states"
    config=make_config(train_root,output,"erm",0,initial,None,device)
    config["stage5a"].update(arm=arm,local_objective="ssa_poe_cached")
    data=Phase2Data(train_root,cache_root,receipt_sha256,arm,output)
    return Phase2Experiment(config,data,milestone)
