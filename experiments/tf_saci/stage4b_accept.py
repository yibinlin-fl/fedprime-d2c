"""Verify Stage 4B outputs before any internal Dev evaluation."""

import csv
import math

import numpy as np
import torch

from scripts.analyze_cle_v2_factorial import load_state

from .cc_mix_evaluate import check_models, normalized_config, resolve_recovery
from .cc_mix_train import training_config
from .gate0 import read_json, sha256, verify
from .pilot_train import tensor_hash
from .ssa_mixstyle_evaluate import json_rows
from .stage4b_policy import FREEZE, centered_bias_norms, source_hashes, text_hash
from .stage4b_train import TRACES


def terminal_models(root, hashes):
    check_models(root, hashes)
    for name in hashes:
        if any(not torch.isfinite(t).all().item() for t in load_state(root / name).values()
               if torch.is_floating_point(t)):
            raise ValueError(f"Nonfinite checkpoint: {root / name}")


def trace_keys(rows):
    return [(row["round"], row["client"], row["batch"]) for row in rows]


def audit_exposures(root, cfg, receipt, caches):
    counts = cfg["train"]
    rounds, batches, size = (counts[k] for k in ("rounds", "max_local_batches", "batch_size"))
    smoke = receipt["mode"] == "smoke"
    first, mixes, alignment, exposures = (json_rows(root / TRACES[key]) for key in TRACES)
    expected = [(r, c, b) for r in range(1, rounds + 1) for c in range(4)
                for b in range(batches if smoke else 1)]
    if trace_keys(mixes) != expected or trace_keys(alignment) != expected or trace_keys(first) != expected[::batches if smoke else 1]:
        raise ValueError("Missing, duplicate or displaced first-batch and MixStyle trace records")
    if [(e["round"], e["client"]) for e in exposures] != [(r, c) for r in range(1, rounds+1) for c in range(4)]:
        raise ValueError("Incomplete private exposure rounds")
    bias_traces = dict(zip(expected, alignment, strict=True))
    norms = {c: centered_bias_norms(cache[1]) for c, cache in caches.items()}
    cumulative = {str(c): dict(samples=0, sum_lambda=0.0, sum_lambda_centered_bias_l2=0.0) for c in caches}
    for event in exposures:
        r, c = event["round"], event["client"]
        ids, bias, sources, labels = caches[c]
        rows = np.asarray(event["batches"], dtype=np.int64)
        lam = receipt["lambda_by_client"][c]
        if rows.shape != (batches, size) or np.unique(rows).size != rows.size:
            raise ValueError("Unexpected exposure row structure")
        idx = np.searchsorted(ids, rows)
        if np.any(idx >= len(ids)) or not np.array_equal(ids[idx], rows) or event["lambda"] != lam:
            raise ValueError("Exposure contains unaligned row or lambda")
        reference = {"samples": rows.size, "sum_lambda": lam * rows.size,
                     "sum_lambda_centered_bias_l2": lam * float(norms[c][idx].sum())}
        for key, value in reference.items():
            if not math.isclose(value, event[key], rel_tol=1e-12, abs_tol=1e-10):
                raise ValueError(f"Private exposure does not reproduce: {key}")
            cumulative[str(c)][key] += value
        for b in range(batches if smoke else 1):
            trace = bias_traces[r, c, b]
            sample = rows[b]
            digest = tensor_hash(torch.as_tensor(bias[idx[b]]))
            identity = tensor_hash(*(torch.as_tensor(array, dtype=torch.long)
                                     for array in (sample, sources[sample], labels[sample])))
            if (trace["identity_sha256"] != identity or trace["original_bias_sha256"] != digest
                or trace["used_bias_sha256"] != digest or trace["changed_rows"] != 0):
                raise ValueError("Recorded original bias or fit identity differs")
    for c, report in cumulative.items():
        if any(not math.isclose(v, receipt["exposure_by_client"][c][k], rel_tol=1e-12, abs_tol=1e-10)
               for k, v in report.items()):
            raise ValueError("Training completion exposure differs from per-round traces")
    return {"private_first_batches": len(first), "traced_mix_batches": len(mixes),
            "active_mix_batches": sum(m["active"] for m in mixes), "by_client": cumulative}


def lock_run(source, target, arm, mode, stage, settings, allocation, caches):
    if mode == "full":
        if not source.is_file():
            raise ValueError("Formal acceptance requires the original recovery archive")
    root = resolve_recovery(source, target, arm, extra_required=(
        "RUN_STARTED.json", TRACES["alignment"], TRACES["exposure"]))
    receipt = read_json(root / "TRAINING_COMPLETE.json")
    rounds = stage["checkpoint_rounds"] if mode == "full" else [stage["smoke"]["rounds"]]
    expected = {
        "arm": arm, "mode": mode, "aligned": False, "stage_sha256": text_hash(FREEZE),
        "source_sha256": source_hashes(), "input_manifest_sha256": stage["input_manifest_sha256"],
        "archive_sha256": stage["archive_sha256"], "lambda_by_client": allocation,
        "mixstyle": stage["mixstyle"], "ssa": {"feature": stage["ssa"]["feature"], "eta": stage["ssa"]["eta"]},
        "completed_rounds": rounds[-1], "scientific_evidence": False, "status": "training_complete_dev_pending",
    }
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Frozen training identity differs: {arm}")
    if any(receipt.get(k) != v for k, v in read_json(root / "RUN_STARTED.json").items()):
        raise ValueError(f"Start and complete receipts disagree: {arm}")
    if mode == "full":
        status = source.parent / f"tf_saci_stage4b_{arm}_STATUS.json"
        log = source.parent / f"tf_saci_stage4b_{arm}_TRAIN.log"
        if (read_json(status) != receipt or "V100" not in receipt["device"] or receipt["cuda"] != "11.8"
            or receipt["backbone_forwards"] != settings["full_backbone_forwards"]):
            raise ValueError(f"External status, device or full forward counts differ: {arm}")
        text = log.read_text(encoding="utf-8")
        if any(f"[heartbeat] round {r:03d} start" not in text for r in range(rounds[-1])):
            raise ValueError("External log does not cover all declared training rounds")
        for key in ("fit", "mix"):
            expected_trace = stage["frozen_first_fit_batch_sha256" if key == "fit" else "frozen_vanilla_mix_trace_sha256"]
            if receipt[f"{key}_trace_sha256"] != expected_trace:
                raise ValueError("Frozen full trace differs from A6")
    verify(root / "config.resolved.json", receipt["config_sha256"])
    cfg = read_json(root / "config.resolved.json")
    template = training_config(root, root, mode, cfg["device"])
    if normalized_config(cfg, arm) != normalized_config(template, arm) or cfg["checkpoints"]["save_rounds"] != rounds[:-1]:
        raise ValueError(f"Resolved config differs: {arm}")
    for key, name in TRACES.items():
        verify(root / name, receipt[f"{key}_trace_sha256"])
    with (root / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        metrics = list(csv.DictReader(stream))
    if ([int(row["round"]) for row in metrics] != list(range(rounds[-1]))
        or any(row["avg_acc"] or row["wcca"] or row["cfg"] for row in metrics)
        or not all(math.isfinite(float(row[k])) for row in metrics for k in ("local_loss", "col_loss"))):
        raise ValueError(f"Invalid metrics rows: {arm}")
    if set(receipt["checkpoint_sha256_by_round"]) != {str(r) for r in rounds}:
        raise ValueError(f"Unexpected checkpoint rounds: {arm}")
    for r in rounds:
        folder = root / "checkpoints" / (f"round_{r:03d}" if r != rounds[-1] else "")
        terminal_models(folder, receipt["checkpoint_sha256_by_round"][str(r)])
    audit = audit_exposures(root, cfg, receipt, caches)
    if mode == "full" and [v["samples"] for v in audit["by_client"].values()] != settings["planned_exposures"]:
        raise ValueError("Realized private exposures differ from the matched protocol")
    return {**receipt, "checkpoint_root": str(root / "checkpoints"), "exposure_audit": audit,
            "recovery_sha256": sha256(source) if mode == "full" else None}, root


def audit_pair(runs, mode):
    (a, path_a), (b, path_b) = runs
    keys = ("fit_trace_sha256", "mix_trace_sha256", "alignment_trace_sha256",
            "backbone_forwards", "device", "cuda", "torch", "torchvision")
    if any(a[k] != b[k] for k in keys):
        raise ValueError("Paired training environment, budget or first-batch traces differ")
    def exposures(path):
        return [(r["round"], r["client"], r["batches"]) for r in json_rows(path / TRACES["exposure"])]
    if exposures(path_a) != exposures(path_b):
        raise ValueError("Paired private batch source ordering differs")
    data_traces = {}
    if mode == "smoke":
        for name in ("public_trace.jsonl", *(f"audit_trace_c{c}.jsonl" for c in range(4))):
            if sha256(path_a / name) != sha256(path_b / name):
                raise ValueError(f"Paired smoke loader trace differs: {name}")
            data_traces[name] = len(json_rows(path_a / name))
    reports = [x["exposure_audit"]["by_client"] for x in (a, b)]
    means = []
    for d in reports:
        size = sum(q["samples"] for q in d.values())
        means.append({key: sum(q[key] for q in d.values()) / size
                      for key in ("sum_lambda", "sum_lambda_centered_bias_l2")})
    if not math.isclose(means[0]["sum_lambda"], means[1]["sum_lambda"], rel_tol=1e-12):
        raise ValueError("Actual exposure-weighted coefficients did not match")
    return {"mode": mode, "paired_private_row_order": True, "cpu_loader_traces": data_traces,
            "exposure_weighted_means": means}
