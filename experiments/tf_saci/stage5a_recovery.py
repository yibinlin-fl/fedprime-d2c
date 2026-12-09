"""Issue an independent Stage 5A supplemental receipt from untouched OpenI archives."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import tarfile

import numpy as np


REPO = Path(__file__).resolve().parents[2]
ARMS = ("erm", "pew_ber", "naive", "static_prop")
KEYS = ("round", "client", "batch")
BUDGET = {"private": 10240, "public": 1280, "routing": 960, "other": 0}
CHECKPOINT = re.compile(r"checkpoints/(?:(round_0[23]0)/)?client_([0-3])\.pt")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    if isinstance(value, bytes):
        return hashlib.sha256(value).hexdigest()
    with value.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def lf(data):
    return data.replace(b"\r\n", b"\n")


def read_json(path):
    return json.loads(path.read_bytes())


def jsonl(data):
    return [json.loads(line) for line in data.splitlines()]


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def read_archive(path, arm):
    files, weights = {}, {}
    prefix = f"outputs/{arm}/"
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            rel = PurePosixPath(item.name)
            require(not rel.is_absolute() and ".." not in rel.parts, item.name)
            if item.isdir():
                continue
            require(item.isfile() and item.name.startswith(prefix), item.name)
            name = item.name.removeprefix(prefix)
            checkpoint = CHECKPOINT.fullmatch(name)
            if checkpoint:
                number, client = checkpoint.groups()
                key = str(int(number.split("_")[1])) if number else "40"
                group = weights.setdefault(key, {})
                filename = f"client_{client}.pt"
                require(filename not in group, name)
                with archive.extractfile(item) as member:
                    group[filename] = hashlib.file_digest(member, "sha256").hexdigest()
            elif name.endswith((".json", ".jsonl", ".csv")):
                require(name not in files and item.size < 25_000_000, name)
                with archive.extractfile(item) as member:
                    files[name] = member.read()
    return files, weights


def normalize_config(config, expected, arm):
    run = PurePosixPath(f"/tmp/code/fedprime-d2c/local_runs/tf_saci_stage5a_seed1_{arm}")
    # Every admitted difference is a validated path or the output basename derived from it.
    changes = {
        ("output_root",): run / "results",
        ("checkpoints", "load_dir"): run / "initialization",
        ("data", "private_root"): run / "training_input/private",
        ("data", "public_root"): run / "training_input/public",
        ("method", "strict_fit_audit", "split_path"): run / "training_input/splits/strict_cle_v2_factorial_seed0_split0.npz",
    }
    if arm == "pew_ber":
        checkpoint = PureWindowsPath(expected["stage5a"]["fedease"]["pew"]["checkpoint"])
        require(checkpoint.parts[-3:] == ("openi_input_verified", "pew_standard", "pew_standard.pt"),
                "A1 frozen reference checkpoint path")
        changes.update({
            ("stage5a", "fedease", "pew", "annotation_root"): run / "frozen_pew",
            ("stage5a", "fedease", "pew", "checkpoint"): run / "training_input/pew_standard/pew_standard.pt",
        })
    for keys, exact in changes.items():
        actual, frozen = config, expected
        for key in keys[:-1]:
            actual, frozen = actual[key], frozen[key]
        require(actual[keys[-1]] == str(exact), f"{arm} unexpected path {keys}")
        actual[keys[-1]] = frozen[keys[-1]]
    require(config["experiment_name"] == arm and expected["experiment_name"] == f"seed1_{arm}",
            f"{arm} output name differs from frozen launcher relation")
    config["experiment_name"] = expected["experiment_name"]
    require(config == expected, f"{arm} has a non-path configuration difference")
    return [".".join(keys) for keys in changes] + ["experiment_name (output basename)"]


def log_proof(log, arm, observed_rows, complete):
    start = re.search(rf"^\[stage5a pair\] (?:suying|chujiu): starting {arm} \([12]/2\)", log, re.M)
    require(start is not None, f"{arm} log entry missing")
    segment = log[start.start():]
    next_arm = re.search(r"^\[stage5a pair\] \w+: starting ", segment[1:], re.M)
    if next_arm:
        segment = segment[:next_arm.start() + 1]
    rounds = re.findall(r"^\[round (\d+)\].*local_loss=", segment, re.M)
    require(rounds == [f"{r:03d}" for r in range(40)], f"{arm} log has incomplete rounds")
    terminal = re.search(rf"^\[checkpoint\] saved 4 client models to .*/results/{arm}/checkpoints\s*$", segment, re.M)
    require(terminal is not None and terminal.start() > segment.index("[round 039]"),
            f"{arm} terminal save is absent or out of order")
    require(observed_rows[-1]["round"] == "39", f"{arm} terminal metric unavailable")
    if complete:
        require(f"{arm} entry exited successfully" in segment[terminal.end():], arm)
    else:
        tail = segment[terminal.end():]
        require("stage5a_train.py\", line 373" in tail and "Actual full MixStyle trace differs from the CPU plan" in tail
                and f"{arm}_partial_outputs.tar.gz" in tail, f"{arm} failed outside known terminal hash check")
    return {"log_completed_rounds": len(rounds), "last_round_log_before_terminal_save": True,
            "last_update_proof": "final local epoch returned normally with skip_nonfinite=false; round metric then final state_dict save",
            "optimizer_state_in_recovery": False}


def trace_arrays(data):
    entries = jsonl(data)
    keys = [(row["round"], row["client"], row["batch"]) for row in entries]
    require(keys == [(r,c,b) for r in range(1,41) for c in range(4) for b in range(64)], "MixStyle batch keys")
    active = np.array([row["active"] for row in entries], dtype=bool)
    for row in entries:
        if row["active"]:
            require(sorted(row["donor_rows"]) == list(range(64)) and len(row["keep"]) == 64, "Invalid active mix")
        else:
            require(row["donor_rows"] is None and row["keep"] is None, "Invalid inactive mix")
    donors = np.array([row["donor_rows"] for row in entries if row["active"]], dtype=np.int64)
    mix = np.array([row["keep"] for row in entries if row["active"]], dtype=np.float64)
    require(np.isfinite(mix).all() and ((0 <= mix) & (mix <= 1)).all(), "Invalid MixStyle coefficient")
    return active, donors, mix


def mix_equivalence(plan, actual):
    ap, dp, vp = trace_arrays(plan)
    aa, da, va = trace_arrays(actual)
    require(np.array_equal(ap, aa) and np.array_equal(dp, da), "MixStyle activation or donor changed")
    t0, t1 = (v.astype("<f4") for v in (vp, va))
    comp0, comp1 = (np.subtract(np.float32(1), t, dtype=np.float32) for t in (t0, t1))
    t_diffs = int(np.count_nonzero(t0.view("<u4") != t1.view("<u4")))
    complement_diffs = int(np.count_nonzero(comp0.view("<u4") != comp1.view("<u4")))
    require(t_diffs == complement_diffs == 0, "MixStyle effective coefficient or complement differs")
    return {
        "rows": len(ap), "coefficients": vp.size, "batch_keys_equal": True, "activation_equal": True,
        "donor_indices_equal": True, "plan_sha256_lf": digest(lf(plan)), "observed_sha256_lf": digest(lf(actual)),
        "observed_original_hash_pass": digest(lf(plan)) == digest(lf(actual)),
        "float64_differing_coefficients": int(np.count_nonzero(vp.view("u8") != va.view("u8"))),
        "float64_max_observed_ulp": int(np.max(np.abs(vp.view("i8") - va.view("i8")))),
        "float64_max_observed_abs_difference": float(np.max(np.abs(vp - va))),
        "effective_dtype": "float32", "t_bitwise_mismatches": t_diffs,
        "one_minus_t_bitwise_mismatches": complement_diffs,
    }


def accept(workspace, output, logs):
    run = workspace / "local_runs/tf_saci_stage5a_20261208"
    archive_audit = read_json(run / "mixstyle_failure_probe_20261209/FOUR_ARM_RECOVERY_AND_MIXSTYLE_AUDIT.json")
    freeze = read_json(REPO / "experiments/tf_saci/STAGE5A_ENGINEERING_LOCK.json")
    protocol = read_json(REPO / "experiments/tf_saci/STAGE5A_PROTOCOL.json")
    training_assets = read_json(run / "ASSET_MANIFEST.json")
    config_file = run / "engineering_acceptance/FROZEN_TRAINING_CONFIGS.json"
    require(digest(config_file) == "14a01b6fa638f81b29ea902507fd2c5e3766c68e80a26548a03a8022470056fc",
            "Previously frozen resolved configuration record changed")
    configs = read_json(config_file)
    require(all(digest(lf((REPO / name).read_bytes())) == expected
                for name, expected in freeze["sources"].items()), "Frozen training code changed")
    plan = freeze["full_cpu_plan"]
    planned_mix = (run / "cpu_full_dataflow_plan/cc_mix_trace.jsonl").read_bytes()
    require(digest(lf(planned_mix)) == plan["mix_trace_sha256"], "Frozen local MixStyle plan changed")
    trace, alignment, records = {}, {}, {}
    prior = archive_audit["arms"]
    share = ("public_trace", *(f"audit_trace_c{i}" for i in range(4)))
    for arm in ARMS:
        cached = prior[arm]
        path = Path(cached["archive"])
        require(path.is_relative_to(workspace / "outputs/openi_downloads/tf_saci_stage5a_seed1")
                and path.stat().st_size == cached["archive_bytes"] and digest(path) == cached["archive_sha256"],
                f"{arm} original archive identity changed")
        files, hashes = read_archive(path, arm)
        require(hashes == cached["checkpoints_sha256"] and cached["strict_finite_checkpoints"] == 12
                and cached["checkpoint_floating_dtypes"] == ["torch.float32"], f"{arm} weight verification changed")
        start = json.loads(files["RUN_STARTED.json"])
        require(start["config_sha256"] == digest(files["config.resolved.json"]) and start["source_sha256"] == freeze["sources"]
                and start["input_files"] == training_assets["training_input_files"]
                and start["initialization"]["clients"] == training_assets["seed1_initialization"]
                and start["public_membership_sha256"] == protocol["public_membership_sha256"]
                and json.loads(files["LOADED_INITIALIZATION.json"]) == freeze["initialization_tensor_sha256"]
                and (start["arm"],start["training_seed"],start["mode"]) == (arm,1,"full"),
                f"{arm} inputs, initialized tensors or runtime receipt mismatch")
        cfg = json.loads(files["config.resolved.json"])
        normalized = normalize_config(cfg, configs[arm], arm)
        members = list(csv.DictReader(io.StringIO(files["metrics.csv"].decode())))
        require([m["round"] for m in members] == list(map(str, range(40))) and
                all(not any(m[k] for k in ("avg_acc","wcca","cfg")) and
                    all(math.isfinite(float(m[k])) for k in ("local_loss","col_loss")) for m in members),
                f"{arm} invalid training metrics")
        is_pew = arm == "pew_ber"
        require(start["pew_annotation_sha256"] == (protocol["pew_sha256"] if is_pew else None) and
                all((float(row["fedease_ber_valid_groups"]) == 50.25
                     and float(row["fedease_ber_loss"]) == float(row["local_loss"])) if is_pew
                    else not row["fedease_ber_valid_groups"] for row in members), f"{arm} learned PEW use")
        expos = jsonl(files["exposure_trace.jsonl"])
        require([(x["round"], x["client"]) for x in expos] == [(r,c) for r in range(1,41) for c in range(4)]
                and all(x["samples"] == 4096 and x["pulled_untrained"] == 64 for x in expos)
                and sum(x["samples"] for x in expos) == 655360, f"{arm} actual exposure")
        require(all(digest("".join(row[k] for row in expos).encode()) == h for k, h in plan["identity_digests"].items())
                and digest(lf(files["local_batch_trace.jsonl"])) == plan["local_first_trace_sha256"], f"{arm} private plan")
        shared = {key: digest(lf(files[f"{key}.jsonl"])) for key in share}
        require(len(jsonl(files["public_trace.jsonl"])) == 160
                and all(len(jsonl(files[f"audit_trace_c{c}.jsonl"])) == 240 for c in range(4)), f"{arm} audit counts")
        baseline = arm in ("erm","pew_ber")
        if baseline:
            receipt = json.loads(files["TRAINING_COMPLETE.json"])
            require(all(receipt[k] == v for k,v in start.items())
                    and receipt["status"] == "training_complete_dev_pending"
                    and receipt["completed_rounds"] == 40 and receipt["checkpoint_sha256_by_round"] == hashes
                    and receipt["backbone_forwards"] == BUDGET and receipt["exposure_by_client"] == [163840]*4
                    and receipt["loaded_initialization_sha256"] == digest(files["LOADED_INITIALIZATION.json"])
                    and all(digest(files[f"{k}.jsonl"]) == v for k,v in receipt["trace_sha256"].items()), f"{arm} receipt")
            evidence = "original actual backbone-hook counters in verified completion receipt"
        else:
            require("TRAINING_COMPLETE.json" not in files, f"{arm} unexpected terminal receipt")
            require(all(x["lambda"] == cached["lambda_by_client"][x["client"]]
                        and x["sum_lambda"] == x["samples"] * x["lambda"]
                        and math.isfinite(x["sum_lambda_centered_bias_l2"]) for x in expos)
                    and start["lambda_by_client"] == cached["lambda_by_client"], f"{arm} actual SSA lambda")
            alignment[arm] = lf(files["alignment_trace.jsonl"])
            aligned = jsonl(alignment[arm])
            require(len(aligned) == 10240 and all(x["original_bias_sha256"] == x["used_bias_sha256"]
                                                and x["changed_rows"] == 0 for x in aligned), f"{arm} SSA bias")
            require([tuple(x[k] for k in KEYS) for x in aligned] ==
                    [tuple(x[k] for k in KEYS) for x in jsonl(files["cc_mix_trace.jsonl"])], f"{arm} SSA alignment keys")
            trace[arm] = lf(files["cc_mix_trace.jsonl"])
            evidence = ("actual backbone-hook equality assertion at frozen stage5a_train.py:357 passed, "
                        "proved by reaching the later line 373 hash exception in the original log; "
                        "public/audit trace counts independently verified")
        record = log_proof(logs["chujiu" if arm in ("pew_ber","static_prop") else "suying"], arm, members, baseline)
        records[arm] = {**cached, "normalized_config_paths": normalized, "checkpoint_save_and_update": record,
                        "original_completion_receipt_preserved": baseline,
                        "original_arm_status": "success" if baseline else "failed_raw_mixstyle_sha256",
                        "actual_backbone_forwards": BUDGET, "forward_count_evidence": evidence,
                        "actual_exposure": sum(x["samples"] for x in expos), "shared_trace_sha256_lf": shared,
                        "runtime_config": cfg["models"], "learned_pew_hard_ber": is_pew,
                        "round_elapsed_seconds_sum": sum(float(x["round_seconds"]) for x in members),
                        "peak_training_cuda_mib": max(float(x["peak_cuda_memory_mb"]) for x in members)}
        print(f"{arm}: 40 rounds, 12 pinned weights, config exact and forward counts evidenced", flush=True)
    require(len({tuple(v["shared_trace_sha256_lf"].items()) for v in records.values()}) == 1, "Public/audit streams differ")
    require(alignment["naive"] == alignment["static_prop"], "SSA bias/identity trace differs across candidate arms")
    require(trace["naive"] == trace["static_prop"], "Cloud Float64 trajectories differ")
    mix = mix_equivalence(planned_mix, trace["naive"])
    require(not mix["observed_original_hash_pass"], "Historical failure evidence disagrees")
    write_json(output, {
        "status": "SUPPLEMENTAL_PASS", "authorization": "Author Stage 5A joint GPT/Gemini CONDITIONAL GO",
        "original_openi_pair_status": {"suying": "Failed", "chujiu": "Failed"},
        "original_technical_hold": "raw MixStyle JSONL SHA-256 failed in both candidates",
        "supplemental_training_technical_hold_released": True, "dev_provenance": "HOLD_DEV_PROVENANCE",
        "config_reference_sha256": digest(config_file), "frozen_source_files": len(freeze["sources"]),
        "original_logs_sha256_lf": {key: digest(lf(text.encode("utf-8"))) for key, text in logs.items()},
        "training_arms": records, "cross_platform_mixstyle": mix,
        "cloud_cross_arm_float64_trace_exact_lf": True, "cloud_cross_arm_bias_and_identity_trace_exact": True,
        "effective_precision_proof": {
            "cast_before_arithmetic": "cc_mix.py:31 casts keep to features.dtype; lines 32-33 call torch.lerp",
            "complement": "No Float64 complement path; independently compared all Float32 t and 1-t bits",
            "other_paths": "Beta draw count fixed by activation; no coefficient-dependent caller RNG branch; original SSA bias used with aligned=False; Float64 values logged only",
            "precision": "FP32, no autocast in this frozen training path; checkpoint floating tensors verified FP32",
            "future_a9_if_authorized": "also require exact normalized cloud Float64 trace",
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suying-log", type=Path, required=True)
    parser.add_argument("--chujiu-log", type=Path, required=True)
    args = parser.parse_args()
    logs = {key: getattr(args, f"{key}_log").read_text(encoding="utf-8") for key in ("suying", "chujiu")}
    accept(args.workspace, args.output, logs)


if __name__ == "__main__":
    main()
