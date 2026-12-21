"""Formal V0.12 experiments. Independent per-arm authorizations. No legacy lock reuse."""
import argparse
import csv
import json
import math
import os
import shutil
import signal
import sys
import tarfile
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.tf_saci.v012_next import ARMS, HERE, JTT, M2, SPEC, input_pins, policy, require
from scripts.openi_external_s1 import dev, environment, job, lf, publish_then_infer, validate_models


def lock_path(arm):
    require(arm in ARMS, "unknown candidate")
    return HERE / (arm.upper() + "_LOCK.json")


def verify_sources(arm, expected):
    path = lock_path(arm)
    require(lf(path) == expected, "wrong launch lock")
    lock = json.loads(path.read_bytes())
    require(lock["arm"] == arm and lock["files"][SPEC.relative_to(ROOT).as_posix()] == lf(SPEC),
            "cross-arm source lock")
    for rel, digest in lock["files"].items():
        f = (ROOT / rel).resolve()
        require(f.is_relative_to(ROOT.resolve()) and lf(f) == digest, "source drift " + rel)
    job.check_sources(json.loads((HERE/"PHASE3B_SOURCE_LOCK.json").read_bytes()), ROOT)
    p = policy(arm)
    require(len(p["pairing"]) == 9 and p["training"]["rounds"] == 40, "pairing")
    return lock, p


def authorize(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--source_lock_sha256", required=True)
    parser.add_argument("--confirm_full", required=True, choices=["true"])
    args = parser.parse_args(argv)
    lock, p = verify_sources(args.arm, args.source_lock_sha256)
    require(lock["launch_authorized"] is True and p["status"] == "FROZEN" and os.name == "posix",
            "LOCKED: approval and frozen protocol required")
    if args.arm == M2:
        require(len(p["bias"]["clients"]) == 4 and len(p["bias"]["sha256"] or "") == 64,
                "missing gamma0 fit approval or cache")
    return p, args.source_lock_sha256


def unpack_g0(path, dest, p):
    pins = input_pins(p)
    job.verify(path, p["training"]["input_archive_sha256"])
    dest.mkdir(parents=True, exist_ok=False)
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            require(item.isfile() and item.name in pins, "unexpected gamma0 member")
            file = dest/item.name
            file.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(item) as src, file.open("xb") as out:
                shutil.copyfileobj(src,out)
            job.verify(file,pins.pop(item.name))
    require(not pins, "missing gamma0 files")
    manifest = json.loads((dest/"TRAINING_INPUT.json").read_bytes())
    require(manifest["gamma"] == 0 and manifest["files"] == p["gamma0"]["members"], "wrong gamma")


def train(root, roots, lock, started, policy):
    from experiments.tf_saci.external_s1_train import ExternalExperiment, phase3_config, verified_initialization
    from experiments.tf_saci.ssa_mixstyle_data import extract
    from experiments.tf_saci.v012_next import data_adapter

    arm, conf = policy["arm"], policy["training"]
    env = environment(policy)
    dev.verify(job.locate(roots, dev.DEV), policy["evaluation"]["dev_sha256"])
    inp, initial = root/"training_input", root/"initialization"
    out = root/"results"/arm
    job.unpack_sidecar(job.locate(roots, job.INIT_ARCHIVE), initial,
                       ["manifest.json", *(f"client_{i}.pt" for i in range(4))],
                       conf["initialization_archive_sha256"])
    verified_initialization(initial, 1)
    side = None
    if arm == JTT:
        extract(job.locate(roots, job.TRAIN_ARCHIVE), inp, conf["input_archive_sha256"],
                conf["train_manifest_sha256"])
        side = root/"errors"
        mask = policy["identification"]
        job.unpack_sidecar(job.locate(roots, mask["file"]), side,
                           [f"client_{c}.u8" for c in range(4)], mask["sha256"])
    else:
        unpack_g0(job.locate(roots,policy["gamma0"]["name"]),inp,policy)
        if arm == M2:
            side = root/"g0_bias"
            a = policy["bias"]
            job.unpack_sidecar(job.locate(roots,a["file"]),side,
                               [f"client_{c}.npz" for c in range(4)],a["sha256"])
    cfg = phase3_config(inp,out,arm,initial,"cuda")
    cfg["stage5a"]["local_objective"] = policy["method"]["name"]
    require(cfg["train"] == policy["schedule"] and cfg["models"]["names"] == conf["architectures"]
            and cfg["method"]["cl_module"] == "none" and cfg["method"]["lambda_jsd"] == 0
            and cfg["method"]["communication"] == "asymhfl_val" and not cfg["method"]["use_prime"]
            and cfg["method"]["strict_fit_audit"]["loader_seed"] == 20260910, "config drift")
    exp = ExternalExperiment(cfg, data_adapter(inp,side,policy,out))
    record = dict(name="cle_"+arm, arm=arm, training_seed=1, partition_seed=0, training=conf, gamma0_bias=policy.get("bias"),
                  environment=env, source_lock_sha256=lock, protocol_lf_sha256=lf(SPEC),
                  scientific_evidence=False, start_unix=time.time())
    job.write(out/"RUN_STARTED.json", record)
    print(f"[{arm}] verified inputs, Seed 1 and V100S", flush=True)
    tick = time.monotonic()
    exp.run()
    rec = job.finish(out, dict(record, training_seconds=time.monotonic()-tick,
                               elapsed_before_pack_seconds=time.monotonic()-started))
    rec.update(exp.extra_receipt())
    with (out/"metrics.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    require([int(m["round"]) for m in rows] == list(range(40))
            and all(math.isfinite(float(m[k])) for m in rows for k in ("local_loss","col_loss")), "metrics")
    artifacts = rec["artifacts_sha256"]
    rec["checkpoints"] = validate_models(out, artifacts)
    rec["endpoints"] = {f"client_{c}.pt": artifacts[f"checkpoints/client_{c}.pt"] for c in range(4)}
    rec["pairing"] = {k:artifacts[k] for k in policy["pairing"]}
    rec["paired"] = (rec["pairing"] == policy["pairing"] and
                     rec["error_exposures"] == policy["expected_error_exposures"])
    job.write(out/"TRAINING_COMPLETE.json", rec)
    return rec



def main():
    started = time.monotonic()
    policy, lock = authorize()
    prefix = "cle_"+policy["arm"]
    def deadline(*_):
        raise TimeoutError("V0.12 task deadline")
    signal.signal(signal.SIGALRM,deadline)
    signal.alarm(max(1, int(21000 - (time.monotonic()-started))))
    ctx = job.prepare_c2net()
    job.require_upload_context(ctx)
    from c2net.context import upload_output
    require(callable(upload_output) and getattr(ctx,"dataset_path",None), "c2net unavailable")
    require(not any(Path(ctx.output_path).glob(prefix+"_*")), "existing task output")
    roots = [Path(ctx.dataset_path)]
    root = ROOT/"local_runs"/prefix
    root.mkdir(parents=True,exist_ok=False)
    log = root/f"{prefix}_TRAIN.log"
    stage = "train"
    try:
        signal.alarm(max(1, int(18600 - (time.monotonic()-started))))
        with log.open("x",encoding="utf8",buffering=1) as f, redirect_stdout(job.Tee(sys.stdout,f)), \
                redirect_stderr(job.Tee(sys.stderr,f)):
            receipt = train(root,roots,lock,started,policy)
        signal.alarm(max(1, int(21000 - (time.monotonic()-started))))
        stage = "recovery_or_inference"
        publish_then_infer(ctx,root,roots,receipt,log,started,policy)
    except Exception as error:
        signal.alarm(max(1, int(21540 - (time.monotonic()-started))))
        hold = root/f"{prefix}_HOLD.json"
        dev.write(hold,dict(status="TECHNICAL_HOLD", scientific_evidence=False, stage=stage,
                            error=type(error).__name__))
        files = [hold, log]
        if stage == "recovery_or_inference" and not (root/"recovery_upload_returned").exists():
            if (root/f"{prefix}_STATUS.json").exists():
                files.extend([root/f"{prefix}_STATUS.json", root/f"{prefix}_recovery_outputs.tar.gz"])
            else:
                files.append(job.package_recovery_outputs(root/"results", root/"no_configs", root/f"{prefix}_partial.tar.gz"))
        if stage == "train" and (root/"results").exists():
            files.append(job.package_recovery_outputs(root/"results", root/"no_configs",
                                                       root/f"{prefix}_partial.tar.gz"))
        job.upload(ctx, files)
        raise


if __name__ == "__main__":
    main()
