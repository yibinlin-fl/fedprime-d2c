"""One independently locked external arm. Phase 3A training, Recovery first, isolated Dev."""
import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import time
from contextlib import redirect_stdout, redirect_stderr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.tf_saci.cr_btd import require
from scripts.openi_cr_btd_s1 import job, dev, check_order, lf, validate_models

HERE = ROOT / "experiments/tf_saci"
ARMS = ("cvar_dro_s1", "jtt_s1")


def paths(arm):
    require(arm in ARMS, "unknown external arm")
    return HERE / f"{arm}.json", HERE / f"{arm.upper()}_LOCK.json"


def verify_sources(arm, expected):
    spec, path = paths(arm)
    require(lf(path) == expected, "wrong launch lock")
    lock = json.loads(path.read_bytes())
    require(lock["arm"] == arm and lock["files"][spec.relative_to(ROOT).as_posix()] == lf(spec),
            "cross-arm lock")
    for name, pin in lock["files"].items():
        require(lf(ROOT/name) == pin, "source drift: " + name)
    job.check_sources(json.loads((HERE/"PHASE3B_SOURCE_LOCK.json").read_bytes()), ROOT)
    policy = json.loads(spec.read_bytes())
    require(policy["arm"] == arm and len(policy["pairing"]) == 9 and policy["training"]["rounds"] == 40,
            "contract mismatch")
    return lock, policy


def authorize(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--source_lock_sha256", required=True)
    parser.add_argument("--confirm_full", required=True, choices=["true"])
    args = parser.parse_args(argv)
    lock, policy = verify_sources(args.arm, args.source_lock_sha256)
    require(lock["launch_authorized"] is True and os.name == "posix", "LOCKED: no authorized GPU job")
    return policy, args.source_lock_sha256


def environment(policy):
    env = job.environment(policy["resources"])
    require(env.get("gpu_uuid") and {k:v for k,v in env.items() if k!="gpu_uuid"}
            == policy["environment_except_uuid"], "Phase 3A environment drift")
    return env


def train(root, roots, lock, started, policy):
    from experiments.tf_saci.external_s1_train import prepare
    from experiments.tf_saci.ssa_mixstyle_data import extract

    arm = policy["arm"]
    conf = policy["training"]
    env = environment(policy)
    dev.verify(job.locate(roots, dev.DEV), policy["evaluation"]["dev_sha256"])
    inp, initial = root/"training_input", root/"initialization"
    out = root/"results"/arm
    extract(job.locate(roots, job.TRAIN_ARCHIVE), inp, conf["input_archive_sha256"], conf["train_manifest_sha256"])
    job.unpack_sidecar(job.locate(roots, job.INIT_ARCHIVE), initial,
                       ["manifest.json", *(f"client_{i}.pt" for i in range(4))],
                       conf["initialization_archive_sha256"])
    masks = None
    if arm == "jtt_s1":
        masks = root/"errors"
        mask = policy["identification"]
        job.unpack_sidecar(job.locate(roots, mask["file"]), masks,
                           [f"client_{c}.u8" for c in range(4)], mask["sha256"])
    exp = prepare(inp, masks, initial, out, "cuda", policy)
    record = dict(name="cle_"+arm, arm=arm, training_seed=1, partition_seed=0, training=conf,
                  environment=env, source_lock_sha256=lock, protocol_lf_sha256=lf(paths(arm)[0]),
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


def infer(root, roots, receipt, bundle, policy):
    arm = policy["arm"]
    from scripts.openi_tf_saci_phase3b_entry import CheckpointRoot
    env = environment(policy)
    require(env == receipt["environment"], "device changed")
    ev = policy["evaluation"]
    out = root/"results"/arm
    pins = dict(dev_sha256=ev["dev_sha256"], dev_manifest_sha256=ev["manifest_sha256"],
                formal={"models":{arm:{"endpoints":receipt["endpoints"]}}})
    views = dev.prepare_views(roots, root/"evaluation", pins)
    order = check_order(views, ev)
    require([len(views[k].labels) for k in ("clean","corrupted","grid")] == ev["model_views"], "Dev coverage")
    dest = root/"predictions"
    dest.mkdir()
    outputs = dev.predict(CheckpointRoot({arm:out/"checkpoints"}), views, pins, "formal", dest)
    require(set(outputs[arm]) == set(f"client_{i}.npz" for i in range(4)), "prediction inventory")
    dev.package(dest, bundle, dict(outputs=outputs, environment=env, row_order=order, round=40,
                dev_manifest_sha256=ev["manifest_sha256"], model_pins=pins["formal"]["models"],
                batch_size=64, fp32_tf32_disabled=True, deterministic=True, training_seed=1,
                source_lock_sha256=receipt["source_lock_sha256"],
                training_complete_sha256=job.sha(out/"TRAINING_COMPLETE.json")))


def publish_then_infer(ctx, root, roots, receipt, log, started, policy):
    arm = policy["arm"]
    prefix = "cle_"+arm
    recovery, status, bundle = (root/f"{prefix}_{n}" for n in
                                ("recovery_outputs.tar.gz","STATUS.json","predictions.tar.gz"))
    job.package_recovery_outputs(root/"results", root/"no_configs", recovery)
    job.write(status,dict(receipt, recovery_sha256=job.sha(recovery), recovery_bytes=recovery.stat().st_size,
                          training_complete_sha256=job.sha(root/"results"/arm/"TRAINING_COMPLETE.json")))
    job.upload(ctx,[recovery,status,log])
    (root/"recovery_upload_returned").touch(exist_ok=False)
    require(receipt["paired"], "Phase 3A pairing drift")
    print(f"[{arm}] Recovery upload call returned; starting isolated Dev",flush=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    proc = multiprocessing.get_context("spawn").Process(target=infer,args=(root,roots,receipt,bundle,policy))
    tick = time.monotonic()
    proc.start()
    try:
        proc.join()
        require(proc.exitcode == 0 and bundle.is_file(), "inference failed")
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
    evidence = root/f"{prefix}_INFER.json"
    job.write(evidence, dict(status="pending_cpu", scientific_evidence=False, log_sha256=job.sha(log),
              predictions_sha256=job.sha(bundle), training_status_sha256=job.sha(status),
              inference_process_seconds=time.monotonic()-tick, before_final_upload=time.monotonic()-started))
    job.upload(ctx,[bundle,evidence])
    print(f"[{arm}] predictions pending CPU verification", flush=True)


def main():
    started = time.monotonic()
    policy, lock = authorize()
    prefix = "cle_"+policy["arm"]
    def deadline(*_):
        raise TimeoutError("external task deadline")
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
