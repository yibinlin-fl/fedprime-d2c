"""One locked RAHFL-fidelity S1 prefix. Publish Recovery before isolated Dev."""
import argparse
import csv
import hashlib
import io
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

from experiments.tf_saci.rahfl_budget import (
    ARM, N, POLICY, PREFIX, SPEC, bounds, prefix_hashes, require, validate_work,
)
from scripts import openi_tf_saci_phase3a_entry as job, openi_phase3a_dev as dev
from scripts.openi_m2_s0_dev import check_order

LOCK = SPEC.with_name("RAHFL_BUDGET_LOCK.json")


def lf(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_sources(expected):
    require(lf(LOCK) == expected, "wrong launch lock")
    lock = json.loads(LOCK.read_bytes())
    for path, digest in lock["files"].items():
        require(lf(ROOT / path) == digest, "changed source " + path)
    base = json.loads(SPEC.with_name("PHASE3B_SOURCE_LOCK.json").read_bytes())
    job.check_sources(base, ROOT)
    bounds()
    return lock


def authorize(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--source_lock_sha256", required=True)
    parser.add_argument("--confirm_full", required=True, choices=["true"])
    args = parser.parse_args(argv)
    lock = verify_sources(args.source_lock_sha256)
    require(lock["launch_authorized"] is True and os.name == "posix", "LOCKED: no authorized GPU job")
    return args.source_lock_sha256


def environment():
    env = job.environment(POLICY["resources"])
    require(env.get("gpu_uuid") and {k:v for k,v in env.items() if k!="gpu_uuid"}
            == POLICY["environment_except_uuid"], "Phase 3A environment drift")
    return env


def train(root, roots, lock, started):
    from experiments.tf_saci.rahfl_budget_train import prepare
    from experiments.tf_saci.ssa_mixstyle_data import extract
    conf = POLICY["training"]
    env = environment()
    dev.verify(job.locate(roots, dev.DEV), POLICY["evaluation"]["dev_sha256"])
    inp, initial, out = root/"training_input", root/"initialization", root/"results"/ARM
    extract(job.locate(roots, job.TRAIN_ARCHIVE), inp, conf["input_archive_sha256"], conf["train_manifest_sha256"])
    job.unpack_sidecar(job.locate(roots, job.INIT_ARCHIVE), initial,
                       ["manifest.json", *(f"client_{i}.pt" for i in range(4))],
                       conf["initialization_archive_sha256"])
    exp = prepare(inp, initial, out, "cuda")
    record = dict(name=PREFIX, arm=ARM, seed=1, training=conf, environment=env, source_lock_sha256=lock,
                  protocol_lf_sha256=lf(SPEC), scientific_evidence=False)
    job.write(out/"RUN_STARTED.json", record)
    print("[budget] verified inputs, Seed 1 and V100S; prefix", N, flush=True)
    tick = time.monotonic()
    exp.run()
    elapsed = time.monotonic()-tick
    with (out/"metrics.csv").open(encoding="utf8", newline="") as f:
        metrics = list(csv.DictReader(f))
    require([int(m["round"]) for m in metrics] == list(range(N))
            and all(not m["avg_acc"] and all(math.isfinite(float(m[k])) for k in ("local_loss","col_loss"))
                    for m in metrics), "metrics or training isolation")
    total = validate_work(exp.rows)
    require(exp.calls == dict(private=N*512, public=N*32, routing=N*24, other=0)
            and exp.isolated_training.exposures == [4096*N]*4, "actual exposure/forward mismatch")
    pins = prefix_hashes(out)
    artifacts = {x.relative_to(out).as_posix():job.sha(x) for x in out.rglob("*") if x.is_file()}
    terminal = {f"client_{c}.pt":artifacts[f"checkpoints/client_{c}.pt"] for c in range(4)}
    require("terminal_state.pt" in artifacts, "missing training state")
    receipt = dict(record, status="training_complete_dev_pending", rounds=N, endpoints=terminal,
                   pairing=pins, work=exp.rows, core_flops=total, exposure=exp.isolated_training.exposures,
                   forward=exp.calls, metrics=metrics, artifacts=artifacts, training_seconds=elapsed,
                   seconds_before_pack=time.monotonic()-started)
    job.write(out/"TRAINING_COMPLETE.json", receipt)
    return receipt


def infer(root, roots, receipt, bundle):
    from scripts.openi_tf_saci_phase3b_entry import CheckpointRoot
    env = environment()
    require(env == receipt["environment"], "device changed")
    ev = POLICY["evaluation"]
    out = root/"results"/ARM
    pins = dict(dev_sha256=ev["dev_sha256"], dev_manifest_sha256=ev["manifest_sha256"],
                formal={"models":{ARM:{"endpoints":receipt["endpoints"]}}})
    views = dev.prepare_views(roots, root/"evaluation", pins)
    order = check_order(views, ev)
    require([len(views[k].labels) for k in ("clean","corrupted","grid")] == ev["model_views"], "Dev coverage")
    dest = root/"predictions"
    dest.mkdir()
    # The old display string hardcodes round40. Keep the actual prediction implementation unchanged.
    buf = io.StringIO()
    with redirect_stdout(buf):
        outputs = dev.predict(CheckpointRoot({ARM:out/"checkpoints"}), views, pins, "formal", dest)
    print(buf.getvalue().replace("round40 complete", f"round{N} complete"), flush=True)
    require(set(outputs[ARM]) == set(f"client_{i}.npz" for i in range(4)), "prediction inventory")
    dev.package(dest, bundle, dict(outputs=outputs, environment=env, row_order=order, round=N,
                dev_manifest_sha256=ev["manifest_sha256"], model_pins=pins["formal"]["models"],
                batch_size=64, fp32_tf32_disabled=True, deterministic=True, training_seed=1,
                source_lock_sha256=receipt["source_lock_sha256"],
                training_complete_sha256=job.sha(out/"TRAINING_COMPLETE.json")))


def publish_then_infer(ctx, root, roots, receipt, log, started):
    recovery, status, bundle = (root/f"{PREFIX}_{n}" for n in
                                ("recovery_outputs.tar.gz","STATUS.json","predictions.tar.gz"))
    job.package_recovery_outputs(root/"results", root/"no_configs", recovery)
    job.write(status,dict(receipt, recovery_sha256=job.sha(recovery), recovery_bytes=recovery.stat().st_size,
                          training_complete_sha256=job.sha(root/"results"/ARM/"TRAINING_COMPLETE.json")))
    job.upload(ctx,[recovery,status,log])
    print("[budget] Recovery upload call returned; starting isolated Dev",flush=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    proc = multiprocessing.get_context("spawn").Process(target=infer,args=(root,roots,receipt,bundle))
    tick = time.monotonic()
    proc.start()
    try:
        proc.join()
        require(proc.exitcode == 0 and bundle.is_file(), "inference failed")
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
    evidence = root/f"{PREFIX}_INFER.json"
    job.write(evidence, dict(status="pending_cpu", scientific_evidence=False, log_sha256=job.sha(log),
              predictions_sha256=job.sha(bundle), training_status_sha256=job.sha(status),
              inference_process_seconds=time.monotonic()-tick, before_final_upload=time.monotonic()-started))
    job.upload(ctx,[bundle,evidence])
    print("[budget] predictions pending CPU verification", flush=True)


def main():
    started = time.monotonic()
    lock = authorize()
    def deadline(*_):
        raise TimeoutError("budget task deadline")
    signal.signal(signal.SIGALRM,deadline)
    signal.alarm(max(1, int(21000 - (time.monotonic()-started))))
    ctx = job.prepare_c2net()
    job.require_upload_context(ctx)
    from c2net.context import upload_output
    require(callable(upload_output) and getattr(ctx,"dataset_path",None), "c2net unavailable")
    require(not any(Path(ctx.output_path).glob(PREFIX+"_*")), "existing task output")
    roots = [Path(ctx.dataset_path)]
    root = ROOT/"local_runs"/PREFIX
    root.mkdir(parents=True,exist_ok=False)
    log = root/f"{PREFIX}_TRAIN.log"
    stage = "train"
    try:
        with log.open("x",encoding="utf8",buffering=1) as f, redirect_stdout(job.Tee(sys.stdout,f)), \
                redirect_stderr(job.Tee(sys.stderr,f)):
            receipt = train(root,roots,lock,started)
        stage = "recovery_or_inference"
        publish_then_infer(ctx,root,roots,receipt,log,started)
    except Exception as error:
        signal.alarm(max(1, int(21540 - (time.monotonic()-started))))
        hold = root/f"{PREFIX}_HOLD.json"
        dev.write(hold,dict(status="TECHNICAL_HOLD", scientific_evidence=False, stage=stage,
                            error=type(error).__name__))
        files = [hold, log]
        if stage == "train" and (root/"results").exists():
            files.append(job.package_recovery_outputs(root/"results", root/"no_configs",
                                                       root/f"{PREFIX}_partial.tar.gz"))
        job.upload(ctx, files)
        raise


if __name__ == "__main__":
    main()
