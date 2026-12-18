"""Single locked CR-BTD S1 job. Publish Recovery before isolated Dev."""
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

from experiments.tf_saci.cr_btd import ARM, PREFIX, SPEC, policy, require

POLICY = policy()
N = POLICY["training"]["rounds"]
from scripts import openi_tf_saci_phase3a_entry as job, openi_phase3a_dev as dev
from scripts.openi_m2_s0_dev import check_order

LOCK = SPEC.with_name("CR_BTD_S1_LOCK.json")


def lf(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_sources(expected):
    require(lf(LOCK) == expected, "wrong launch lock")
    lock = json.loads(LOCK.read_bytes())
    for path, digest in lock["files"].items():
        require(lf(ROOT / path) == digest, "changed source " + path)
    base = json.loads(SPEC.with_name("PHASE3B_SOURCE_LOCK.json").read_bytes())
    job.check_sources(base, ROOT)
    require(N == 40 and POLICY["training"]["lambda"] == 0.5 and len(POLICY["pairing"]) == 9, "contract")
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


def validate_models(out, artifacts):
    import torch
    from experiments.tf_saci.stage5a_dev_inference import model_factory

    verified = {}
    for r, folder in [(20, "round_020/"), (30, "round_030/"), (40, "")]:
        for c, arch in enumerate(POLICY["training"]["architectures"]):
            key = f"checkpoints/{folder}client_{c}.pt"
            job.verify(out/key, artifacts[key])
            state = torch.load(out/key, map_location="cpu", weights_only=True)
            with torch.device("meta"):
                model = model_factory(arch)(num_classes=10)
            model.load_state_dict(state, strict=True, assign=True)
            require(all(t.dtype == torch.float32 and torch.isfinite(t).all().item()
                        for t in state.values() if t.is_floating_point()), "invalid checkpoint")
            verified[key] = dict(round=r, client=c, arch=arch, sha256=artifacts[key],
                                 strict=True, finite=True, fp32=True)
            del model, state
    return verified


def train(root, roots, lock, started):
    from experiments.tf_saci.cr_btd_train import prepare
    from experiments.tf_saci.ssa_mixstyle_data import extract
    from scripts.openi_tf_saci_phase2b_entry import extract_bias, BIAS_ARCHIVE

    conf = POLICY["training"]
    env = environment()
    dev.verify(job.locate(roots, dev.DEV), POLICY["evaluation"]["dev_sha256"])
    inp, initial, cache = root/"training_input", root/"initialization", root/"sidecar"
    out = root/"results"/ARM
    extract(job.locate(roots, job.TRAIN_ARCHIVE), inp, conf["input_archive_sha256"], conf["train_manifest_sha256"])
    job.unpack_sidecar(job.locate(roots, job.INIT_ARCHIVE), initial,
                       ["manifest.json", *(f"client_{i}.pt" for i in range(4))],
                       conf["initialization_archive_sha256"])
    extract_bias(job.locate(roots, BIAS_ARCHIVE), cache, conf["bias_archive_sha256"])
    exp = prepare(inp, cache, initial, out, "cuda")
    record = dict(name=PREFIX, arm=ARM, training_seed=1, partition_seed=0, training=conf,
                  environment=env, source_lock_sha256=lock, protocol_lf_sha256=lf(SPEC),
                  scientific_evidence=False, start_unix=time.time())
    job.write(out/"RUN_STARTED.json", record)
    print("[cr-btd] verified inputs, Seed 1 and V100S; M2 PoE + Q4 half", flush=True)
    tick = time.monotonic()
    exp.run()
    rec = job.finish(out, dict(record, training_seconds=time.monotonic()-tick,
                               elapsed_before_pack_seconds=time.monotonic()-started))
    rec.update(exp.extra_receipt())
    with (out/"metrics.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    require([int(m["round"]) for m in rows] == list(range(N))
            and all(math.isfinite(float(m[k])) for m in rows for k in ("local_loss","col_loss")), "metrics")
    artifacts = rec["artifacts_sha256"]
    rec["checkpoints"] = validate_models(out, artifacts)
    rec["endpoints"] = {f"client_{c}.pt": artifacts[f"checkpoints/client_{c}.pt"] for c in range(4)}
    rec["pairing"] = {k:artifacts[k] for k in POLICY["pairing"]}
    rec["paired"] = rec["pairing"] == POLICY["pairing"]
    job.write(out/"TRAINING_COMPLETE.json", rec)
    return rec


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
    outputs = dev.predict(CheckpointRoot({ARM:out/"checkpoints"}), views, pins, "formal", dest)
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
    (root/"recovery_upload_returned").touch(exist_ok=False)
    require(receipt["paired"], "Phase 3A pairing drift")
    print("[cr-btd] Recovery upload call returned; starting isolated Dev",flush=True)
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
    print("[cr-btd] predictions pending CPU verification", flush=True)


def main():
    started = time.monotonic()
    lock = authorize()
    def deadline(*_):
        raise TimeoutError("CR-BTD task deadline")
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
        signal.alarm(max(1, int(18600 - (time.monotonic()-started))))
        with log.open("x",encoding="utf8",buffering=1) as f, redirect_stdout(job.Tee(sys.stdout,f)), \
                redirect_stderr(job.Tee(sys.stderr,f)):
            receipt = train(root,roots,lock,started)
        signal.alarm(max(1, int(21000 - (time.monotonic()-started))))
        stage = "recovery_or_inference"
        publish_then_infer(ctx,root,roots,receipt,log,started)
    except Exception as error:
        signal.alarm(max(1, int(21540 - (time.monotonic()-started))))
        hold = root/f"{PREFIX}_HOLD.json"
        dev.write(hold,dict(status="TECHNICAL_HOLD", scientific_evidence=False, stage=stage,
                            error=type(error).__name__))
        files = [hold, log]
        if stage == "recovery_or_inference" and not (root/"recovery_upload_returned").exists():
            if (root/f"{PREFIX}_STATUS.json").exists():
                files.extend([root/f"{PREFIX}_STATUS.json", root/f"{PREFIX}_recovery_outputs.tar.gz"])
            else:
                files.append(job.package_recovery_outputs(root/"results", root/"no_configs", root/f"{PREFIX}_partial.tar.gz"))
        if stage == "train" and (root/"results").exists():
            files.append(job.package_recovery_outputs(root/"results", root/"no_configs",
                                                       root/f"{PREFIX}_partial.tar.gz"))
        job.upload(ctx, files)
        raise


if __name__ == "__main__":
    main()
