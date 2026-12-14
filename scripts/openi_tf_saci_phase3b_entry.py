"""Future author-submitted B3-Graph job. No launch while CPU-only."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import multiprocessing
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.openi_tf_saci_phase3a_entry import (
    INIT_ARCHIVE, TRAIN_ARCHIVE, Tee, check_sources, environment, finish, locate,
    package_recovery_outputs, prepare_c2net, require_upload_context, sha, unpack_sidecar, upload, write,
)
from scripts.openi_phase3a_dev import DEV, package, predict, prepare_views, verify
from experiments.tf_saci.cross_client_phase3b import ARM, POLICY, PROTO, lf

PREFIX = "tf_saci_phase3b_b3_graph_s1"
BIAS = "phase3b_b3_graph_bias.tar.gz"
LOCK = PROTO.with_name("PHASE3B_SOURCE_LOCK.json")


def check_lock(expected):
    if lf(LOCK) != expected:
        raise ValueError("Wrong Phase 3B lock")
    lock = json.loads(LOCK.read_bytes())
    check_sources(lock, ROOT)
    return lock


def check_env(env):
    if not env.get("gpu_uuid") or {k:v for k,v in env.items() if k!="gpu_uuid"} != POLICY["environment_except_uuid"]:
        raise ValueError("Phase 3A environment differs")


def train(root, roots, runtime, lock_sha, bias_sha, started):
    from experiments.tf_saci.ssa_mixstyle_data import extract
    from experiments.tf_saci.cross_client_phase3b_train import MEMBERS, prepare

    conf = POLICY["frozen"]
    inp, initial, cache = (root/key for key in ("training_input","initialization","bias"))
    extract(locate(roots,TRAIN_ARCHIVE),inp,conf["input_archive_sha256"],conf["train_manifest_sha256"])
    unpack_sidecar(locate(roots,INIT_ARCHIVE),initial,
                   ["manifest.json",*(f"client_{c}.pt" for c in range(4))],conf["initialization_archive_sha256"])
    from scripts.openi_cle_shortcut_alignment_phase_a0_entry import safe_extract
    archive = locate(roots,BIAS)
    verify(archive,bias_sha)
    safe_extract(archive,cache)
    if sorted(p.relative_to(cache).as_posix() for p in cache.rglob("*") if p.is_file()) != sorted(MEMBERS):
        raise ValueError("B3 inventory")
    out = root/"results"/ARM
    exp = prepare(inp,cache,initial,out,"cuda")
    record = dict(arm=ARM, name=PREFIX, training_seed=1, partition_seed=0,
                  input_sha256=conf["input_archive_sha256"], initialization_sha256=conf["initialization_archive_sha256"],
                  bias_archive_sha256=bias_sha, source_lock_sha256=lock_sha, environment=runtime,
                  start_unix=time.time(), loaded_bias_sha256=exp.isolated_training.receipt["caches"])
    write(out/"RUN_STARTED.json", record)
    print("[phase3b] B3-Graph Seed 1 training inputs verified",flush=True)
    exp.run()
    return finish(out, dict(record,elapsed_before_pack_seconds=time.monotonic()-started))


def check_training(receipt):
    pins = receipt["artifacts_sha256"]
    for name, expected in POLICY["training_pairing"].items():
        if pins[name] != expected:
            raise ValueError("Unpaired Phase 3A stream: "+name)
    if receipt["rounds"]!=40 or receipt["elapsed_before_pack_seconds"] >= 21600:
        raise ValueError("Wrong rounds or training duration")
    return {f"client_{c}.pt":pins[f"checkpoints/client_{c}.pt"] for c in range(4)}


def infer(root, roots, receipt, terminal, bundle):
    env = environment(POLICY["resources"])
    check_env(env)
    if env != receipt["environment"]:
        raise ValueError("GPU changed inside task")
    ev = POLICY["evaluation"]
    pins = dict(dev_sha256=ev["dev_sha256"], dev_manifest_sha256=ev["manifest_sha256"],
                formal={"models":{ARM:{"endpoints":terminal}}})
    views = prepare_views(roots,root/"evaluation",pins)
    if {k: len(v.labels) for k,v in views.items()} != dict(zip(
            ("clean","corrupted","grid"),ev["model_views"],strict=True)):
        raise ValueError("Incomplete evaluation support")
    dest = root/"predictions"
    dest.mkdir()
    # predict expects <work>/<arm>/client_c.pt. Point directly at the terminal directory.
    work = {ARM:root/"results"/ARM/"checkpoints"}
    outputs = predict(CheckpointRoot(work), views, pins, "formal", dest)
    if set(outputs[ARM]) != {f"client_{c}.npz" for c in range(4)}:
        raise ValueError("Incomplete client predictions")
    package(dest,bundle,dict(outputs=outputs,environment=env,dev_manifest_sha256=ev["manifest_sha256"],
            model_pins=pins["formal"]["models"],batch_size=64,round=40,fp32_tf32_disabled=True,
            deterministic=True,source_lock_sha256=receipt["source_lock_sha256"],
            training_complete_sha256=sha(root/"results"/ARM/"TRAINING_COMPLETE.json")))


class CheckpointRoot:
    def __init__(self, paths):
        self.paths = paths

    def __truediv__(self, arm):
        return self.paths[arm]


def isolated_infer(root, roots, receipt, terminal, bundle):
    # Start after training to match the Phase 3A Dev process without changing training CUDA settings.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    process = multiprocessing.get_context("spawn").Process(
        target=infer, args=(root, roots, receipt, terminal, bundle))
    process.start()
    try:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError("Dev process failed")
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)


def run(root, ctx, lock_sha, started):
    lock = check_lock(lock_sha)
    env = environment(POLICY["resources"])
    check_env(env)
    roots = [Path(ctx.dataset_path)]
    run_dir = root/"results"/ARM
    recovery, status, log, bundle = (root/f"{PREFIX}_{name}" for name in
        ("recovery_outputs.tar.gz","STATUS.json","TRAIN.log","predictions.tar.gz"))
    phase = "mounts"
    try:
        with log.open("x",encoding="utf8",buffering=1) as stream:
            with redirect_stdout(Tee(sys.stdout,stream)), redirect_stderr(Tee(sys.stderr,stream)):
                try:
                    verify(locate(roots,DEV), POLICY["evaluation"]["dev_sha256"])
                    phase = "training"
                    rec = train(root,roots,env,lock_sha,lock["bias_sha256"],started)
                    write(run_dir/"TRAINING_COMPLETE.json",rec)
                    package_recovery_outputs(root/"results",root/"no_configs",recovery)
                    write(status,dict(rec,recovery_sha256=sha(recovery)))
                    upload(ctx,[recovery,status,log])
                    phase = "pairing"
                    terminal = check_training(rec)
                    phase = "inference"
                    isolated_infer(root,roots,rec,terminal,bundle)
                    print("[phase3b] predictions pending CPU verification",flush=True)
                except Exception:
                    traceback.print_exc()
                    raise
        evidence = root/f"{PREFIX}_INFER.json"
        write(evidence,dict(status="pending_cpu",log_sha256=sha(log),predictions_sha256=sha(bundle),
                            training_status_sha256=sha(status),elapsed=time.monotonic()-started))
        upload(ctx,[log,bundle,evidence])
    except Exception as exc:
        failed = root/f"{PREFIX}_HOLD.json"
        write(failed,dict(phase=phase,error=type(exc).__name__,status="TECHNICAL_HOLD"))
        artifacts = [failed,log]
        if not recovery.exists() and run_dir.exists():
            partial = root/f"{PREFIX}_partial_outputs.tar.gz"
            package_recovery_outputs(root/"results",root/"no_configs",partial)
            artifacts.append(partial)
        upload(ctx,artifacts)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_lock_sha256",required=True)
    parser.add_argument("--confirm_full",required=True)
    args = parser.parse_args()
    if os.name!="posix" or args.confirm_full!="true" or not check_lock(args.source_lock_sha256)["launch_authorized"]:
        parser.error("CPU-only review. No authorized Phase 3B GPU job")
    def deadline(*_):
        raise TimeoutError("Phase 3B six-hour boundary")
    started = time.monotonic()
    signal.signal(signal.SIGALRM,deadline)
    signal.alarm(21000)
    ctx=prepare_c2net()
    require_upload_context(ctx)
    root=ROOT/"local_runs"/PREFIX
    root.mkdir(parents=True,exist_ok=False)
    run(root,ctx,args.source_lock_sha256,started)


if __name__=="__main__":
    main()
