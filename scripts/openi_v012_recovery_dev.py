"""One OpenI task, two V0.12 recovery exports, round 40 only. No training."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import tarfile
from time import monotonic
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import openi_phase3a_dev as dev
from scripts.openi_external_s1 import check_order, environment
from scripts.openi_v012_next_s1 import SPEC, lf, require, verify_sources

PINS = SPEC.with_name("v012_recovery_dev.json")
ARMS = ("ccrd_g0_s1", "jtt5_s1")
MODE = "recover_s1"
PREFIX = "cle_v012_recovery_dev"


def fingerprint():
    return hashlib.sha256((lf(Path(__file__)) + lf(PINS)).encode("ascii")).hexdigest()


def contract(key):
    require(key == fingerprint(), "wrong recovery code_sha256")
    pins = json.loads(PINS.read_bytes())
    require(pins["mode"] == MODE and tuple(pins["models"]) == ARMS
            and lf(SPEC) == pins["protocol_lf_sha256"], "wrong recovery scope")
    policies = {}
    for arm, model in pins["models"].items():
        _, p = verify_sources(arm, model["source_lock_sha256"])
        require(p["status"] == "FROZEN" and p["training"]["training_seed"] == 1
                and model["file"] == f"cle_{arm}_recovery_outputs.tar.gz"
                and set(model["endpoints"]) == {f"client_{c}.pt" for c in range(4)}, "wrong arm")
        policies[arm] = p
    a, b = (policies[k] for k in ARMS)
    ev = a["evaluation"]
    require(all(a[k] == b[k] for k in ("environment_except_uuid", "resources"))
            and all(ev[k] == b["evaluation"][k] for k in
                    ("manifest_sha256", "dev_sha256", "row_order", "model_views", "total"))
            and ev["dev_sha256"] == pins["dev_sha256"] and ev["total"] == 124000,
            "incompatible evaluation")
    return pins, a


def recover(roots, work, models):
    for arm, model in models.items():
        path = dev.locate(roots, model["file"])
        require(path.stat().st_size == model["bytes"], f"{arm} recovery size")
    # Reuse the frozen reader: entire archive SHA first, then just four pinned files.
    dev.terminal_files(roots, {MODE: {"models": models}}, MODE, "exports", work)
    for arm, model in models.items():
        target = f"outputs/{arm}/TRAINING_COMPLETE.json"
        with tarfile.open(dev.locate(roots, model["file"]), "r|gz") as archive:
            found = False
            for member in archive:
                if member.name == target:
                    require(not found and member.isfile() and 0 < member.size < 1 << 20, target)
                    data = archive.extractfile(member).read()
                    require(hashlib.sha256(data).hexdigest() == model["training_complete_sha256"],
                            f"{arm} training digest")
                    rec = json.loads(data)
                    require(rec["arm"] == arm and rec["paired"] and rec["rounds"] == 40
                            and rec["endpoints"] == model["endpoints"]
                            and rec["source_lock_sha256"] == model["source_lock_sha256"],
                            f"{arm} training receipt")
                    found = True
            require(found, f"missing {target}")
        print(f"[recovery] {arm} archive, training receipt and four R40 hashes verified", flush=True)


def evaluate(roots, work, bundle, key):
    pins, p = contract(key)
    # The replacement allocation may have a different GPU UUID. All other pins are unchanged.
    import torch
    print(f"[recovery] CUDA available={torch.cuda.is_available()} count={torch.cuda.device_count()}", flush=True)
    env = environment(p)
    recover(roots, work, pins["models"])
    ev = p["evaluation"]
    require(dev.locate(roots, dev.DEV).stat().st_size == pins["dev_bytes"], "Dev size")
    views = dev.prepare_views(roots, work, dict(dev_sha256=pins["dev_sha256"],
                                              dev_manifest_sha256=ev["manifest_sha256"]))
    order = check_order(views, ev)
    counts = [len(views[k].labels) for k in ("clean", "corrupted", "grid")]
    require(counts == ev["model_views"] and sum(counts)*4 == ev["total"], "Dev coverage")
    print("[recovery] verified V100S, Dev and order; inference only", flush=True)
    dest = work / "predictions"
    dest.mkdir()
    start = monotonic()
    outputs = dev.predict(work, views, {MODE: {"models": pins["models"]}}, MODE, dest)
    require(set(outputs) == set(ARMS) and all(set(files) == {f"client_{c}.npz" for c in range(4)}
                                              for files in outputs.values()), "prediction inventory")
    receipt = dict(mode=MODE, code_sha256=key, train=False, training_seed=1, round=40,
                   training_commit=pins["training_commit"], protocol_lf_sha256=pins["protocol_lf_sha256"],
                   dev_sha256=pins["dev_sha256"], dev_manifest_sha256=ev["manifest_sha256"],
                   model_pins=pins["models"], environment=env, row_order=order, model_views=counts,
                   batch_size=64, fp32_tf32_disabled=True, deterministic=True, outputs=outputs,
                   inference_seconds=monotonic()-start)
    dev.package(dest, bundle, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=[MODE], required=True)
    parser.add_argument("--code_sha256", required=True)
    args = parser.parse_args()
    if os.name != "posix":
        parser.error("OpenI Linux only")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    started = monotonic()

    def deadline(*_):
        raise TimeoutError("Recovery Dev deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(3000)
    ctx = dev.prepare_c2net()
    dev.require_upload_context(ctx)
    from c2net.context import upload_output
    require(callable(upload_output) and getattr(ctx, "dataset_path", None), "c2net unavailable")
    require(not any(Path(ctx.output_path).glob(PREFIX + "_*")), "existing output")
    work = ROOT / "local_runs" / PREFIX
    work.mkdir(parents=True, exist_ok=False)
    log, status, bundle = (work / f"{PREFIX}_{s}" for s in ("INFER.log", "STATUS.json", "predictions.tar.gz"))
    try:
        with log.open("x", encoding="utf8", buffering=1) as f, redirect_stdout(dev.Tee(sys.stdout, f)), \
                redirect_stderr(dev.Tee(sys.stderr, f)):
            try:
                evaluate([Path(ctx.dataset_path)], work, bundle, args.code_sha256)
            except Exception:
                traceback.print_exc()
                raise
    except Exception as exc:
        signal.alarm(240)
        dev.write(status, dict(status="TECHNICAL_HOLD", scientific_evidence=False, error=type(exc).__name__,
                               mode=MODE, code_sha256=args.code_sha256, log_sha256=dev.sha(log)))
        dev.upload(ctx, [status, log])
        raise
    signal.alarm(300)
    dev.write(status, dict(status="predictions_pending_cpu", scientific_evidence=False,
                           mode=MODE, code_sha256=args.code_sha256, log_sha256=dev.sha(log),
                           predictions_sha256=dev.sha(bundle), before_upload=monotonic()-started))
    dev.upload(ctx, [bundle, status, log])
    print("[recovery] upload call returned; 8 models pending CPU verification", flush=True)


if __name__ == "__main__":
    main()
