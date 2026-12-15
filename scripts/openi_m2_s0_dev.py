"""Single OpenI inference job for historical Seed 0 endpoints. No training path."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import openi_phase3a_dev as cloud

PINS = ROOT / "experiments/tf_saci/m2_s0_dev_inputs.json"
PREFIX = "cle_m2_s0_dev"
MODE = "screen_s0"


def fingerprint():
    digest = hashlib.sha256()
    for path in (Path(__file__), PINS, cloud.PROTO, cloud.LOCK, cloud.PINS, Path(cloud.__file__)):
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def contract(expected):
    if fingerprint() != expected:
        raise ValueError("Evaluation code or inputs changed")
    pins = json.loads(PINS.read_bytes())
    old = cloud.contract("formal", "exports", pins["phase3a_sha256"])
    if (pins["manifest"] != old["dev_manifest_sha256"] or
            pins["dev"]["sha256"] != old["dev_sha256"] or
            pins["models"]["m2"]["endpoints"] != old["bridge"]["models"]["m2"]["endpoints"]):
        raise ValueError("Seed 0 bridge or Dev mismatch")
    return pins


def selected_models(root, pins):
    # Each arm may use its original recovery OR the four identical terminal members.
    selected = {}
    for arm in pins["arm_order"]:
        spec = pins["models"][arm]
        matches = [(path, src) for src in (spec["recovery"], spec["compact"])
                   for path in root.rglob(src["file"]) if path.is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected a single archive for {arm}, found {len(matches)}")
        path, src = matches[0]
        if path.stat().st_size != src["bytes"]:
            raise ValueError(f"Wrong length for {arm}")
        selected[spec["prefix"]] = dict(src, endpoints=spec["endpoints"])
    return selected


def check_order(views, pins):
    order = {k: hashlib.sha256(v.row_to_source_cell.astype("<i8").tobytes()).hexdigest()
             for k, v in views.items()}
    if pins["row_order"] != order:
        raise ValueError("Dev row permutation changed")
    return order


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=[MODE], required=True)
    parser.add_argument("--code_sha256", required=True)
    return parser.parse_args(argv)


def main():
    args = parse()
    if os.name != "posix":
        raise RuntimeError("OpenI Linux only")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    ctx = cloud.prepare_c2net()
    cloud.require_upload_context(ctx)
    if not getattr(ctx, "dataset_path", None):
        raise RuntimeError("Missing c2net dataset path")
    root = Path(ctx.dataset_path)
    work = ROOT / "local_runs" / PREFIX
    dest = work / "predictions"
    dest.mkdir(parents=True, exist_ok=False)
    log, status, bundle = [work / f"{PREFIX}_{suffix}" for suffix in
                           ("INFER.log", "STATUS.json", "predictions.tar.gz")]
    if any((Path(ctx.output_path) / p.name).exists() for p in (log, status, bundle)):
        raise FileExistsError("Output already exists")
    start = monotonic()
    try:
        with log.open("x", encoding="utf8", buffering=1) as handle, \
                redirect_stdout(cloud.Tee(sys.stdout, handle)), redirect_stderr(cloud.Tee(sys.stderr, handle)):
            try:
                pins = contract(args.code_sha256)
                models = selected_models(root, pins)
                mapping = {MODE: {"models": models}}
                cloud.terminal_files([root], mapping, MODE, "exports", work)
                dev = cloud.locate([root], pins["dev"]["file"])
                if dev.stat().st_size != pins["dev"]["bytes"]:
                    raise ValueError("Incorrect Dev length")
                views = cloud.prepare_views([root], work, dict(
                    dev_sha256=pins["dev"]["sha256"], dev_manifest_sha256=pins["manifest"]))
                order = check_order(views, pins)
                env = cloud.environment(json.loads(cloud.PROTO.read_bytes())["resources"])
                print("[s0] verified V100S, Dev order and 8 terminal hashes", flush=True)
                outputs = cloud.predict(work, views, mapping, MODE, dest)
                receipt = dict(mode=MODE, code_sha256=args.code_sha256, models=models, outputs=outputs,
                               dev=pins["dev"], manifest=pins["manifest"], source_ids=pins["source_ids"],
                               row_order=order, environment=env, batch=64, fp32=True, tf32=False,
                               deterministic=True, training_seed=0, round=40, train=False,
                               seconds_before_pack=monotonic()-start)
                cloud.package(dest, bundle, receipt)
                print("[s0] predictions complete; CPU acceptance pending", flush=True)
            except Exception:
                traceback.print_exc()
                raise
    except Exception as exc:
        cloud.write(status, dict(status="inference_failed", scientific_evidence=False,
                                 error=type(exc).__name__, log_sha256=cloud.sha(log)))
        cloud.upload(ctx, [status, log])
        raise
    cloud.write(status, dict(status="predictions_pending_cpu", scientific_evidence=False,
                             code_sha256=args.code_sha256, log_sha256=cloud.sha(log),
                             predictions_sha256=cloud.sha(bundle)))
    cloud.upload(ctx, [bundle, status, log])


if __name__ == "__main__":
    main()
