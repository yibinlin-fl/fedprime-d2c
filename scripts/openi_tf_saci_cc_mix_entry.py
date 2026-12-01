"""OpenI one-arm CC-Mix launcher. Evaluation runs separately on internal Dev."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.openi_cle_v2_factorial_entry import candidate_roots, prepare_c2net
from scripts.openi_cle_v2_cross_scenario_entry import upload
from scripts.openi_cle_v2_moderate_entry import package_recovery_outputs, require_upload_context
from scripts.openi_tf_saci_pilot_entry import Tee


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("mixstyle_vanilla", "cc_mix"), required=True)
    parser.add_argument("--confirm_full", choices=("true", "false"), default="false")
    parser.add_argument("--input_sha256", required=True)
    parser.add_argument("--manifest_sha256", required=True)
    parser.add_argument("--data_source", default="")
    parser.add_argument("--skip_install", choices=("true", "false"), default="false")
    args = parser.parse_args()
    if args.confirm_full != "true":
        parser.error("Full training requires confirm_full=true")

    context = prepare_c2net()
    require_upload_context(context)
    if args.skip_install != "true":
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True)

    from experiments.tf_saci.cc_mix_data import ARCHIVE, extract_training
    from experiments.tf_saci.cc_mix_train import train
    from experiments.tf_saci.gate0 import read_json, write_json

    matches = {p.resolve() for root in candidate_roots(args, context)
               for p in (root.rglob(ARCHIVE) if root.is_dir() else [root]) if p.is_file() and p.name == ARCHIVE}
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {ARCHIVE} training input, found {len(matches)}")
    source = matches.pop()
    prefix = f"tf_saci_stage2_{args.arm}"
    stage = ROOT / "local_runs" / prefix
    stage.mkdir(parents=True, exist_ok=False)
    target = stage / "training_input"
    result = stage / "results"
    log = stage / f"{prefix}_TRAIN.log"
    status = stage / f"{prefix}_STATUS.json"
    run = result / args.arm

    def milestone(output, name):
        snapshot = stage / f"{prefix}_{name}_weights.tar.gz"
        with tarfile.open(snapshot, "w:gz", compresslevel=2) as archive:
            archive.add(output / "checkpoints" / name, arcname="checkpoints")
            for filename in ("RUN_STARTED.json", "config.resolved.json", "metrics.csv",
                             "local_batch_trace.jsonl", "cc_mix_trace.jsonl"):
                archive.add(output / filename, arcname=filename)
        upload(context, [snapshot])

    with log.open("x", encoding="utf-8", buffering=1) as handle:
        with redirect_stdout(Tee(sys.stdout, handle)), redirect_stderr(Tee(sys.stderr, handle)):
            try:
                extract_training(source, target, args.input_sha256, args.manifest_sha256)
                train(target, run, args.arm, "full", "cuda", confirm_full=True, milestone=milestone)
            except Exception as exc:
                traceback.print_exc()
                write_json(status, {"arm": args.arm, "status": "training_incomplete",
                                    "scientific_evidence": False, "error_type": type(exc).__name__})
                artifacts = [log, status]
                if run.is_dir():
                    partial = stage / f"{prefix}_partial_outputs.tar.gz"
                    package_recovery_outputs(result, stage / "no_configs", partial)
                    artifacts.append(partial)
                upload(context, artifacts)
                raise
    final = stage / f"{prefix}_recovery_outputs.tar.gz"
    package_recovery_outputs(result, stage / "no_configs", final)
    write_json(status, read_json(run / "TRAINING_COMPLETE.json"))
    upload(context, [final, log, status])


if __name__ == "__main__":
    main()
