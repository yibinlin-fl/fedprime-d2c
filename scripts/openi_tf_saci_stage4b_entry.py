"""Launch one approved Stage 4B arm and publish recovery independently of evaluation."""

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

from scripts.openi_cle_v2_cross_scenario_entry import upload
from scripts.openi_cle_v2_factorial_entry import candidate_roots, prepare_c2net
from scripts.openi_cle_v2_moderate_entry import package_recovery_outputs, require_upload_context
from scripts.openi_tf_saci_pilot_entry import Tee


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("static_prop", "mean_match"), required=True)
    parser.add_argument("--confirm_full", choices=("true", "false"), default="false")
    parser.add_argument("--input_sha256", required=True)
    parser.add_argument("--manifest_sha256", required=True)
    parser.add_argument("--freeze_sha256", required=True)
    parser.add_argument("--data_source", default="")
    parser.add_argument("--skip_install", choices=("true", "false"), default="false")
    args = parser.parse_args()
    if args.confirm_full != "true":
        parser.error("Full training requires confirm_full=true")

    context = prepare_c2net()
    require_upload_context(context)
    if args.skip_install != "true":
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True)

    from experiments.tf_saci.gate0 import read_json, write_json
    from experiments.tf_saci.ssa_mixstyle_data import ARCHIVE, extract
    from experiments.tf_saci.stage4b_policy import FREEZE, freeze, text_hash
    from experiments.tf_saci.stage4b_train import TRACES, train

    freeze()
    if args.freeze_sha256.lower() != text_hash(FREEZE):
        raise ValueError("Stage 4B freeze digest differs from launch card")
    prefix = f"tf_saci_stage4b_{args.arm}"
    root = ROOT / "local_runs" / prefix
    root.mkdir(parents=True, exist_ok=False)
    training, results = root / "training_input", root / "results"
    run = results / args.arm
    log, status = (root / f"{prefix}_{suffix}" for suffix in ("TRAIN.log", "STATUS.json"))

    def milestone(output, name):
        snapshot = root / f"{prefix}_{name}_weights.tar.gz"
        with tarfile.open(snapshot, "x:gz", compresslevel=2) as archive:
            archive.add(output / "checkpoints" / name, arcname="checkpoints")
            for filename in ("RUN_STARTED.json", "config.resolved.json", "metrics.csv", *TRACES.values()):
                archive.add(output / filename, arcname=filename)
        upload(context, [snapshot])

    with log.open("x", encoding="utf-8", buffering=1) as handle:
        with redirect_stdout(Tee(sys.stdout, handle)), redirect_stderr(Tee(sys.stderr, handle)):
            try:
                matches = {p.resolve() for location in candidate_roots(args, context)
                           for p in (location.rglob(ARCHIVE) if location.is_dir() else [location])
                           if p.is_file() and p.name == ARCHIVE}
                if len(matches) != 1:
                    raise ValueError(f"Expected exactly one {ARCHIVE} training input, found {len(matches)}")
                extract(matches.pop(), training, args.input_sha256, args.manifest_sha256)
                train(training, run, args.arm, "full", "cuda", confirm_full=True, milestone=milestone)
            except Exception as exc:
                traceback.print_exc()
                write_json(status, {"arm": args.arm, "status": "training_incomplete",
                                    "scientific_evidence": False, "error_type": type(exc).__name__})
                artifacts = [log, status]
                if run.is_dir():
                    partial = root / f"{prefix}_partial_outputs.tar.gz"
                    package_recovery_outputs(results, root / "no_configs", partial)
                    artifacts.append(partial)
                upload(context, artifacts)
                raise
    final = root / f"{prefix}_recovery_outputs.tar.gz"
    package_recovery_outputs(results, root / "no_configs", final)
    write_json(status, read_json(run / "TRAINING_COMPLETE.json"))
    upload(context, [final, log, status])


if __name__ == "__main__":
    main()
