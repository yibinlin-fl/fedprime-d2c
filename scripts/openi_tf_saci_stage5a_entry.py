"""Run one separately authorized Stage 5A arm and return training-only assets."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import shutil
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


ARMS = ("erm", "pew_ber", "naive", "static_prop")
INIT_ARCHIVE = "tf_saci_stage5a_seed1_initialization.tar.gz"
PEW_ARCHIVE = "tf_saci_stage5a_a1_frozen_learned_pew.tar.gz"


def locate(roots, name):
    matches = {path.resolve() for root in roots
               for path in (root.rglob(name) if root.is_dir() else [root])
               if path.is_file() and path.name == name}
    if len(matches) != 1:
        raise ValueError(f"Expected one mounted {name}, found {len(matches)}")
    return matches.pop()


def unpack_sidecar(path, target, names, expected_sha):
    from experiments.tf_saci.gate0 import verify

    verify(path, expected_sha)
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        if sorted(m.name for m in members) != sorted(names) or not all(m.isfile() for m in members):
            raise ValueError(f"Invalid sidecar layout for {path.name}")
        target.mkdir(parents=True, exist_ok=False)
        for member in members:
            with archive.extractfile(member) as src, (target / member.name).open("xb") as dst:
                shutil.copyfileobj(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--confirm_full", choices=("true", "false"), default="false")
    parser.add_argument("--input_sha256", required=True)
    parser.add_argument("--manifest_sha256", required=True)
    parser.add_argument("--initialization_sha256", required=True)
    parser.add_argument("--pew_sha256", default="")
    parser.add_argument("--lock_sha256", required=True)
    parser.set_defaults(data_source="")
    parser.add_argument("--skip_install", choices=("true", "false"), default="false")
    args = parser.parse_args()
    if args.confirm_full != "true":
        parser.error("Explicit author approval and confirm_full=true are required after final review")
    if bool(args.pew_sha256) != (args.arm == "pew_ber"):
        parser.error("pew_sha256 must be provided exactly for pew_ber")

    context = prepare_c2net()
    require_upload_context(context)
    if args.skip_install != "true":
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True)

    from experiments.tf_saci.gate0 import read_json, write_json
    from experiments.tf_saci.ssa_mixstyle_data import ARCHIVE, extract
    from experiments.tf_saci.stage4b_policy import text_hash
    from experiments.tf_saci.stage5a_train import LOCK, sources, train

    lock = read_json(LOCK)
    if (args.lock_sha256.lower() != text_hash(LOCK) or sources() != lock["sources"]
            or args.initialization_sha256.lower() != lock["sidecar_sha256"][INIT_ARCHIVE]
            or args.pew_sha256 and args.pew_sha256.lower() != lock["sidecar_sha256"][PEW_ARCHIVE]):
        raise ValueError("Source, lock or sidecar SHA-256 differs from the launch card")

    prefix = f"tf_saci_stage5a_seed1_{args.arm}"
    root = ROOT / "local_runs" / prefix
    root.mkdir(parents=True, exist_ok=False)
    training, results = root / "training_input", root / "results"
    initial, run = root / "initialization", results / args.arm
    pew = root / "frozen_pew" if args.arm == "pew_ber" else None
    log, status = (root / f"{prefix}_{suffix}" for suffix in ("TRAIN.log", "STATUS.json"))

    def milestone(output, name):
        snapshot = root / f"{prefix}_{name}_weights.tar.gz"
        with tarfile.open(snapshot, "x:gz", compresslevel=2) as archive:
            archive.add(output / "checkpoints" / name, arcname="checkpoints")
            for filename in ("RUN_STARTED.json", "config.resolved.json", "metrics.csv", "local_batch_trace.jsonl",
                             "exposure_trace.jsonl", "public_trace.jsonl"):
                archive.add(output / filename, arcname=filename)
        upload(context, [snapshot])

    with log.open("x", encoding="utf-8", buffering=1) as handle:
        with redirect_stdout(Tee(sys.stdout, handle)), redirect_stderr(Tee(sys.stderr, handle)):
            try:
                roots = candidate_roots(args, context)
                extract(locate(roots, ARCHIVE), training, args.input_sha256, args.manifest_sha256)
                unpack_sidecar(locate(roots, INIT_ARCHIVE), initial,
                               ["manifest.json", *(f"client_{c}.pt" for c in range(4))], args.initialization_sha256)
                if pew is not None:
                    unpack_sidecar(locate(roots, PEW_ARCHIVE), pew,
                                   ["manifest.json", *(f"client_{c}.npz" for c in range(4))], args.pew_sha256)
                print("[stage5a] verified training archive, initialization sidecar and source fingerprints", flush=True)
                train(training, run, args.arm, initial, pew, mode="full", device="cuda",
                      confirm_full=True, milestone=milestone)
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
