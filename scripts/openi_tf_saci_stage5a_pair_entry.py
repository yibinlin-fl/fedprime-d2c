"""Run the two Stage 5A arms assigned to one OpenI account in sequence."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SINGLE_ARM_ENTRY = ROOT / "scripts" / "openi_tf_saci_stage5a_entry.py"
PAIRS = {
    "suying": ("erm", "naive"),
    "chujiu": ("pew_ber", "static_prop"),
}
COMMON_ARGS = ("confirm_full", "input_sha256", "manifest_sha256", "initialization_sha256", "lock_sha256")


def run_pair(args):
    common = [value for name in COMMON_ARGS for value in (f"--{name}", getattr(args, name))]
    for index, arm in enumerate(PAIRS[args.pair]):
        # A separate interpreter retains the frozen arm's RNG and upload lifecycle.
        skip_install = args.skip_install if index == 0 else "true"
        command = [sys.executable, "-u", str(SINGLE_ARM_ENTRY), "--arm", arm,
                   "--skip_install", skip_install, *common]
        if arm == "pew_ber":
            command.extend(("--pew_sha256", args.pew_sha256))
        print(f"[stage5a pair] {args.pair}: starting {arm} ({index + 1}/2)", flush=True)
        # The frozen child publishes this arm's own recovery before returning.
        subprocess.run(command, cwd=ROOT, check=True)
        print(f"[stage5a pair] {args.pair}: {arm} entry exited successfully", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=PAIRS, required=True)
    parser.add_argument("--confirm_full", choices=("true", "false"), default="false")
    parser.add_argument("--input_sha256", required=True)
    parser.add_argument("--manifest_sha256", required=True)
    parser.add_argument("--initialization_sha256", required=True)
    parser.add_argument("--lock_sha256", required=True)
    parser.add_argument("--pew_sha256", default="")
    parser.add_argument("--skip_install", choices=("true", "false"), default="false")
    args = parser.parse_args()
    if args.confirm_full != "true":
        parser.error("Full training requires confirm_full=true")
    if bool(args.pew_sha256) != ("pew_ber" in PAIRS[args.pair]):
        parser.error("pew_sha256 must be provided exactly for the chujiu pair")
    run_pair(args)


if __name__ == "__main__":
    main()
