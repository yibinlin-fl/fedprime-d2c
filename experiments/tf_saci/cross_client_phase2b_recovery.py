"""Accept the Phase 2B pair before opening any evaluation data."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

from scripts.openi_tf_saci_phase2b_entry import BUDGET, PROTO, ROOT, sha, verify, write

from .stage5a_dev_inference import model_factory
from .stage5a_train import make_config, state_digest


PAIR_FILES = ("LOADED_INITIALIZATION.json", "local_batch_trace.jsonl", "exposure_trace.jsonl",
              "public_trace.jsonl", "phase2a_private_backward.jsonl",
              *(f"audit_trace_c{client}.jsonl" for client in range(4)))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def accept_arm(folder, arm, pins, policy, initial, phase2a_caches, *, prefix=None, expected_config=None):
    import torch

    prefix = prefix or f"tf_saci_phase2b_{arm}_s0"
    archive_path = folder / arm / f"{prefix}_recovery_outputs.tar.gz"
    logger = folder / arm / f"{prefix}_TRAIN.log"
    status_path = folder / arm / f"{prefix}_STATUS.json"
    status = json.loads(status_path.read_bytes())
    require(status["status"] == "training_complete_dev_pending" and status["rounds"] == 40, f"{arm}: incomplete status")
    verify(archive_path, status["recovery_sha256"])
    compute = status["actual_compute"]
    require(compute["backbone_forwards"] == BUDGET and compute["private_exposure_by_client"] == [163840]*4
            and compute["private_backwards_by_client"] == [2560]*4, f"{arm}: actual budget")
    for field, expected in pins.items():
        require(status[field] == expected, f"{arm}: {field}")
    require(status["loaded_bias_sha256"] == phase2a_caches, f"{arm}: cache pins")
    env = status["environment"]
    require("V100S" in env["gpu_name"] and env["torch"] == policy["resources"]["expected_torch"]
            and env["torchvision"] == policy["resources"]["expected_torchvision"]
            and status["elapsed_before_pack_seconds"] <= 6*3600, f"{arm}: runtime contract")
    requested = status["artifacts_sha256"]
    paths = {f"checkpoints/{subdir}client_{c}.pt": c
             for subdir in ("round_020/", "round_030/", "") for c in range(4)}
    require({key for key in requested if key.startswith("checkpoints/")} == set(paths), f"{arm}: checkpoint list")
    payloads = {}
    audited = set()
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            key = member.name.removeprefix(f"outputs/{arm}/")
            if member.name == key or key not in {*requested, "TRAINING_COMPLETE.json"}:
                continue
            require(member.isfile() and key not in audited, f"{arm}: invalid archive member {key}")
            contents = archive.extractfile(member).read()
            if key in requested:
                require(hashlib.sha256(contents).hexdigest() == requested[key], f"{arm}: {key} digest")
            if key in paths:
                with torch.device("meta"):
                    model = model_factory(policy["frozen"]["architectures"][paths[key]])(num_classes=10)
                state = torch.load(io.BytesIO(contents), map_location="cpu", weights_only=True)
                require(all(not t.is_floating_point() or (t.dtype == torch.float32 and bool(torch.isfinite(t).all()))
                            for t in state.values()), f"{arm}: {key} contains invalid weights")
                model.load_state_dict(state, strict=True, assign=True)
                del model, state
            else:
                payloads[key] = contents
            audited.add(key)
    require(audited == {*requested, "TRAINING_COMPLETE.json"}, f"{arm}: recovery files missing")
    internal = json.loads(payloads["TRAINING_COMPLETE.json"])
    require(internal == {k: v for k, v in status.items() if k != "recovery_sha256"}, f"{arm}: status disagrees with recovery")
    require(json.loads(payloads["PHASE2B_ACTUAL_COMPUTE.json"]) == compute, f"{arm}: compute disagrees with status")
    require(json.loads(payloads["LOADED_INITIALIZATION.json"]) == initial, f"{arm}: post-load initial tensors")
    require("[heartbeat] round 039 local phase" in logger.read_text(encoding="utf-8"), f"{arm}: final-round log absent")
    actual_cfg = json.loads(payloads["config.resolved.json"])
    if expected_config is not None:
        expected_cfg = expected_config(actual_cfg, arm)
    else:
        # Canonicalize the launcher checkout path by finding its frozen training_input subtree.
        initial_actual = actual_cfg["checkpoints"]["load_dir"].replace("\\", "/")
        suffix = "/training_input/initial_states"
        require(initial_actual.endswith(suffix), f"{arm}: invalid resolved input root")
        prefix_root = PurePosixPath(initial_actual.removesuffix(suffix))
        cloud_train = prefix_root / "training_input"
        expected_cfg = make_config(cloud_train, prefix_root / "results" / arm, "erm", 0, cloud_train / "initial_states", None, "cuda")
        expected_cfg["stage5a"].update(arm=arm, local_objective="ssa_poe_cached")
    require(actual_cfg == expected_cfg, f"{arm}: resolved configuration differs from frozen constructor")
    for key in PAIR_FILES:
        require(key in requested, f"{arm}: missing pairing trace {key}")
    rounds = {(round_, client) for round_ in range(1, 41) for client in range(4)}
    for key, count in (("phase2a_private_backward.jsonl", 64), ("exposure_trace.jsonl", 4096)):
        data = [json.loads(row) for row in payloads[key].splitlines()]
        require(len(data) == 160 and {(x["round"], x["client"]) for x in data} == rounds
                and all((x["backwards"] == x["callbacks"] == count) if count == 64
                        else x["samples"] == count for x in data), f"{arm}: wrong actual per-round {key}")
    runtime_config = {**actual_cfg, "names": actual_cfg["models"]["names"]}
    return {"archive": str(archive_path), "archive_sha256": status["recovery_sha256"],
            "status_sha256": sha(status_path), "log_sha256": sha(logger), "runtime_config": runtime_config,
            "checkpoints_sha256": {str(r): {f"client_{c}.pt": requested[
                f"checkpoints/{f'round_{r:03d}/' if r < 40 else ''}client_{c}.pt"] for c in range(4)} for r in (20, 30, 40)},
            "runtime": status, "pairing_sha256": {key: requested[key] for key in PAIR_FILES}}


def accept(workspace, downloads, preflight, output):
    import torch

    torch.set_num_threads(1)
    policy = json.loads((ROOT / PROTO).read_bytes())
    initial = {}
    base = workspace / "local_runs/tf_saci_gate1_pilot_20261125/training_input"
    verify(base / "TRAINING_INPUT.json", policy["frozen"]["train_manifest_sha256"])
    files = json.loads((base / "TRAINING_INPUT.json").read_bytes())["files"]
    for c in range(4):
        key = f"initial_states/client_{c}.pt"
        verify(base / key, files[key])
        initial[str(c)] = state_digest(torch.load(base / key, map_location="cpu", weights_only=True))
    local = json.loads(preflight.read_bytes())
    pins = {"input_sha256": local["train_archive_sha256"], **{k: local[k] for k in
            ("bias_archive_sha256", "source_lock_sha256")}}
    records = {a: accept_arm(downloads, a, pins, policy, initial, local["bias_caches"]) for a in ("m1", "m2")}
    left, right = records.values()
    require(left["pairing_sha256"] == right["pairing_sha256"], "Paired input or backward traces differ")
    envs = [{k: v for k, v in r["runtime"]["environment"].items() if k != "gpu_uuid"} for r in records.values()]
    require(envs[0] == envs[1], "Paired runtime environments differ")
    write(output, {"status": "TRAINING_PAIR_ACCEPTED", "training_arms": records,
                   "post_load_initialization": initial, "preflight_sha256": sha(preflight),
                   "m0_status": policy["historical_m0_status"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "downloads", "preflight", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    accept(args.workspace.resolve(), args.downloads.resolve(), args.preflight.resolve(), args.output.resolve())
