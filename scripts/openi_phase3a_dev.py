"""Inference only. Phase 3A Seed 1 uses a single cloud environment for all three arms."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
from time import monotonic
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.openi_tf_saci_phase2b_entry import (
    Tee, check_sources, environment, locate, prepare_c2net, require_upload_context,
    sha, upload, verify, write,
)
from scripts.openi_tf_saci_phase3a_entry import LOCK, PROTO

PINS = PROTO.with_name("phase3a_cloud_inputs.json")
DEV = "phase3a_internal_dev.tar.gz"
TERMINAL = "phase3a_round40.tar.gz"


def fingerprint():
    h = hashlib.sha256()
    for path in (Path(__file__), PINS, LOCK):
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def contract(mode, source, code_sha256):
    pins = json.loads(PINS.read_bytes())
    if fingerprint() != code_sha256:
        raise ValueError("Cloud evaluator fingerprint differs")
    if hashlib.sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != pins["training_lock"]:
        raise ValueError("Training source lock differs")
    check_sources(json.loads(LOCK.read_bytes()), ROOT)
    if mode == "bridge" and source != "exports":
        raise ValueError("Phase 2B bridge must reuse original OpenI exports")
    return pins


def terminal_files(roots, pins, mode, source, folder):
    """Only materialize explicitly pinned round 40 members, never extract an archive tree."""
    requests = {}
    for arm, model in pins[mode]["models"].items():
        if source == "exports":
            name, expected = model["file"], model["sha256"]
            prefix = f"outputs/{arm}/checkpoints/"
        else:
            name, expected = TERMINAL, pins["terminal_sha256"]
            prefix = f"{arm}/"
        group = requests.setdefault(name, (expected, {}))[1]
        for client, pin in model["endpoints"].items():
            group[prefix + client] = (folder / arm / client if folder is not None else None, pin)
    for name, (expected, members) in requests.items():
        path = locate(roots, name)
        verify(path, expected)
        seen = set()
        with tarfile.open(path, "r|gz") as archive:
            for item in archive:
                if item.name not in members:
                    continue
                if not item.isfile() or item.name in seen or not 0 < item.size <= 64 << 20:
                    raise ValueError(f"Unexpected checkpoint {item.name}")
                dest, pin = members[item.name]
                payload = archive.extractfile(item).read()
                if hashlib.sha256(payload).hexdigest() != pin:
                    raise ValueError(f"Terminal pin mismatch: {item.name}")
                if dest is not None:  # Local input audit streams bytes without materializing any weights.
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("xb") as handle:
                        handle.write(payload)
                del payload
                seen.add(item.name)
        if seen != set(members):
            raise ValueError(f"Incomplete final checkpoints in {name}")


def prepare_views(roots, work, pins):
    from scripts.openi_cle_shortcut_alignment_phase_a0_entry import safe_extract
    from experiments.tf_saci import stage5a_dev_inference as dev
    path = locate(roots, DEV)
    verify(path, pins["dev_sha256"])
    folder = work / dev.DEV_RELATIVE
    safe_extract(path, folder.parent)
    verify(folder / "manifest.json", pins["dev_manifest_sha256"])
    # The historical Python 3.10 image lacks hashlib.file_digest. Use the
    # project's streaming SHA for paths and preserve the original bytes hash.
    if not hasattr(hashlib, "file_digest"):
        dev.digest = lambda value: hashlib.sha256(value).hexdigest() if isinstance(value, bytes) else sha(value)
    return dev.load_dev(work, verify_files=True)[3]


class Observer:
    """The frozen batch loop polls this hook. No laptop telemetry on the server."""
    def observe(self, torch):
        if not torch.cuda.is_available():
            raise RuntimeError("Lost CUDA")


def predict(work, views, pins, mode, dest):
    import numpy as np
    import torch
    from experiments.tf_saci import stage5a_dev_inference as dev
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    mean = torch.tensor([125.3/255.,123./255.,113.9/255.], dtype=torch.float32, device="cuda").view(1,-1,1,1)
    std = torch.tensor([63./255.,62.1/255.,66.7/255.], dtype=torch.float32, device="cuda").view(1,-1,1,1)
    names = json.loads(PROTO.read_bytes())["frozen"]["architectures"]
    outputs = {}
    for arm, spec in pins[mode]["models"].items():
        (dest / arm).mkdir()
        outputs[arm] = {}
        for c, name in enumerate(names):
            ckpt = f"client_{c}.pt"
            model = dev.load_gpu_model(torch, (work / arm / ckpt).read_bytes(), name, spec["endpoints"][ckpt])
            result = dev.evaluate_client(torch, model, views, 64, mean, std, Observer(), probe=False)
            file = dest / arm / f"client_{c}.npz"
            with file.open("xb") as handle:
                np.savez_compressed(handle, **result)
            outputs[arm][file.name] = sha(file)
            del model, result
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[dev] {arm} C{c} round40 complete", flush=True)
    return outputs


def package(dest, name, receipt):
    write(dest / "INFERENCE_RUN.json", receipt)
    with tarfile.open(name, "x:gz") as tar:
        tar.add(dest / "INFERENCE_RUN.json", arcname="INFERENCE_RUN.json")
        for arm, files in receipt["outputs"].items():
            for filename, expected in files.items():
                path = dest / arm / filename
                verify(path, expected)
                tar.add(path, arcname=f"{arm}/{filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["bridge", "formal"], required=True)
    parser.add_argument("--weights", choices=["exports", "terminal"], required=True)
    parser.add_argument("--code_sha256", required=True)
    parser.add_argument("--bridge_env_sha256")
    args = parser.parse_args()
    if os.name != "posix" or (args.mode != "formal" and args.bridge_env_sha256 is not None):
        parser.error("Linux OpenI only. An optional bridge environment pin applies to formal mode only.")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    ctx = prepare_c2net()
    require_upload_context(ctx)
    if not getattr(ctx, "dataset_path", None):
        raise RuntimeError("Missing c2net dataset_path")
    roots = [Path(ctx.dataset_path)]
    prefix = "phase3a_dev_" + args.mode
    work = ROOT / "local_runs" / prefix
    dest = work / "predictions"
    dest.mkdir(parents=True, exist_ok=False)
    log, status, bundle = [work / f"{prefix}_{s}" for s in ("INFER.log","STATUS.json","predictions.tar.gz")]
    started = monotonic()
    try:
        with log.open("x", encoding="utf8", buffering=1) as f, redirect_stdout(Tee(sys.stdout, f)), redirect_stderr(Tee(sys.stderr, f)):
            try:
                pins = contract(args.mode, args.weights, args.code_sha256)
                terminal_files(roots, pins, args.mode, args.weights, work)
                views = prepare_views(roots, work, pins)
                env = environment(json.loads(PROTO.read_bytes())["resources"])
                stable = {k:v for k,v in env.items() if k != "gpu_uuid"}
                key = hashlib.sha256(json.dumps(stable,sort_keys=True).encode()).hexdigest()
                if args.bridge_env_sha256 is not None and key != args.bridge_env_sha256:
                    raise ValueError("Cloud environment differs from bridge")
                print(f"[dev] verified {args.mode} V100S source, Dev and terminal hashes; env={key}",flush=True)
                outputs = predict(work, views, pins, args.mode, dest)
                receipt = dict(mode=args.mode, weights=args.weights, code_sha256=fingerprint(),
                               bridge_env_sha256=args.bridge_env_sha256,
                               acceptance_sha256=pins[args.mode]["acceptance_sha256"],
                               dev_manifest_sha256=pins["dev_manifest_sha256"], model_pins=pins[args.mode]["models"],
                               environment=env, environment_sha256=key, torch=env["torch"], gpu=env["gpu_name"],
                               batch_size=64, fp32_tf32_disabled=True, deterministic=True, round=40,
                               outputs=outputs, seconds_before_pack=monotonic()-started)
                package(dest,bundle,receipt)
                print("[dev] predictions complete; CPU acceptance pending",flush=True)
            except Exception:
                traceback.print_exc()
                raise
    except Exception as exc:
        write(status,dict(status="inference_failed",mode=args.mode,error=type(exc).__name__))
        upload(ctx,[status,log])
        raise
    write(status,dict(status="predictions_pending_cpu",mode=args.mode,environment_sha256=key,
                      code_sha256=fingerprint(),log_sha256=sha(log),predictions_sha256=sha(bundle)))
    upload(ctx,[bundle,log,status])


if __name__ == "__main__":
    main()
