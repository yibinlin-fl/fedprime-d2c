"""Local CPU-only JTT identification. Never select a checkpoint from prediction quality."""
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedprime.utils.eval_resume import EvaluationGuard
from scripts.openi_tf_saci_phase3a_entry import sha, verify, write

ROUND = 20  # earliest checkpoint present, fixed before any fit inference
NAME = "cle_jtt_s1_m0_r20_mask.tar.gz"


def identify(logits, labels):
    import torch
    if logits.shape != (len(labels), 10) or not torch.isfinite(logits).all():
        raise ValueError("invalid identification output")
    return logits.argmax(1).ne(labels).numpy()


def generate(workspace, dest):
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / NAME
    if output.exists():
        raise FileExistsError(output)
    guard = EvaluationGuard(dest/"cpu.jsonl", gpu=False)
    guard.set_phase("preflight")
    import numpy as np
    import torch
    from fedprime.data.loaders import _private_test_transform
    from fedprime.models.factory import forward_logits
    from experiments.tf_saci.stage5a_dev_inference import model_factory
    from experiments.tf_saci.gate0 import SPLIT, FIT_FILES

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    transform = _private_test_transform("cifar10")
    train = workspace / "local_runs/tf_saci_gate1_pilot_20261125/training_input"
    acceptance = workspace / "local_runs/tf_saci_cross_client_phase3a_20261211/PHASE3A_TRAINING_ACCEPTANCE.json"
    base = json.loads((ROOT/"experiments/tf_saci/cr_btd_s1.json").read_bytes())
    verify(acceptance, base["evaluation"]["training_acceptance"])
    m = json.loads(acceptance.read_bytes())["training_arms"]["m0"]
    archive = Path(m["archive"])
    verify(archive, m["archive_sha256"])
    verify(train/"TRAINING_INPUT.json", base["training"]["train_manifest_sha256"])
    pins = json.loads((train/"TRAINING_INPUT.json").read_bytes())["files"]
    verify(train/SPLIT, pins[SPLIT])
    if (m["pairing_sha256"] != base["pairing"] or m["runtime_config"]["seed"] != 1
            or m["runtime_config"]["stage5a"]["local_objective"] != "ce"):
        raise ValueError("unexpected M0")
    receipt = dict(arm="m0", round=ROUND, archive=m["archive_sha256"], split=pins[SPLIT],
                   checkpoints=m["checkpoints_sha256"][str(ROUND)], clients={}, torch=str(torch.__version__),
                   precision="FP32 CPU, argmax first", batch=64, training=False, fit_only=True)
    files = {}
    with np.load(train/SPLIT, allow_pickle=False) as split, tarfile.open(archive, "r|gz") as tar:
        for entry in tar:
            if not entry.name.startswith(f"outputs/m0/checkpoints/round_{ROUND:03d}/") or not entry.isfile():
                continue
            key = Path(entry.name).name
            c = int(key.removeprefix("client_").removesuffix(".pt"))
            guard.set_phase(f"fit c{c}")
            data = tar.extractfile(entry).read()
            if hashlib.sha256(data).hexdigest() != receipt["checkpoints"][key] or c in files:
                raise ValueError("wrong checkpoint")
            state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            with torch.device("meta"):
                model = model_factory(m["runtime_config"]["models"]["names"][c])(num_classes=10)
            model.load_state_dict(state, strict=True, assign=True)
            model.eval()
            del data, state
            folder = train / f"private/client_{c}"
            for name in FIT_FILES:
                verify(folder/name, pins[f"private/client_{c}/{name}"])
            images, labels, sources = (np.load(folder/name, mmap_mode="r", allow_pickle=False)
                                       for name in FIT_FILES)
            fit = split[f"client_{c}_fit"]
            if len(set(fit)) != len(fit) or np.intersect1d(fit, split[f"client_{c}_audit"]).size:
                raise ValueError("fit split")
            identity = np.stack([fit, sources[fit], labels[fit]], axis=1).astype("<i8")
            mask = np.empty(len(fit), dtype=np.uint8)
            tick = time.monotonic()
            with torch.inference_mode():
                for start in range(0, len(fit), 64):
                    guard.observe()
                    pos = fit[start:start+64]
                    x = torch.stack([transform(images[i].copy()) for i in pos])
                    logits = forward_logits(model, x)
                    mask[start:start+len(pos)] = identify(logits, torch.tensor(labels[pos]).long())
            seconds = time.monotonic()-tick
            files[c] = mask.tobytes()
            receipt["clients"][str(c)] = dict(rows=len(fit), errors=int(mask.sum()),
                identity=hashlib.sha256(identity.tobytes()).hexdigest(), mask=hashlib.sha256(files[c]).hexdigest(),
                batches=(len(fit)+63)//64, seconds=seconds)
            print(f"fit only c{c} complete in {seconds:.1f}s", flush=True)
            del images, labels, sources, model
            gc.collect()
    if set(files) != set(range(4)) or torch.cuda.is_initialized():
        raise ValueError("invalid identification run")
    with output.open("xb") as f:
        import gzip
        with gzip.GzipFile(fileobj=f, filename="", mode="wb", mtime=0) as stream, tarfile.open(
                fileobj=stream, mode="w") as tar:
            for c, raw in sorted(files.items()):
                entry = tarfile.TarInfo(f"client_{c}.u8")
                entry.size = len(raw)
                tar.addfile(entry, io.BytesIO(raw))
    guard.set_phase("complete")
    receipt.update(file=NAME, sha256=sha(output), bytes=output.stat().st_size, resource=guard.summary())
    write(dest/"IDENTIFICATION.json", receipt)


if __name__ == "__main__":
    generate(ROOT.parents[1], Path(sys.argv[1]))
