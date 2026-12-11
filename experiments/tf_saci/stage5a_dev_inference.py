"""Stream the accepted Stage 5A terminal weights over the frozen internal Dev."""

import argparse
import ctypes
from dataclasses import dataclass
import gc
import io
from pathlib import Path
from time import perf_counter, sleep
import tarfile
from zipfile import BadZipFile
import sys

import numpy as np
import psutil

from .stage5a_recovery import ARMS, REPO, digest, read_json, require, write_json


DEV_RELATIVE = "local_runs/tf_saci_cc_mix_stage1_20261201/internal_dev"


@dataclass
class View:
    name: str
    images: np.ndarray
    row_to_source_cell: np.ndarray
    labels: np.ndarray
    width: int


def load_dev(workspace, *, verify_files):
    folder = workspace / DEV_RELATIVE
    manifest_path = folder / "manifest.json"
    stage = read_json(REPO / "experiments/tf_saci/ssa_mixstyle_stage3.json")
    require(digest(manifest_path) == stage["dev_manifest_sha256"], "Internal Dev manifest changed")
    manifest = read_json(manifest_path)
    require(manifest["mode"] == "historically_exposed_internal_dev", "Only the frozen internal Dev is authorized")
    if verify_files:
        for name, sha in manifest["files"].items():
            path = folder / name
            require(path.resolve().is_relative_to(folder) and digest(path) == sha, f"Internal Dev file: {name}")
    labels = np.load(folder / "dev_labels.npy", allow_pickle=False)
    names = manifest["operators"]
    require(np.array_equal(np.bincount(labels), np.full(10, 100)) and len(names) == 15, "Internal Dev coverage")
    binding = np.asarray([[names.index(manifest["class_operator_map"][str(c)][str(y)])
                           for y in range(10)] for c in range(4)], dtype=np.int64)
    views = {}
    for key, relative, width in (("clean", "data/gamma09/test_clean", 1),
                                 ("corrupted", "data/gamma09/test_balanced", 15),
                                 ("grid", "evaluation/paired_dsa", 15)):
        source = folder / relative
        images = np.load(source / "test_images.npy", mmap_mode="r", allow_pickle=False)
        ids = np.load(source / "test_source_ids.npy", allow_pickle=False)
        y = np.load(source / "test_labels.npy", allow_pickle=False)
        require(ids.ndim == y.ndim == 1 and len(ids) == len(y) == len(labels) * width
                and images.shape == (len(ids),32,32,3) and images.dtype == np.uint8
                and ((0 <= ids) & (ids < len(labels))).all() and np.array_equal(labels[ids], y), f"{key} source alignment")
        cells = ids.astype(np.int64)
        if width != 1:
            operators = np.load(source / "test_corruption_ids.npy", allow_pickle=False)
            require(operators.shape == ids.shape and ((0 <= operators) & (operators < width)).all(), f"{key} operators")
            cells = cells * width + operators
        if key == "grid":
            severity = np.load(source / "test_severity_ids.npy", allow_pickle=False)
            require(severity.shape == ids.shape and (severity == 3).all(), "Frozen Grid severity")
        require(np.array_equal(np.sort(cells), np.arange(len(ids))), f"{key} has missing/duplicate cells")
        views[key] = View(key, images, cells, y, width)
    return labels, names, binding, views, manifest_path


class ResourceGuard:
    def __init__(self):
        self.baseline = psutil.virtual_memory().percent
        self.max_host = self.baseline
        self.max_rss = 0
        self.gpu_allocated = 0
        self.gpu_reserved = 0
        self.gpu_total_used = 0
        self.process = psutil.Process()
        self.trims = 0
        self.last_trim = 0.0

    def trim_own_process(self):
        if sys.platform == "win32":
            empty = ctypes.WinDLL("psapi", use_last_error=True).EmptyWorkingSet
            empty.argtypes = [ctypes.c_void_p]
            empty.restype = ctypes.c_int
            self.trims += bool(empty(ctypes.c_void_p(-1)))  # Current process only.

    def observe(self, torch=None):
        for attempt in range(6):
            ram = psutil.virtual_memory().percent
            self.max_host = max(self.max_host, ram)
            self.max_rss = max(self.max_rss, self.process.memory_info().rss)
            if ram > 81 and perf_counter() - self.last_trim >= 2:
                self.trim_own_process()
                self.last_trim = perf_counter()
                ram = psutil.virtual_memory().percent
            if ram <= 85:
                break
            if attempt == 5:
                raise MemoryError(f"System RAM remained above 85% for five seconds ({ram}%)")
            sleep(1)
        if torch is not None:
            free, total = torch.cuda.mem_get_info()
            self.gpu_total_used = max(self.gpu_total_used, total - free)
            self.gpu_allocated = max(self.gpu_allocated, torch.cuda.max_memory_allocated())
            self.gpu_reserved = max(self.gpu_reserved, torch.cuda.max_memory_reserved())

    def summary(self):
        return {
            "host_baseline_percent": self.baseline, "host_peak_percent": self.max_host,
            "host_target_percent": 75, "host_pause_percent": 85,
            "peak_process_rss_mib": self.max_rss / 2**20,
            "observed_peak_global_gpu_used_mib": self.gpu_total_used / 2**20,
            "peak_torch_allocated_mib": self.gpu_allocated / 2**20,
            "peak_torch_reserved_mib": self.gpu_reserved / 2**20,
            "working_set_trims_own_process": self.trims,
        }


def model_factory(name):
    # Match Dataset.utils.init_nets without importing its data/plotting dependencies
    # or constructing the other three clients.
    from fedprime.utils.env import add_vendor_paths
    from importlib import import_module
    add_vendor_paths()
    module, symbol = {
        "ResNet10": ("resnet", "ResNet10"), "ResNet12": ("resnet", "ResNet12"),
        "ShuffleNet": ("shufflenet", "ShuffleNetG2"), "Mobilenetv2": ("mobilnet_v2", "MobileNetV2"),
    }[name]
    return getattr(import_module(f"Network.Models_Def.{module}"), symbol)


def load_gpu_model(torch, checkpoint, model_name, expected_sha):
    require(digest(checkpoint) == expected_sha, f"{model_name} terminal checkpoint hash changed")
    state = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
    require(all(t.dtype == torch.float32 for t in state.values() if t.is_floating_point()), "Non-FP32 checkpoint")
    with torch.device("meta"):
        model = model_factory(model_name)(num_classes=10)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    return model.to("cuda").eval()


def probability_batch(torch, model, images, mean, std):
    from fedprime.models.factory import forward_logits
    # Identical value transformations to frozen infer_arm/normalize_batch.
    batch = torch.from_numpy(np.array(images, order="C", copy=True)).permute(0,3,1,2)
    batch = batch.to(device="cuda", dtype=torch.float32).div_(255.0)
    logits = forward_logits(model, (batch - mean) / std)
    require(logits.dtype == torch.float32 and logits.shape == (len(images), 10), "FP32 outputs required")
    return torch.softmax(logits, dim=1).cpu().numpy()


def evaluate_client(torch, model, views, batch, mean, std, guard, *, probe, resume=None):
    results = {}
    with torch.inference_mode():
        for key, view in views.items():
            limit = min(2 * batch, len(view.labels)) if probe else len(view.labels)
            if resume is not None:
                guard.set_phase(f"{resume[1]['arm']} C{resume[1]['client']} {key}")

            def fill(result):
                for start in range(0, limit, batch):
                    if resume is not None or start % (batch * 16) == 0:
                        guard.observe(torch)
                    stop = min(start + batch, limit)
                    probs = probability_batch(torch, model, view.images[start:stop], mean, std)
                    require(np.isfinite(probs).all(), f"{key} nonfinite predictions")
                    if result is not None:
                        cells = view.row_to_source_cell[start:stop]
                        result[cells] = probs if key == "grid" else probs.argmax(-1) == view.labels[start:stop]

            if probe:
                fill(None)
                continue
            shape, dtype = ((limit, 10), np.float32) if key == "grid" else ((limit,), bool)
            if resume is None:
                result = np.empty(shape, dtype=dtype)
                fill(result)
            else:
                from fedprime.utils.eval_resume import cached_view
                folder, identity = resume
                result = cached_view(folder / key, {**identity, "view": key}, shape, dtype, fill)
            results[key] = result.reshape(-1, 15, 10) if key == "grid" else result.reshape(-1, view.width)
            print(f"  {key}: {limit} predictions", flush=True)
    return results


def available_views(folder, identity, views):
    from fedprime.utils.eval_resume import read_cached_view

    results = {}
    for key, view in views.items():
        shape, dtype = ((len(view.labels), 10), np.float32) if key == "grid" else ((len(view.labels),), bool)
        data = read_cached_view(folder / key, {**identity, "view":key}, shape, dtype)
        if data is None:
            return None
        results[key] = data.reshape(-1, 15, 10) if key == "grid" else data.reshape(-1, view.width)
    return results


def save_view_rollup(destination, result):
    from uuid import uuid4

    if destination.exists():
        try:
            with np.load(destination, allow_pickle=False) as old:
                if set(old.files) == set(result) and all(np.array_equal(old[k],v) for k,v in result.items()):
                    return
        except (ValueError, OSError, EOFError, BadZipFile):
            pass
    staged = destination.with_name(f"{destination.stem}.{uuid4().hex}.npz")
    with staged.open("xb") as file:
        np.savez_compressed(file, **result)
    if destination.exists():
        destination.rename(destination.with_name(f"{destination.stem}.prior.{uuid4().hex}.npz"))
    staged.rename(destination)


def arm_models(torch, arm, receipt, views, out, batch, mean, std, guard, *, probe, resume_identity=None):
    record = receipt["training_arms"][arm]
    files = {f"outputs/{arm}/checkpoints/client_{c}.pt": c for c in range(4)}
    remaining = set(files)
    with tarfile.open(record["archive"], "r|gz") as archive:
        for member in archive:
            if member.name not in remaining:
                continue
            client = files[member.name]
            remaining.remove(member.name)
            require(member.isfile(), member.name)
            destination = None if probe else out / arm / f"client_{client}.npz"
            if destination is not None and destination.exists() and resume_identity is None:
                with np.load(destination, allow_pickle=False) as prior:
                    require(set(prior.files) == {"grid","clean","corrupted"} and
                            prior["grid"].shape == (1000,15,10) and prior["grid"].dtype == np.float32
                            and np.isfinite(prior["grid"]).all()
                            and prior["clean"].shape == (1000,1) and prior["clean"].dtype == bool
                            and prior["corrupted"].shape == (1000,15) and prior["corrupted"].dtype == bool,
                            f"Existing client predictions are incomplete: {destination}")
                print(f"resume {arm} C{client}: retained completed client cache", flush=True)
            else:
                model_pin = record["checkpoints_sha256"]["40"][f"client_{client}.pt"]
                resume = None
                if not probe and resume_identity is not None:
                    resume = (out / "views" / arm / f"client_{client}",
                              {**resume_identity, "arm":arm, "client":client, "model_sha256":model_pin})
                    existing = available_views(*resume, views)
                    if existing is not None:
                        save_view_rollup(destination, existing)
                        del existing
                        print(f"resume {arm} C{client}: retained all verified views", flush=True)
                        if not remaining:
                            break
                        continue
                print(f"{'probe' if probe else 'inference'} {arm} C{client}: loading terminal checkpoint", flush=True)
                guard.observe(torch)
                payload = archive.extractfile(member).read()
                model = load_gpu_model(torch, payload, record["runtime_config"]["names"][client],
                                       model_pin)
                del payload
                started = perf_counter()
                result = evaluate_client(torch, model, views, batch, mean, std, guard, probe=probe, resume=resume)
                del model
                gc.collect()
                torch.cuda.empty_cache()
                guard.observe(torch)
                if destination is not None:
                    if resume_identity is None:
                        with destination.open("xb") as file:
                            np.savez_compressed(file, **result)
                    else:
                        save_view_rollup(destination, result)
                    del result
                print(f"{'probe' if probe else 'inference'} {arm} C{client}: {perf_counter()-started:.2f}s {guard.summary()}",
                      flush=True)
            if not remaining:
                break
    require(not remaining, f"{arm} terminal archive is incomplete: {remaining}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    require(args.batch_size > 0, "Batch size must be positive")
    guard = ResourceGuard()
    args.output.mkdir(parents=True, exist_ok=True)
    receipt_path = args.output / "STAGE5A_RECOVERY_SUPPLEMENTAL_ACCEPTANCE.json"
    receipt = read_json(receipt_path)
    require(receipt["status"] == "SUPPLEMENTAL_PASS" and receipt["supplemental_training_technical_hold_released"],
            "Supplemental acceptance required before reading internal Dev")
    guard.observe()
    import torch
    torch.set_num_threads(2)
    require(torch.cuda.is_available(), "The local CUDA GPU is unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()
    _, _, _, views, manifest_path = load_dev(args.workspace, verify_files=True)
    # Constants copied from fedprime.data.loaders CIFAR10_MEAN and CIFAR10_STD.
    mean = torch.tensor([125.3/255.,123./255.,113.9/255.], dtype=torch.float32, device="cuda").view(1,-1,1,1)
    std = torch.tensor([63./255.,62.1/255.,66.7/255.], dtype=torch.float32, device="cuda").view(1,-1,1,1)
    identity = {"device": torch.cuda.get_device_name(), "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory/2**20,
                "pytorch": str(torch.__version__), "cuda": torch.version.cuda, "fp32_tf32_disabled": True,
                "loader_workers": 0, "acceptance_sha256": digest(receipt_path),
                "dev_manifest_sha256": digest(manifest_path)}
    probe_file = args.output / "RESOURCE_PROBE.json"
    if probe_file.exists():
        initial = read_json(probe_file)
        require(all(initial[k] == value for k,value in identity.items()) and initial["batch_size"] == args.batch_size,
                "Resume differs from original resource probe")
        batch, trials = initial["batch_size"], initial["probe_trials"]
    else:
        trials = []
        batch = args.batch_size
        while batch > 0:
            try:
                arm_models(torch, "erm", receipt, views, args.output, batch, mean, std, guard, probe=True)
            except torch.cuda.OutOfMemoryError:
                trials.append({"batch": batch, "result": "cuda_oom"})
            else:
                trials.append({"batch": batch, "result": "pass"})
                break
            gc.collect()
            torch.cuda.empty_cache()
            batch //= 2
        require(batch > 0, "GPU resident memory insufficient even at batch size 1")
        initial = {**identity, "batch_size": batch, "probe_trials": trials, **guard.summary()}
        write_json(probe_file, initial)
    report = {**identity, "batch_size": batch, "probe_trials": trials, "original_probe": initial}
    for arm in ARMS:
        (args.output / arm).mkdir(exist_ok=True)
        arm_models(torch, arm, receipt, views, args.output, batch, mean, std, guard, probe=False)
    write_json(args.output / "INFERENCE_RUN.json", {
        **report, **guard.summary(), "outputs": {arm: {f"client_{c}.npz": digest(args.output / arm / f"client_{c}.npz")
                                                     for c in range(4)} for arm in ARMS},
    })


if __name__ == "__main__":
    main()
