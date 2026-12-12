"""Phase 3A feasibility only. No full run, scoring, or changes to the frozen evaluator."""
import argparse
from collections import deque
import ctypes as ct
from datetime import datetime
import gc
import io
import json
import os
from pathlib import Path
import tarfile
import threading
import time

import numpy as np
import psutil

from fedprime.utils.eval_resume import MIB, commit_memory, read_cached_view
from .stage5a_dev_inference import ResourceGuard, load_dev, load_gpu_model, model_factory, probability_batch
from .stage5a_recovery import digest, read_json, require, write_json

ACCEPTED = "1393bac8436e3daf8738bd0456d3cb32099f885277f04e9f709ca263d5571652"
POLL = .25
GAP = 1.0


class Memory(ct.Structure):
    _fields_ = [(key, ct.c_ulonglong) for key in ("total", "free", "used")]


class Sensor:
    """Use a new driver call per observation. NVML does not timestamp the physical conversion."""
    def __init__(self):
        self.dll = ct.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32/nvml.dll"))
        self.call("nvmlInit_v2")
        count = ct.c_uint()
        self.call("nvmlDeviceGetCount_v2", ct.byref(count))
        require(count.value == 1, "Ambiguous GPU")
        self.device = ct.c_void_p()
        self.call("nvmlDeviceGetHandleByIndex_v2", 0, ct.byref(self.device))
        name = ct.create_string_buffer(128)
        self.call("nvmlDeviceGetName", self.device, name, len(name))
        require(name.value == b"NVIDIA GeForce RTX 3050 Laptop GPU", "Unexpected device")

    def call(self, key, *args):
        code = getattr(self.dll, key)(*args)
        if code:
            raise RuntimeError(f"NVML {key} error {code}")

    def __call__(self):
        temp, mem = ct.c_uint(), Memory()
        self.call("nvmlDeviceGetMemoryInfo", self.device, ct.byref(mem))
        self.call("nvmlDeviceGetTemperature", self.device, 0, ct.byref(temp))
        require(1 <= temp.value <= 120 and mem.total > 0, "Sensor invalid")
        return temp.value, mem.used / MIB, mem.free / MIB


def action(temp, history, now):
    if temp >= 83:
        return "stop_83"
    if temp >= 75:
        return "stop_75"
    if any((now - t <= 2 and temp - v >= 10) or (now - t <= 5 and temp - v >= 15)
           for t, v in history):
        return "stop_rise"
    return "pause" if temp >= 68 else "ok"


def memory_stop(physical, available, committed, limit, spare):
    # Fail at first pressure, including loss of Windows commit telemetry.
    return (physical >= 80 or available < 2560 or not limit or committed is None
            or committed >= .80 * limit or limit - committed < 3072 * MIB or spare < 1024)


class Watch:
    def __init__(self, sensor, log):
        self.sensor, self.log = sensor, log
        self.start = time.perf_counter()
        self.process = psutil.Process()
        self.seq = 0
        self.history = deque()
        self.pauses = 0

    def read(self, phase):
        mem = psutil.virtual_memory()
        used, limit = commit_memory()
        before = time.perf_counter()
        temp, dedicated, spare = self.sensor()
        now = time.perf_counter()
        self.seq += 1
        while self.history and now - self.history[0][0] > 5:
            self.history.popleft()
        decision = action(temp, self.history, now)
        if now - before > .5:
            decision = "stop_sensor_latency"
        elif memory_stop(mem.percent, mem.available/MIB, used, limit, spare):
            decision = "stop_resources"
        self.history.append((now, temp))
        row = dict(seq=self.seq, at=datetime.now().astimezone().isoformat(), seconds=now-self.start,
                   phase=phase, gpu_c=temp, driver_call_ms=(now-before)*1000,
                   dedicated_mib=dedicated, gpu_free_mib=spare, rss_mib=self.process.memory_info().rss/MIB,
                   physical=mem.percent, available_mib=mem.available/MIB, commit_bytes=used,
                   limit_bytes=limit, decision=decision)
        print(json.dumps(row), file=self.log, flush=True)
        if decision.startswith("stop"):
            raise RuntimeError(f"{phase} {decision} at {temp} C")
        return temp

    def cool(self, phase, minimum):
        start = time.monotonic()
        since = None
        while True:
            temp = self.read(phase)
            now = time.monotonic()
            if temp > 59:
                since = None
            elif since is None:
                since = now
            if now-start > 90:
                raise RuntimeError("Cooling timeout")
            if since is not None and now-since >= 3 and now-start >= minimum:
                return
            time.sleep(POLL)

    def check(self, phase):
        if self.read(phase) >= 68:
            self.pause(phase)

    def pause(self, phase):
        self.pauses += 1
        if self.pauses > 2:
            raise RuntimeError("Repeated heat under light work")
        self.cool(phase + "/cool", 10)

    def work(self, phase, fn, *args):
        """Monitor one synchronous call, never queue another batch on a fault."""
        self.check(phase + "/before")
        done = threading.Event()
        pause = threading.Event()
        faults = []
        last = time.perf_counter()

        def observe():
            nonlocal last
            temp = self.read(phase + "/active")
            now = time.perf_counter()
            if now - last > .75:
                raise RuntimeError(f"Observation gap at {phase}")
            last = now
            if temp >= 68:
                pause.set()

        def poll():
            try:
                while not done.wait(POLL):
                    observe()
            except Exception as exc:
                faults.append(exc)

        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
        try:
            start = time.perf_counter()
            result = fn(*args)
            elapsed = time.perf_counter() - start
        finally:
            done.set()
            thread.join(timeout=.75)
        if thread.is_alive():
            raise RuntimeError("Sensor stalled")
        if faults:
            raise faults[0]
        observe()
        if pause.is_set():
            self.pause(phase)
        return result, elapsed

    def rest(self, phase):
        end = time.monotonic() + GAP
        while time.monotonic() < end:
            time.sleep(POLL)
            self.check(phase + "/rest")


def cpu_batch(torch, model, images, mean, std):
    from fedprime.models.factory import forward_logits
    x = torch.from_numpy(np.array(images, order="C", copy=True)).permute(0, 3, 1, 2)
    logits = forward_logits(model, (x.float().div_(255.) - mean) / std)
    require(logits.dtype == torch.float32, "FP32 required")
    return logits.softmax(1).numpy()


def run(root, path, mode, watch):
    gpu = mode == "gpu"
    require(psutil.virtual_memory().percent <= 70, "Probe needs extra host headroom")
    watch.cool("baseline", 5)
    if not gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    require(str(torch.__version__) == "2.8.0+cu126", "Torch changed")
    if gpu:
        require(torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3050 Laptop GPU"
                and torch.version.cuda == "12.6" and torch.backends.cudnn.version() == 91002,
                "Device or runtime changed")
    accepted = path / "PHASE3A_TRAINING_ACCEPTANCE.json"
    require(digest(accepted) == ACCEPTED, "Training receipt changed")
    rec = read_json(accepted)["training_arms"]["m0"]
    pins = rec["checkpoints_sha256"]["40"]
    _, _, _, views, manifest = load_dev(root, verify_files=True)
    prior = read_json(path / "PHASE3A_DEV_HOLD_20261212.json")["valid_views"]
    valid = {}
    for key in ("clean", "corrupted"):
        identity = prior[key]["identity"]
        require(identity["model_sha256"] == pins["client_0.pt"] and identity["arm"] == "m0"
                and identity["client"] == 0 and identity["view"] == key
                and identity["dev_manifest_sha256"] == digest(manifest)
                and identity["acceptance_sha256"] == ACCEPTED
                and identity["transform_and_inference_sha256"] == digest(Path(__file__).with_name("stage5a_dev_inference.py")),
                "Invalid reference")
        valid[key] = read_cached_view((path / prior[key]["receipt"]).parent, identity,
                                      (len(views[key].labels),), bool)
        require(valid[key] is not None, "Missing original completed view")
    device = "cuda" if gpu else "cpu"
    # Same own-process working-set trim as historical Stage 5A. No change to other apps.
    trimmer = ResourceGuard()
    trimmer.trim_own_process()
    watch.check("prepare")
    mean = torch.tensor([125.3/255.,123./255.,113.9/255.], dtype=torch.float32, device=device).view(1,-1,1,1)
    std = torch.tensor([63./255.,62.1/255.,66.7/255.], dtype=torch.float32, device=device).view(1,-1,1,1)
    durations, mismatches = {}, 0
    with tarfile.open(rec["archive"], "r|gz") as archive, torch.inference_mode():
        remaining = {f"outputs/m0/checkpoints/client_{c}.pt": c for c in range(4)}
        for m in archive:
            if m.name not in remaining:
                continue
            c = remaining.pop(m.name)
            payload = archive.extractfile(m).read()
            pin = pins[f"client_{c}.pt"]
            require(digest(payload) == pin, "Terminal hash changed")
            name = rec["runtime_config"]["names"][c]
            if psutil.virtual_memory().percent > 73:
                trimmer.trim_own_process()
            watch.cool(f"C{c}/before", 5)
            require(psutil.virtual_memory().percent <= 75, "No load headroom")
            if gpu:
                model, _ = watch.work(f"C{c}/load", load_gpu_model, torch, payload, name, pin)
            else:
                with torch.device("meta"):
                    model = model_factory(name)(num_classes=10)
                model.load_state_dict(torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True),
                                      strict=True, assign=True)
                model.eval()
            del payload
            timings = []
            for key in ("clean","corrupted","grid"):
                view = views[key]
                for start in (0, 64):
                    phase = f"C{c}/{key}/{start}"
                    part = slice(start, start+64)
                    probs, elapsed = watch.work(phase, probability_batch if gpu else cpu_batch,
                                                torch, model, view.images[part], mean, std)
                    require(probs.shape == (64,10) and np.isfinite(probs).all(),
                            f"Invalid probabilities at {phase}")
                    require(elapsed <= 2, f"Long batch at {phase}: {elapsed:.6f}s")
                    timings.append(elapsed)
                    if c == 0 and key in valid:
                        got = probs.argmax(1) == view.labels[part]
                        mismatches += int(np.count_nonzero(got != valid[key][view.row_to_source_cell[part]]))
                        require(not gpu or mismatches == 0, "Local reference mismatch")
                    watch.rest(phase)
            durations[c] = timings
            del model
            gc.collect()
            if gpu:
                torch.cuda.empty_cache()
            print(f"{mode} C{c} completed six batches", flush=True)
            if not remaining:
                break
    require(not remaining, "Incomplete M0 checkpoint set")
    watch.cool("finish", 10)
    return dict(mode=mode, timings=durations, matched_items=256-mismatches, checked_items=256,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/MIB if gpu else None,
                pauses=watch.pauses, own_trims=trimmer.trims, seconds=time.perf_counter()-watch.start,
                acceptance=ACCEPTED, dev_manifest=digest(manifest), formal_predictions_saved=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    args = p.parse_args()
    path = args.workspace / "local_runs/tf_saci_cross_client_phase3a_20261211"
    out = path / "feasibility"
    out.mkdir(exist_ok=True)
    # Each backend has exactly one attempt. A stopped GPU probe cannot be restarted.
    require(not (out / f"{args.mode}.stop.json").exists(), "Prior stop for this backend")
    if args.mode == "gpu":
        require(not (out / "cpu.stop.json").exists(), "Prior CPU stop; review required")
    with (out / f"{args.mode}.jsonl").open("x", encoding="utf8") as log:
        try:
            result = run(args.workspace, path, args.mode, Watch(Sensor(), log))
        except BaseException as exc:
            write_json(out / f"{args.mode}.stop.json", {"error":repr(exc)})
            raise
        write_json(out / f"{args.mode}.result.json", result)


if __name__ == "__main__":
    main()
