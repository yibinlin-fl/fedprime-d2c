"""Resource checks and verified array checkpoints for serial local evaluation."""

import ctypes
from ctypes import wintypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep
from uuid import uuid4

import numpy as np
import psutil


MIB = 2**20


def commit_memory():
    if os.name != "nt":
        return None, None

    class PerformanceInfo(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD),
                    *[(key, ctypes.c_size_t) for key in (
                        "commit", "limit", "peak", "physical", "available", "cache", "kernel", "paged",
                        "nonpaged", "page")],
                    *[(key, wintypes.DWORD) for key in ("handles", "processes", "threads")]]

    info = PerformanceInfo()
    info.size = ctypes.sizeof(info)
    if not ctypes.WinDLL("psapi").GetPerformanceInfo(ctypes.byref(info), info.size):
        return None, None
    return info.commit * info.page, info.limit * info.page


def gpu_snapshot():
    """Sample device-wide memory and temperature, including Windows shared totals when accessible."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    usage = {}
    try:
        columns = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=2, creationflags=flags,
        ).splitlines()[0]
        used, total, temperature = [int(value.strip()) for value in columns.split(",")]
        usage.update(gpu_dedicated_mib=used, gpu_total_mib=total, gpu_temperature_c=temperature)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    if os.name == "nt":
        try:
            value = subprocess.check_output(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                 r"(Get-Counter -Counter '\GPU Adapter Memory(*)\Shared Usage' -ErrorAction Stop).CounterSamples | Measure-Object CookedValue -Sum | Select-Object -ExpandProperty Sum"],
                text=True, stderr=subprocess.DEVNULL, timeout=2, creationflags=flags,
            )
            usage["gpu_shared_all_adapters_mib"] = float(value.strip()) / MIB
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return usage


class EvaluationGuard:
    """Poll before stages and during batches. Stop sustained pressure and keep telemetry on disk."""

    def __init__(self, log, *, gpu):
        self.log = Path(log)
        self.gpu = gpu
        self.phase = "preflight"
        self.process = psutil.Process()
        self.started = monotonic()
        self.last_sample = None
        self.last_gpu = None
        self.gpu_state = {}
        self.peak = {}
        self.baseline = None

    def set_phase(self, phase):
        self.phase = phase
        self.observe(force=True)

    def observe(self, torch=None, *, force=False):
        now = monotonic()
        if not force and self.last_sample is not None and now - self.last_sample < 0.5:
            return
        for attempt in range(4):
            now = monotonic()
            if self.last_gpu is None or now - self.last_gpu >= 8:
                self.gpu_state = gpu_snapshot()
                self.last_gpu = now
            mem = psutil.virtual_memory()
            committed, limit = commit_memory()
            if self.gpu and torch is not None:
                free, total = torch.cuda.mem_get_info()
                self.gpu_state.update(gpu_dedicated_mib=(total-free)/MIB, gpu_total_mib=total/MIB,
                                      torch_peak_reserved_mib=torch.cuda.max_memory_reserved()/MIB)
            row = {"at":datetime.now().astimezone().isoformat(), "stage":self.phase,
                   "elapsed_seconds":now-self.started, "physical_percent":mem.percent,
                   "available_mib":mem.available/MIB, "process_rss_mib":self.process.memory_info().rss/MIB,
                   "committed_mib":committed/MIB if committed is not None else None,
                   "commit_limit_mib":limit/MIB if limit else None,
                   "gpu_shared_all_adapters_mib":None, "cpu_temperature_c":None, **self.gpu_state}
            with self.log.open("a",encoding="utf-8") as handle:
                handle.write(json.dumps(row)+"\n")
                handle.flush()
            for k in ("physical_percent","process_rss_mib","committed_mib","gpu_dedicated_mib",
                      "gpu_shared_all_adapters_mib","gpu_temperature_c","torch_peak_reserved_mib"):
                if row.get(k) is not None:
                    self.peak[k]=max(self.peak.get(k,0),row[k])
            if self.baseline is None:
                self.baseline=row
            self.last_sample=now
            pressure = (mem.percent >= 80 or mem.available < 2560*MIB
                        or (bool(limit) and (committed >= .80*limit or limit-committed < 3072*MIB)))
            hard = mem.percent >= 85 or mem.available < 1536*MIB or (bool(limit) and committed >= .90*limit)
            if self.gpu and "gpu_total_mib" in row:
                spare = row["gpu_total_mib"]-row["gpu_dedicated_mib"]
                pressure |= spare < 1024 or row.get("gpu_temperature_c",0) >= 83
                hard |= spare < 640
            if not hard and not pressure:
                return
            if hard or attempt == 3:
                raise MemoryError(f"Evaluation resource limit at {self.phase}; see {self.log}")
            sleep(1)

    def summary(self):
        return {"baseline":self.baseline, "peak":self.peak, "target_physical_percent":75,
                "elapsed_seconds":monotonic()-self.started, "telemetry":str(self.log)}


def array_sha(path):
    with path.open("rb") as handle:
        h = hashlib.sha256()
        for chunk in iter(lambda:handle.read(1 << 20),b""):
            h.update(chunk)
    return h.hexdigest()


def read_cached_view(folder, identity, shape, dtype):
    """Find a source- and model-pinned view, ignoring corrupt or incomplete generations."""
    for receipt in sorted(folder.glob("*.json"), key=lambda path:path.stat().st_mtime_ns, reverse=True):
        path = receipt.with_suffix(".npy")
        try:
            old = json.loads(receipt.read_bytes())
            if old["identity"] == identity and old["sha256"] == array_sha(path):
                data = np.load(path, mmap_mode="r", allow_pickle=False)
                if data.shape == shape and data.dtype == np.dtype(dtype):
                    return data
        except (KeyError, OSError, ValueError):
            continue
    return None


def cached_view(folder, identity, shape, dtype, fill):
    """Resume a single view with a verified immutable receipt. Unfinished attempts are retained."""
    data = read_cached_view(folder, identity, shape, dtype)
    if data is not None:
        return data
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid4().hex}.npy"
    view = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    fill(view)
    view.flush()
    del view
    with path.open("rb+") as data:
        os.fsync(data.fileno())
    with path.with_suffix(".json").open("x", encoding="utf-8") as receipt:
        json.dump({"identity":identity,"sha256":array_sha(path)},receipt,allow_nan=False)
        receipt.flush()
        os.fsync(receipt.fileno())
    return np.load(path, mmap_mode="r", allow_pickle=False)
