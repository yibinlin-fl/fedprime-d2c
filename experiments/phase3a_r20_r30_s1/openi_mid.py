"""Phase 3A intermediate checkpoints only. Authorized single S1 R20/R30 evaluation on OpenI."""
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from scripts import openi_phase3a_dev as old

AUTHORIZED = True
PREFIX = "p3a_s1_r20_r30"
GROUPS = [(a, n) for a in ("m0", "m2") for n in (20, 30)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint():
    h = hashlib.sha256()
    for p in (Path(__file__), HERE / "pins.json"):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def validate(q, pins):
    require(q["arms"] == ["m0", "m2"] and q["rounds"] == [20, 30]
            and q["training_seed"] == 1 and q["partition_seed"] == 0 and q["binding_seed"] == 2
            and q["scenario"] == "cle_hfl_v2_moderate_alpha10_rho05_map2_seed0_split0_gamma09",
            "scenario or scope")
    require(q["acceptance_sha256"] == pins["formal"]["acceptance_sha256"]
            and q["dev"]["file"] == old.DEV and q["dev"]["sha256"] == pins["dev_sha256"]
            and q["dev"]["manifest_sha256"] == pins["dev_manifest_sha256"], "Dev or acceptance")
    require(set(q["archives"]) == set(q["arms"]), "archives")
    for arm, arc in q["archives"].items():
        prior = pins["formal"]["models"][arm]
        require(all(arc[k] == prior[k] for k in ("file", "sha256")), "archive pin")
    names = json.loads(old.PROTO.read_bytes())["frozen"]["architectures"]
    rows = q["rows"]
    require(len(rows) == 16 and len({r["output"] for r in rows}) == 16, "missing or duplicate output")
    require(len({r["sha256"] for r in rows}) == 16, "repeated weight")
    for row, (a, n, c) in zip(rows, [(a,n,c) for a,n in GROUPS for c in range(4)], strict=True):
        require((row["arm"], row["round"], row["client"]) == (a,n,c)
                and row["architecture"] == names[c]
                and row["member"] == f"outputs/{a}/checkpoints/round_{n:03}/client_{c}.pt"
                and row["output"] == f"r{n}/{a}/client_{c}.npz", "checkpoint identity")


def contract(code):
    require(code == fingerprint(), "entry or pins changed")
    q = json.loads((HERE / "pins.json").read_bytes())
    pins = old.contract("formal", "exports", q["r40_code_sha256"])
    validate(q, pins)
    return q, pins


def stream_weights(roots, q, consume):
    for arm, arc in q["archives"].items():
        src = old.locate(roots, arc["file"])
        require(src.stat().st_size == arc["bytes"], "archive size")
        old.verify(src, arc["sha256"])
        wanted = {r["member"]:r for r in q["rows"] if r["arm"] == arm}
        seen = set()
        with tarfile.open(src, "r|gz") as tar:
            for member in tar:
                if member.name not in wanted:
                    continue
                require(member.isfile() and member.name not in seen and 0 < member.size <= 64 << 20,
                        "duplicate or unsafe member")
                row = wanted[member.name]
                data = tar.extractfile(member).read()
                require(len(data) == member.size and hashlib.sha256(data).hexdigest() == row["sha256"],
                        "weight digest " + member.name)
                consume(row, data)
                seen.add(member.name)
        require(seen == set(wanted), "missing weights")


def check_views(q, views):
    require(set(views) == {"clean", "corrupted", "grid"}, "Dev views")
    for key, view in views.items():
        cells = view.row_to_source_cell
        digest = hashlib.sha256(cells.astype("<i8").tobytes()).hexdigest()
        require(len(cells) == (1000 if key == "clean" else 15000)
                and q["alignment"][key] == dict(count=len(cells),row_to_source_cell_sha256=digest),
                "Dev mapping " + key)


def run_group(work, views, rows, receipt, bundle):
    import numpy as np
    import torch
    from experiments.tf_saci import stage5a_dev_inference as dev
    arm, n = receipt["arm"], receipt["round"]
    dest = work / arm / f"r{n}"
    (dest / arm).mkdir(parents=True, exist_ok=False)
    mean = torch.tensor([125.3/255.,123./255.,113.9/255.], dtype=torch.float32, device="cuda").view(1,-1,1,1)
    std = torch.tensor([63./255.,62.1/255.,66.7/255.], dtype=torch.float32, device="cuda").view(1,-1,1,1)
    outputs = {}
    started = monotonic()
    for row in rows:
        path = work / arm / row["output"]
        data = (work / "weights" / row["member"]).read_bytes()
        model = dev.load_gpu_model(torch, data, row["architecture"], row["sha256"])
        result = dev.evaluate_client(torch, model, views, 64, mean, std, old.Observer(), probe=False)
        with path.open("xb") as f:
            np.savez_compressed(f, **result)
        outputs[path.name] = old.sha(path)
        del data, model, result
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[mid] {arm} R{n} C{row['client']} complete", flush=True)
    receipt.update(outputs={arm:outputs}, checkpoints=rows, seconds_before_pack=monotonic()-started)
    old.package(dest, bundle, receipt)


def filename(a, n):
    return f"p3a_s1_{a}_r{n}_predictions.tar.gz"


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--mode", choices=["mid_s1"], required=True)
    parser.add_argument("--code_sha256", required=True)
    args = parser.parse_args()
    if not AUTHORIZED or os.name != "posix":
        raise PermissionError("Cloud execution locked")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    ctx = old.prepare_c2net()
    old.require_upload_context(ctx)
    require(getattr(ctx, "dataset_path", None), "no dataset mount")
    roots = [Path(ctx.dataset_path)]
    work = ROOT / "local_runs" / PREFIX
    work.mkdir(parents=True, exist_ok=False)
    log, status = [work / f"{PREFIX}_{s}" for s in ("INFER.log", "STATUS.json")]
    names = [filename(a,n) for a,n in GROUPS] + [log.name, status.name]
    require(len(set(names)) == 6 and not any((Path(ctx.output_path)/x).exists() for x in names),
            "output collision")
    started = monotonic()
    completed = {}
    def save(row, data):
        dest = work / "weights" / row["member"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as handle:
            handle.write(data)
    try:
        with log.open("x", encoding="utf8", buffering=1) as f, redirect_stdout(old.Tee(sys.stdout,f)), redirect_stderr(old.Tee(sys.stderr,f)):
            try:
                q, pins = contract(args.code_sha256)
                stream_weights(roots, q, save)
                views = old.prepare_views(roots, work, pins)
                check_views(q, views)
                env = old.environment(json.loads(old.PROTO.read_bytes())["resources"])
                stable = {k:v for k,v in env.items() if k != "gpu_uuid"}
                key = hashlib.sha256(json.dumps(stable,sort_keys=True).encode()).hexdigest()
                require(key == q["environment_sha256"], "R40 environment differs: " + key)
                import torch
                torch.set_num_threads(1)
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cudnn.benchmark = False
                torch.use_deterministic_algorithms(True)
                print("[mid] verified 16 checkpoints, Dev and V100S", flush=True)
                for a,n in GROUPS:
                    rows = [r for r in q["rows"] if r["arm"] == a and r["round"] == n]
                    bundle = work / filename(a,n)
                    receipt = dict(mode=args.mode, arm=a, round=n, training_seed=1, partition_seed=0,
                                   scenario=q["scenario"], binding_seed=2, code_sha256=args.code_sha256,
                                   r40_code_sha256=q["r40_code_sha256"], acceptance_sha256=q["acceptance_sha256"],
                                   archive=q["archives"][a], dev=q["dev"], alignment=q["alignment"],
                                   dev_manifest_sha256=q["dev"]["manifest_sha256"], environment=env,
                                   environment_sha256=key, batch_size=64, fp32_tf32_disabled=True,
                                   deterministic=True, image_count=124000, scientific_evidence=False)
                    run_group(work, views, rows, receipt, bundle)
                    old.upload(ctx,[bundle])
                    completed[bundle.name] = dict(sha256=old.sha(bundle), bytes=bundle.stat().st_size)
                print("[mid] predictions complete; CPU acceptance pending", flush=True)
            except Exception:
                traceback.print_exc()
                raise
    except Exception as exc:
        old.write(status,dict(status="HOLD", error=type(exc).__name__, upload_calls_returned=completed,
                              scientific_evidence=False, code_sha256=args.code_sha256, log_sha256=old.sha(log)))
        old.upload(ctx,[log,status])
        raise
    old.write(status,dict(status="predictions_pending_cpu", code_sha256=args.code_sha256,
                          environment_sha256=key, upload_calls_returned=completed, image_count=496000,
                          scientific_evidence=False, log_sha256=old.sha(log), seconds_before_status=monotonic()-started))
    old.upload(ctx,[log,status])


if __name__ == "__main__":
    main()
