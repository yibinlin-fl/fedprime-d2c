"""CPU-only paired analysis after an authorized Seed 0 cloud return."""
import argparse
import json
import os
from pathlib import Path
import tarfile

from scripts import openi_m2_s0_dev as job


def validate_run(r, pins, code):
    from .stage5a_recovery import require
    for key, expected in dict(mode=job.MODE, code_sha256=code, round=40, training_seed=0,
                              train=False, batch=64, fp32=True, tf32=False, deterministic=True,
                              dev=pins["dev"], manifest=pins["manifest"], source_ids=pins["source_ids"],
                              row_order=pins["row_order"]).items():
        require(r[key] == expected, f"Wrong {key}")
    env = r["environment"]
    policy = json.loads(job.cloud.PROTO.read_bytes())["resources"]
    require("V100S" in env["gpu_name"] and env["gpu_memory"] >= 31*2**30 and
            env["torch"] == policy["expected_torch"] and env["torchvision"] == policy["expected_torchvision"]
            and env["os"] == "22.04" and env["python"].startswith("3.10."), "Environment mismatch")
    arms = {spec["prefix"] for spec in pins["models"].values()}
    require(set(r["outputs"]) == set(r["models"]) == arms, "Unexpected arm inventory")
    for spec in pins["models"].values():
        arm = spec["prefix"]
        require(any(r["models"][arm] == dict(spec[k], endpoints=spec["endpoints"])
                    for k in ("recovery", "compact")), f"Wrong inputs {arm}")
        require(set(r["outputs"][arm]) == {f"client_{i}.npz" for i in range(4)}, "Client coverage")


def receive(folder, out, pins, code):
    from .stage5a_recovery import digest, read_json, require
    log, status, bundle = [folder / f"{job.PREFIX}_{kind}" for kind in
                           ("INFER.log", "STATUS.json", "predictions.tar.gz")]
    s = read_json(status)
    require(s["status"] == "predictions_pending_cpu" and s["code_sha256"] == code and
            digest(log) == s["log_sha256"] and digest(bundle) == s["predictions_sha256"], "Return mismatch")
    lines = log.read_text(encoding="utf8").splitlines()
    expected = [f"[dev] {pins['models'][arm]['prefix']} C{c} round40 complete"
                for arm in pins["arm_order"] for c in range(4)]
    require([x for x in lines if x.startswith("[dev] ")] == expected and
            "[s0] predictions complete; CPU acceptance pending" in lines, "Incomplete log")
    inventory = {"INFERENCE_RUN.json"} | {f"{spec['prefix']}/client_{c}.npz"
                                        for spec in pins["models"].values() for c in range(4)}
    with tarfile.open(bundle, "r|gz") as archive:
        for item in archive:
            require(item.isfile() and item.name in inventory and 0 < item.size < 4 << 20, "Unexpected member")
            inventory.remove(item.name)
            dest = out / item.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as handle:
                handle.write(archive.extractfile(item).read())
    require(not inventory, "Missing predictions")
    receipt = read_json(out / "INFERENCE_RUN.json")
    validate_run(receipt, pins, code)
    return receipt, {p.name: digest(p) for p in (status, log, bundle)}


def load_scores(root, key, receipt):
    import numpy as np
    from .stage5a_recovery import require
    from .stage5a_dev_metrics import active_scores
    prob, clean, corrupt = active_scores(root, key, receipt)
    require(prob.shape == (4, 1000, 15, 10) and prob.dtype == np.float32 and
            np.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1 and
            np.allclose(prob.sum(-1), 1, rtol=0, atol=1e-5), "Invalid Grid probabilities")
    require(clean.shape == (4, 1000) and corrupt.shape == (4, 1000, 15) and
            clean.dtype == corrupt.dtype == np.bool_, "Invalid correctness masks")
    return prob, clean, corrupt


def shared_draws(pins):
    import numpy as np
    rng = np.random.default_rng(pins["seed"])
    return np.stack([np.bincount(rng.integers(1000, size=1000), minlength=1000)
                     for _ in range(pins["source_draws"])]).astype(float)


def historical(workspace, pins, draws):
    from .stage5a_recovery import digest, read_json, require
    import numpy as np
    folder = workspace / "local_runs/tf_saci_cross_client_phase2b_20261211"
    path = folder / "internal_dev_recovered/PHASE2B_DEV_RESULTS.json"
    require(digest(path) == pins["history_result"], "Historical result hash")
    old = read_json(path)
    train = folder / "PHASE2B_TRAINING_ACCEPTANCE.json"
    inf = old["inference"]
    require(inf["acceptance_sha256"] == pins["acceptance"] == digest(train) and
            read_json(train)["training_arms"]["m2"]["checkpoints_sha256"]["40"] ==
            pins["models"]["m2"]["endpoints"], "Historical endpoint mismatch")
    require(inf["dev_manifest_sha256"] == pins["manifest"] and inf["batch_size"] == 64 and
            inf["fp32_tf32_disabled"] and "RTX 3050" in inf["gpu"], "Historical evaluation mismatch")
    saved = path.with_name("PHASE2B_SOURCE_BOOTSTRAP_DRAWS.npz")
    require(digest(saved) == old["bootstrap_draws_sha256"], "Historical draws changed")
    with np.load(saved, allow_pickle=False) as cache:
        require(np.array_equal(cache["source_multiplicities"], draws), "Source resampling drift")
    return old, load_scores(folder / "internal_dev", "m2", inf)


def bridge(now, baseline, current_row, old):
    import numpy as np
    from .ssa_mixstyle_evaluate import METRICS, pooled, per_client
    clients = []
    for c in range(4):
        p, q = now[0][c], baseline[0][c]
        err = np.abs(p.astype(float) - q)
        flips = (p.argmax(-1) != q.argmax(-1))
        clients.append(dict(client=c, grid_argmax_agreement=float(1-flips.mean()),
                            grid_class_changes=int(flips.sum()), mean_abs_prob=float(err.mean()),
                            max_abs_prob=float(err.max()), p99_abs_prob=float(np.quantile(err, .99)),
                            clean_hit_changes=int((now[1][c] != baseline[1][c]).sum()),
                            corrupted_hit_changes=int((now[2][c] != baseline[2][c]).sum())))
    ref = old["arms"]["m2"]
    return dict(scope="M2 S0 cloud minus historical RTX 3050 only, no equivalence threshold",
                history_gpu=old["inference"]["gpu"], history_torch=old["inference"]["torch"],
                clients=clients, grid_argmax_agreement=float(np.mean([r["grid_argmax_agreement"] for r in clients])),
                metrics={k: dict(local=pooled(ref, k), cloud=pooled(current_row, k),
                                 delta=pooled(current_row, k)-pooled(ref, k),
                                 client_delta=(np.asarray(per_client(current_row)[k])-per_client(ref)[k]).tolist())
                         for k in METRICS})


def analyze(workspace, folder, out):
    import numpy as np
    from fedprime.utils.eval_resume import EvaluationGuard
    from .stage5a_dev_inference import load_dev
    from .stage5a_dev_metrics import score, compare
    from .stage5a_recovery import digest, write_json, require
    from .ssa_mixstyle_evaluate import METRICS
    code = job.fingerprint()
    pins = job.contract(code)
    out.mkdir(parents=True, exist_ok=False)
    guard = EvaluationGuard(out / "CPU.jsonl", gpu=False)
    guard.set_phase("return")
    cache = out / "predictions"
    receipt, verified = receive(folder, cache, pins, code)
    labels, names, binding, views, manifest = load_dev(workspace, verify_files=True)
    require(digest(manifest) == pins["manifest"], "Manifest mismatch")
    job.check_order(views, pins)
    del views
    draws = shared_draws(pins)
    draws.flags.writeable = False
    raw = {"source_multiplicities": draws.astype(np.uint16)}
    results = {}
    for arm in pins["arm_order"]:
        guard.set_phase(arm)
        pred = load_scores(cache, pins["models"][arm]["prefix"], receipt)
        results[arm] = score(*pred, labels, names, binding, draws, guard, draw_block=64)
        row, totals, clients = results[arm]
        for metric in METRICS:
            raw[f"{arm}_{metric}"] = totals[metric]
            raw[f"{arm}_{metric}_clients"] = np.stack([client[metric] for client in clients])
        if arm == "m2":
            old, base = historical(workspace, pins, draws)
            comparison = bridge(pred, base, row, old)
            del base
        del pred
    pair, _ = compare(results, "m2", "rahfl")
    for k in METRICS:
        for suffix in ("", "_clients"):
            key = k + suffix
            raw["delta_" + key] = raw["m2_" + key] - raw["rahfl_" + key]
    require(all(np.isfinite(x).all() for x in raw.values()), "Nonfinite bootstrap")
    path = out / "PAIRED_DRAWS.npz"
    with path.open("xb") as handle:
        np.savez_compressed(handle, **raw)
    write_json(out / "S0_RESULTS.json", dict(
        scope="Historical endpoints only", dev_provenance="HOLD_DEV_PROVENANCE",
        inputs=pins, run=digest(cache / "INFERENCE_RUN.json"), returns=verified, resources=guard.summary(),
        arms={arm: x[0] for arm, x in results.items()}, m2_minus_rahfl=pair, bridge=comparison,
        paired_draws_sha256=digest(path), decision="AWAIT_JOINT_REVIEW"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "returns", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    analyze(args.workspace.resolve(), args.returns.resolve(), args.output.resolve())
