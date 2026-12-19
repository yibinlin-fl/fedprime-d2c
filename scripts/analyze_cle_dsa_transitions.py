"""CPU only. Run from exp/tf-saci: python -B scripts/analyze_cle_dsa_transitions.py --out NEW.json"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedprime.engine.cle_v2_factorial import compute_operator_dsa

R = "rahfl_budget_s1"
X = "cr_btd_s1"
LEVELS = ["C0", "C1", "C2", "C3", "overall"]
RATES = ["error_pct", "CHR_pct", "DHS_pct"]
METRICS = RATES + ["net_pp", "dsa"]
PRIOR = ROOT / "deliverables/cle_hfl_rahfl_budget_s1_20261216"
POLICY = json.loads((ROOT / "experiments/tf_saci/cr_btd_s1.json").read_bytes())
EV = POLICY["evaluation"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, pin=None):
    data = path.read_bytes()
    if pin is not None and digest(data) != pin:
        raise ValueError(f"identity mismatch: {path}")
    return json.loads(data)


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-11)


def dev(folder, old):
    # No pixels, private inputs or other test partitions are needed here.
    m = checked(folder / "manifest.json", EV["manifest_sha256"])
    assert m["mode"] == "historically_exposed_internal_dev"
    def array(name):
        p = folder / (name + ".npy")
        assert digest(p.read_bytes()) == m["files"][name + ".npy"]
        return np.load(p, allow_pickle=False)

    y = array("dev_labels")
    assert len(np.unique(array("dev_source_ids"))) == 1000
    assert m["files"]["dev_source_ids.npy"] == EV["source_ids"]
    assert np.array_equal(np.bincount(y), np.full(10, 100))
    names = m["operators"]
    binding = np.array([[names.index(m["class_operator_map"][str(k)][str(j)])
                         for j in range(10)] for k in range(4)])
    assert old["operator_order"] == names and old["binding_indices"] == binding.tolist()
    assert all(len(set(row)) == 10 for row in binding)
    for key, rel, width in (("clean", "data/gamma09/test_clean/", 1),
                            ("corrupted", "data/gamma09/test_balanced/", 15),
                            ("grid", "evaluation/paired_dsa/", 15)):
        ids = array(rel + "test_source_ids").astype("<i8")
        assert np.array_equal(array(rel + "test_labels"), y[ids])
        cells = ids if width == 1 else ids * width + array(rel + "test_corruption_ids")
        assert np.array_equal(np.sort(cells), np.arange(1000 * width))
        assert digest(cells.astype("<i8").tobytes()) == EV["row_order"][key]
        if key == "grid":
            assert (array(rel + "test_severity_ids") == 3).all()
    return y, binding


def load_predictions(folder, arm, pins, receipts):
    path = folder / "predictions/INFERENCE_RUN.json"
    inf = checked(path, pins.get(path.name))
    assert inf["round"] == (8 if arm == R else 40)
    assert inf["batch_size"] == 64 and inf["fp32_tf32_disabled"] and inf["deterministic"]
    assert {k: v for k, v in inf["environment"].items() if k != "gpu_uuid"} == POLICY["environment_except_uuid"]
    assert inf["dev_manifest_sha256"] == EV["manifest_sha256"]
    if arm in (X, R):
        assert inf["row_order"] == EV["row_order"] and inf["training_seed"] == 1
    else:
        assert inf["acceptance_sha256"] == EV["training_acceptance"]
    outputs = inf["outputs"][arm]
    assert outputs == pins["predictions"]
    receipts[arm] = dict(round=inf["round"], receipt=digest(path.read_bytes()),
                         predictions=outputs, endpoints=inf["model_pins"][arm]["endpoints"])
    arrays = []
    for k in range(4):
        f = path.parent / arm / f"client_{k}.npz"
        assert digest(f.read_bytes()) == outputs[f.name]
        with np.load(f, allow_pickle=False) as a:
            arrays.append((a["grid"], a["clean"].ravel(), a["corrupted"]))
    p, clean, corrupt = map(np.stack, zip(*arrays))
    assert p.shape == (4, 1000, 15, 10) and p.dtype == np.float32
    assert np.isfinite(p).all() and p.min() >= 0 and np.max(abs(p.sum(-1) - 1)) < 1e-5
    return p.astype(float), clean, corrupt


def counts(pred, y, mapping, ref_correct):
    # One row per client/source. Keep repeated references together throughout.
    out = np.zeros((4, 1000, 4), dtype=np.int64)
    for k, ops in enumerate(mapping):
        for c, op in enumerate(ops):
            use = y != c
            refs = np.arange(15) != op
            a = ref_correct[k][:, refs].sum(1)
            target = pred[k, :, op]
            net = 14 * (target == c) - (pred[k][:, refs] == c).sum(1)
            out[k, use] += np.stack((a, a * (target != y), a * (target == c), net), axis=1)[use]
    assert (out[:, :, 0] <= 126).all() and (np.diff(out[:, :, :3], axis=-1) <= 0).all()
    return out


def rates(totals):
    a, b, c = np.moveaxis(totals[..., :3], -1, 0)
    def divide(num, den):
        return np.divide(num, den, out=np.full(num.shape, np.nan), where=den != 0)
    result = np.stack((divide(b, a), divide(c, a), divide(c, b)), axis=-1)
    ok = b > 0
    close(result[..., 1][ok], (result[..., 0] * result[..., 2])[ok])
    return 100 * result


def finite(v):
    return float(v) if np.isfinite(v) else None


def transfer(totals, n):
    a, b, c = map(int, totals[:3])
    return dict(A=a, B=b, C=c, pairs=n, coverage_pct=100*a/n,
                **dict(zip(RATES, map(finite, rates(totals)))))


def aggregate(cube, w):
    # First draw is the exact original sample; remaining rows are frozen paired draws.
    sums = (w @ cube.reshape(4, 1000, -1)).round()
    sums = np.concatenate([sums, sums.sum(0, keepdims=True)])
    data = {}
    for idx, name in enumerate(LEVELS):
        data[name] = transfer(sums[idx, 0], 504000 if idx == 4 else 126000)
    data["client_macro"] = {r: float(np.mean([data[k][r] for k in LEVELS[:4]]))
                            if all(data[k][r] is not None for k in LEVELS[:4]) else None
                            for r in RATES}
    return data, rates(sums), sums[..., 3] * 100 / np.array([126000]*4 + [504000])[:, None]


def describe(p, clean, corrupt, y, mapping, formal, w, cache):
    pred = p.argmax(-1)
    correct = pred == y[None, :, None]
    cube = counts(pred, y, mapping, correct)
    data, ratios, net = aggregate(cube, w)
    dsa = compute_operator_dsa(p, y, mapping)
    close(dsa.pooled, formal["dsa"])
    close(dsa.client, formal["dsa_by_client"])
    for idx, name in enumerate(LEVELS):
        s = slice(None) if idx == 4 else slice(idx, idx+1)
        a = p[s]
        e = dsa.source_effects[s]
        e = e[np.isfinite(e)]
        assert e.size == 9000 * len(a)
        hit = pred[s] == y[None, :, None]
        cells = np.array([corrupt[s][:, y == j].mean((0, 1)) * 100 for j in range(10)])
        utility = dict(clean=clean[s].mean()*100, corrupted=corrupt[s].mean()*100,
                       mixed=(clean[s].mean()+corrupt[s].mean())*50, operator_grid=hit.mean()*100,
                       wcca=cells.min(), cfg=np.ptp(cells, axis=1).mean())
        for metric, value in utility.items():
            if metric in ("wcca", "cfg"):
                expected = formal[metric] if idx == 4 else formal["per_client_groups"][idx][metric]
            else:
                record = formal[metric]
                expected = record["pooled"] if idx == 4 else record.get("clients", record.get("client"))[idx]
            close(value, expected)
        data[name].update(utility, dsa=e.mean(), positive_pct=100*(e > 0).mean(),
                          median=np.median(e), p95=np.quantile(e, .95), net_pp=net[idx, 0],
                          confidence=a.max(-1).mean(), entropy_nat=-(a*np.log(a.clip(min=1e-300))).sum(-1).mean())
    data["overall"]["mixed_by_class"] = [formal["mixed_by_class"][str(j)]["pooled"] for j in range(10)]
    data["overall"]["worst_cell"] = formal["wcca_tail"]["worst_cell"]
    ds = np.vstack([cache[1], cache[0]])
    assert ds.shape == (5, 2000)
    ds = np.column_stack([np.r_[dsa.client, dsa.pooled], ds])
    return data, np.concatenate([ratios, net[..., None], ds[..., None]], axis=-1), correct, cube


def contrasts(left, right, keys):
    diff = left - right
    out = {}
    for level, matrix in zip(LEVELS, diff):
        out[level] = {}
        for key, values in zip(keys, matrix.T):
            draws = values[1:][np.isfinite(values[1:])]
            interval = np.quantile(draws, [.025, .975]).tolist() if len(draws) else None
            out[level][key] = dict(delta=finite(values[0]), ci95=interval, valid_draws=len(draws))
    return out


def main(workspace, storage):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    base = storage / "phase3a_cloud_eval_20261212/analysis_seed1"
    budget = storage / "rahfl_budget_s1_20261216/analysis"
    btd = storage / "cr_btd_s1_20261218/analysis/formal"
    prior = checked(ROOT / "deliverables/cle_hfl_cr_btd_20261218/CR_BTD_S1_EVIDENCE.json")
    pins = {Path(r["path"]).name: r["sha256"] for r in prior["inputs_and_outputs"]}
    audit = checked(PRIOR / "BUDGET_S1_EVIDENCE.json", pins["BUDGET_S1_EVIDENCE.json"])
    pins.update({Path(r["path"]).name: r["sha256"] for r in audit["stats"]})
    old = checked(PRIOR / "GRID_DSA_DIAGNOSTIC.json", pins["GRID_DSA_DIAGNOSTIC.json"])
    y, binding = dev(workspace / "local_runs/tf_saci_cc_mix_stage1_20261201/internal_dev", old)
    settings = dict(source_manifest=EV["manifest_sha256"], source_ids=EV["source_ids"],
                    row_order=EV["row_order"], operators=old["operator_order"], binding=binding.tolist(),
                    severity=3, environment_except_uuid=POLICY["environment_except_uuid"],
                    batch=64, fp32=True, tf32=False, deterministic=True, training_seed=1,
                    scope="Map2 Internal Dev only; HOLD_DEV_PROVENANCE; descriptive, no new decision")
    results, reps, correct, receipts, probs = {}, {}, {}, {}, {}
    evidence = {}
    for root, arms, scores, draws in (
        (base, ("m0", "m1", "m2"), "stats/PHASE3A_DEV_RESULTS.json", "stats/PHASE3A_SOURCE_BOOTSTRAP_DRAWS.npz"),
        (budget, (R,), "BUDGET_RESULTS.json", "BUDGET_DRAWS.npz"),
        (btd, (X,), "BTD_RESULTS.json", "BTD_DRAWS.npz"),
    ):
        path = root / draws
        expected = EV["draws_file_sha256"] if root == base else pins[draws]
        assert digest(path.read_bytes()) == expected
        score_pin = EV["results_sha256"] if root == base else pins[scores]
        formal = checked(root / scores, score_pin)
        evidence[draws] = expected
        evidence[scores] = score_pin
        with np.load(path, allow_pickle=False) as cache:
            weights = cache["source_multiplicities"]
            if root == base:
                assert weights.dtype == np.uint16 and weights.shape == (2000, 1000)
                assert (weights.sum(1) == 1000).all()
                original = weights
                w = np.vstack([np.ones(1000), weights])
            else:
                assert np.array_equal(original, weights)
            for arm in arms:
                pin = (prior["technical_evidence"] if arm == X else old["input"][arm])
                target = {"predictions": pin["predictions"]}
                if arm != X:
                    target["INFERENCE_RUN.json"] = pin["receipt"]
                p, clean, corrupt = load_predictions(root, arm, target, receipts)
                ds = cache[arm+"_dsa"], cache[arm+"_dsa_clients"]
                row, rep, ok, cube = describe(p, clean, corrupt, y, binding, formal["arms"][arm], w, ds)
                if arm == X:
                    close(rep[4, 1:, 3], cache[arm+"_top1_pp"])
                if arm != X:
                    for level in LEVELS:
                        ref = old["methods"][arm][level]["directional"]
                        close(row[level]["net_pp"], 100 * ref["top1_net"])
                        close(row[level]["positive_pct"], 100 * ref["positive"])
                else:
                    close(row["overall"]["net_pp"], formal["grid_diagnostics"][X]["net_pp"])
                    close(reps["m2"][4, 1:, 3], cache["m2_top1_pp"])
                receipts[arm]["source_counts_sha256_i64_le"] = digest(cube.astype("<i8").tobytes())
                results[arm], reps[arm] = row, rep
                if arm in ("m2", R):
                    correct[arm], probs[arm] = ok, p

    both = correct["m2"] & correct[R]
    subset, subreps = {}, {}
    for arm, p in probs.items():
        cube = counts(p.argmax(-1), y, binding, both)
        row, subreps[arm], _ = aggregate(cube, w)
        # Prior diagnostic gave each eligible source equal weight within each operator.
        legacy = np.zeros((4, 10, 2))
        coverage = np.zeros(4, dtype=int)
        for k, ops in enumerate(binding):
            for c, op in enumerate(ops):
                keep = both[k].copy()
                keep[:, op] = False
                n = keep.sum(1)
                eligible = (n > 0) & (y != c)
                coverage[k] += eligible.sum()
                ref = (p[k, :, :, c] * keep).sum(1)[eligible] / n[eligible]
                dst = p[k, eligible, op, :]
                legacy[k, c] = (np.mean(dst[:, c]-ref), np.mean(dst.argmax(1) == c))
        for idx, level in enumerate(LEVELS):
            scope = slice(None) if idx == 4 else slice(idx, idx + 1)
            historical = old["joint"][level]
            assert row[level]["A"] == historical["both_pairs"]
            d, h = legacy[scope].mean((0, 1))
            assert coverage[scope].sum() == historical["eligible_source_ops"]
            close(d, historical["by_arm"][arm]["dsa"])
            close(h, historical["by_arm"][arm]["target_top1"])
            row[level].update(previous_conditional_dsa=d, previous_hierarchical_hit_pct=100*h,
                              eligible_source_ops=historical["eligible_source_ops"],
                              source_ops=historical["source_ops"])
        subset[arm] = row
    subset["m2_minus_budget"] = contrasts(subreps["m2"], subreps[R], RATES)

    comparisons = {a+"-minus-"+b: contrasts(reps[a], reps[b], METRICS)
                   for a, b in (("m2","m0"), ("m2","m1"), ("m2",R), (X,"m2"))}
    return dict(assets=settings, input_sha256=evidence, receipts=receipts,
                bootstrap=dict(**EV["bootstrap"], matrix_hash_u16_le=digest(original.astype("<u2").tobytes()),
                               interval="paired percentile .025/.975, source counts shared across clients & arms",
                               check="all matrices equal; CHR identity checked where defined, point and all draws"),
                definitions=dict(A="reference correct", B="A and target wrong", C="A and target bound class",
                                 error_pct="100 B/A", CHR_pct="100 C/A", DHS_pct="100 C/B",
                                 overall="sum counts first", client_macro="mean of four client rates",
                                 missing="null for undefined ratio; interval uses finite draws",
                                 units="utilities and positive_pct in %, differences in pp except DSA; entropy in nats",
                                 common="A requires BOTH correct on same reference. Previous DSA/hit recomputed with equal source, operator and client weighting, checked against prior diagnostic."),
                arms=results, contrasts=comparisons, common_reference=subset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=ROOT.parents[1])
    parser.add_argument("--storage", type=Path, default=Path("D:/ResearchProjects/FedPRIME-D2C"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = main(args.workspace, args.storage)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
