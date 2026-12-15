'Read-only inputs. Creates a new replay folder and refuses to overwrite. Run from the experiment worktree with Python 3.11+ and NumPy. No model imports.'
from pathlib import Path
import csv
import hashlib
import io
import json
import subprocess
import tarfile

import numpy as np

W = Path.cwd()
C = W.parents[1]
D = Path('D:/ResearchProjects/FedPRIME-D2C')
X = D / 'phase3b_20261214'
Y = D / 'm2_convergence_20261216' / 'replay'
S = Path('docs/research/status')
E = Path('experiments/tf_saci')
r = S / 'CLE_AXIS2_RAHFL_RECOVERY_2026_11_08_ZH.md'


def j(p):
    return json.loads(Path(p).read_bytes())


def rd(p):
    return Path(p).read_text('utf-8-sig')


def write(p, t):
    Path(p).write_bytes(t.encode('utf8'))


def save(p, x):
    write(p, json.dumps(x, ensure_ascii=False, indent=2) + '\n')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

L = C / 'local_runs'
O = C / 'outputs/openi_downloads'
P = L / 'tf_saci_cross_client_phase2a_20261210'
Q = L / 'tf_saci_cross_client_phase2b_20261211'
H = O / 'main_axis2_rahfl_formal_s0_20261104'
G = O / 'main_axis2_aughfl_formal_s0_20261104'
R2 = S / 'CLE_AXIS2_AUGHFL_FORMAL_2026_11_08_ZH.md'
F = j(X / 'analysis/FIT_AUDIT.json')
old = '0323f1b4bce13c8f0ff94d142ae2b63cc86098f5'
Z = L / 'tf_saci_cross_client_phase3a_20261211'
I = P / 'full_acceptance_20261210'
K = H / 'local_recovery_20261108'
A = G / 'cle_v2_moderate_aughfl_fidelity_formal_outputs.tar.gz'
T = H / 'cle_v2_moderate_rahfl_fidelity_formal_recovery_outputs.tar.gz'
RA = K / 'outputs/cle_v2_moderate_rahfl_fidelity_trainseed0'
AU = L / 'reference_sources/AugHFL'
UP = C / 'RAHFL-master'
MM = L / 'tf_saci_gate1_pilot_20261125/training_input'
AA = L / 'cle_v2_moderate_alpha10_rho05/cle_hfl_v2_moderate_alpha10_rho05_map2_seed0_split0'
J = j(Z / 'PHASE3A_TRAINING_ACCEPTANCE.json')
if not __debug__:
    raise RuntimeError('Assertions required')
Y.mkdir(parents=True, exist_ok=False)


def pin(p):
    p = Path(p)
    return dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size)


def check(p, expected):
    assert sha(p) == expected, (p, expected)



# A. Compare reliable columns only, with fractional credit for ties.


def getnp(p):
    with np.load(p, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}

cache = j(I / 'PHASE2A_CACHE_RECEIPT.json')
br = j(X / 'inputs/B3_RECEIPT.json')
B = j(Q / 'PHASE2B_TRAINING_ACCEPTANCE.json')
index = j('deliverables/cle_hfl_phase3b_20261214/PHASE3B_EVIDENCE_INDEX.json')
for row in index['raw_evidence']:
    if Path(row['path']).name in ['FIT_AUDIT.json', 'B3_RECEIPT.json', 'PHASE3B_RESULTS.json', 'PHASE3A_TRAINING_ACCEPTANCE.json', 'permutation.json']:
        check(row['path'], row['sha256'])
check(I / 'PHASE2A_INPUT_FINGERPRINTS.json', br['input_fingerprints_sha256'])
check(X / 'inputs/phase3b_b3_graph_bias.tar.gz', j(X / 'PHASE3B_EXECUTION_RECEIPT.json')['bias_sha256'])
check(Q / 'tf_saci_phase2b_frozen_bias.tar.gz', J['training_arms']['m2']['runtime']['bias_archive_sha256'])


def members(p):
    with tarfile.open(p) as t:
        return {m.name: hashlib.sha256(t.extractfile(m).read()).hexdigest() for m in t if m.isfile() and m.name.endswith('.npz')}

side = members(Q / 'tf_saci_phase2b_frozen_bias.tar.gz')
side.update(members(X / 'inputs/phase3b_b3_graph_bias.tar.gz'))


def stats(x, y, ok):
    margins = []
    rms = []
    ranks = []
    top = []
    bottom = []
    ties = []
    chance = []
    for row, c, m in zip(x, y, ok):
        a = row[m]
        b = row[c]
        n = len(a)
        eq = (a == b).sum()
        margins.append(float(b - (a.sum() - b) / (n - 1)))
        rms.append(float(np.sqrt(np.mean(a * a))))
        ranks.append(float(1 + (a > b).sum() + (eq - 1) / 2))
        ties.append(eq > 1)
        top.append(float((a.max() == b) / eq))
        bottom.append(float((a.min() == b) / eq))
        chance.append(1 / n)

    def ba(v):
        return float(np.mean([np.mean(np.asarray(v)[y == l]) for l in np.unique(y)]))
    m = np.array(margins)
    return dict(
        n=len(m),
        class_counts=np.bincount(y, minlength=10).tolist(),
        mean=float(m.mean()),
        q05_q25_median_q75_q95=np.quantile(m, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
        positive=float((m > 0).mean()),
        negative=float((m < 0).mean()),
        zero=int((m == 0).sum()),
        true_class_ties=int(sum(ties)),
        rank_mean=float(np.mean(ranks)),
        rank_median=float(np.median(ranks)),
        max_BA=ba(top),
        min_BA=ba(bottom),
        chance_BA=ba(chance),
        supported_rms=float(np.sqrt(np.mean(x[ok] ** 2))),
        corr_margin_row_rms=float(np.corrcoef(m, rms)[0, 1]) if np.std(m) * np.std(rms) > 0 else None,
    )

diag = {}
spl = getnp(next((MM / 'splits').glob('*.npz')))
for c in range(4):
    k = str(c)
    u = F['input_pins'][k]
    for src in ('fit_features', 'original_oof'):
        check(u[src], u[src + '_sha256'])
    a = getnp(u['fit_features'])
    z = getnp(u['original_oof'])
    y, rows, fold = (a['labels'], a['rows'], a['fold'])
    assert np.array_equal(rows, spl[f'client_{c}_fit'])
    assert np.array_equal(np.unique(fold), np.arange(5))
    root = AA / f'data/gamma09/client_{c}'
    ref = dict(source_ids=a['sources'], sample_ids=rows, labels=y, fold=fold)
    assert len(set(rows)) == len(rows) and len(set(a['sources'])) == len(y)
    for key, col in [('labels', y), ('source_indices', a['sources']), ('corruption_ids', a['operator']), ('severity_ids', a['severity']), ('is_corrupted', a['severity'] > 0)]:
        assert np.array_equal(np.load(root / ('train_' + key + '.npy'))[rows], col)
    assert all((np.array_equal(z[n], v) for n, v in ref.items()))
    active = np.zeros((len(y), 10), bool)
    folds = []
    for f in range(5):
        counts = np.bincount(y[fold != f], minlength=10)
        assert counts.tolist() == F['graph_counts'][f][c]
        nodes = np.flatnonzero(counts >= 20).tolist()
        assert nodes == F['graph'][c]['nodes']
        active[fold == f] = counts >= 20
        folds.append(dict(fold=f, nodes=nodes, counts=counts.tolist()))
    valid = active[np.arange(len(y)), y]
    enough = active.sum(1) >= 2
    ce = ~valid
    result = diag[k] = dict(
        input=u,
        folds=folds,
        unreliable_true=int(ce.sum()),
        ce_fallback=int(ce.sum()),
        insufficient=int((~enough).sum()),
        missing_cells=int((~active).sum()),
        arms={},
    )
    for arm in ['m1', 'm2', 'b3_graph']:
        path = f'{arm}/client_{c}.npz'
        p = (I if arm != 'b3_graph' else X / 'inputs') / path
        sig = (br if arm == 'b3_graph' else cache)['caches'][path]['sha256']
        check(p, sig)
        assert [v for t, v in side.items() if t.endswith(path)] == [sig]
        if arm != 'b3_graph':
            check(Z / 'sidecar' / path, sig)
            for train in (B, J):
                assert train['training_arms'][arm]['runtime']['loaded_bias_sha256'][path]['sha256'] == sig
        b = getnp(p)
        assert str(b['arm']) == arm and int(b['client_id']) == c
        assert all((np.array_equal(b[n], v) for n, v in ref.items())) and np.array_equal(active, b['active'])
        x = b['bias'].astype(float)
        fact = F['clients'][k]['arms'][arm]
        assert np.isfinite(x).all() and (not x[ce].any()) and (not x[~active].any()) and (fact['fallback'] == ce.sum())
        out = result['arms'][arm] = dict(cache=pin(p))
        for name, mask in [('clean', a['severity'] == 0), ('corrupted', a['severity'] > 0)]:
            keep = valid & enough & mask
            d = stats(x[keep], y[keep], active[keep])
            d.update(fallback=int((ce & mask).sum()), legacy_rms=float(np.sqrt(np.mean(x[mask] ** 2))))
            assert abs(d['legacy_rms'] - fact[name + '_final_rms']) < 1e-10
            out[name] = d
save(Y / 'FIT_MARGIN.json', diag)
print('fit done')



# B. Inspect receipts, stream checkpoints for hashing and read NPZ field names only.
loc = 'fedprime/methods/local_rahfl.py'
asy = 'fedprime/methods/rahfl_asymhfl.py'
bas = 'fedprime/communication/baselines.py'
tr = 'fedprime/engine/trainer.py'


def devmeta():
    with tarfile.open(j(X / 'PHASE3B_EXECUTION_RECEIPT.json')['inputs'][-1]['path']) as t:
        for p in t:
            if p.name.endswith('manifest.json'):
                return json.load(t.extractfile(p))


def asset_pin(p):
    p = Path(p)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p))

B = j(Q / 'PHASE2B_TRAINING_ACCEPTANCE.json')


def h(b):
    return hashlib.sha256(b).hexdigest()


def scan(p, old_run=False):
    vals = {}
    hs = {}
    area = {}
    with tarfile.open(p, mode='r|gz', bufsize=1024 * 512) as t:
        for m in t:
            if not m.isfile():
                continue
            name = m.name
            leaf = Path(name).name
            if leaf not in ['metrics.csv', 'local_batch_trace.jsonl', 'config.resolved.json', 'RUN_TIMING.json', 'RUN_STARTED.json', 'RESULT_SUMMARY.json', 'MODERATE_PREDICTIONS.npz', 'PROGRESS.json', 'LOADED_INITIALIZATION.json'] and (not (old_run and (name.endswith('.pt') or name.startswith('configs/')))):
                continue
            f = t.extractfile(m)
            if name.endswith('.pt'):
                area[name] = {'bytes': m.size, 'sha256': hashlib.file_digest(f, 'sha256').hexdigest()}
                continue
            data = f.read()
            hs[name] = h(data)
            vals[leaf] = data
    return (vals, hs, area)


def metrics(t, aug=False):
    rows = list(csv.DictReader(t.decode('utf8').splitlines()))
    assert [int(l['round']) for l in rows] == list(range(40))
    routes = np.array([[float(l['routing_acc_c' + str(c)]) for c in range(4)] for l in rows])
    teacher = routes[:, :, None] <= routes[:, None, :]
    teacher[:, range(4), range(4)] = False
    return dict(
        seconds=sum((float(l['round_seconds']) for l in rows)),
        peak_MiB=max((float(l['peak_cuda_memory_mb']) for l in rows)),
        student_bw_per_client=[160] * 4 if aug else (teacher.any(axis=2).sum(0) * 4).tolist(),
        edges_per_receiver=[480] * 4 if aug else (teacher.sum((0, 2)) * 4).tolist(),
        public_bw_derivation='code and recorded routing scores; not instrumented backward',
    )


def labels(b):
    traces = [json.loads(l) for l in b.splitlines()]
    return {(a['client'], a['round']): a['label_sha256'].lower() for a in traces}

m = j(AA / 'manifest.json')
u = j(MM / 'TRAINING_INPUT.json')
d = devmeta()
assert d['moderate_manifest_sha256'] == sha(AA / 'manifest.json') == u['package_manifest_sha256']
audit = next(AA.parent.glob('*.audit.json'))
proof = j(audit)
a0 = asset_pin(proof['archive'])
assert a0['sha256'] == proof['sha256'].lower()
out = dict(
    archive=a0,
    common_input={},
    training={},
    dev=dict(mode=d['mode'], grid_files_match={k: v['sha256'].lower() == d['files']['evaluation/paired_dsa/' + k] for k, v in m['evaluation']['paired_dsa'].items()}, source_counts_old=m['evaluation']['source_class_counts'], source_counts_dev=d['dev_class_support'], binding_equal=m['class_operator_map'] == d['class_operator_map'], operators_equal=m['operators'] == d['operators'], grid_severity=[m['evaluation']['severity'], d['dev_selection']['grid_severity']], old_rng=m['evaluation']['seed'], dev_selection=d['dev_selection'], rng=d['corruption_rng_seed'], manifest=d['moderate_manifest_sha256']),
)
for k, v in u['files'].items():
    if k.startswith('cache/'):
        continue
    p = AA / k.replace('private/', 'data/gamma09/')
    if k.startswith('private/'):
        a = m['conditions']['gamma09']['clients'][k.split('/')[1][-1]][p.name]
    elif 'initial_states' in k:
        a = m['initialization']['models'][p.stem[-1]]
    elif 'public' in k:
        a = m['public']
    else:
        a = m['strict_split']
    check(p, a['sha256'].lower())
    check(MM / k, v)
    out['common_input'][k] = dict(s0_legacy=a['sha256'].lower(), current=v, same=v == a['sha256'].lower())
    if k.startswith('initial_states/'):
        z = Z / 'initialization' / p.name
        check(z, j(z.parent / 'manifest.json')['clients'][z.stem[-1]]['sha256'])
        out['common_input'][k]['s1'] = sha(z)
pub = j(E / 'STAGE5A_PROTOCOL.json')
ids = np.random.default_rng(0).choice(np.arange(50000), size=5000, replace=False).astype('<i8')
assert pub['public_membership_seed'] == 0 and h(ids.tobytes()) == pub['public_membership_sha256']
out['public_membership_reconstruction'] = h(ids.tobytes())
traces = {}
for arm, arc, folder, report in [('rahfl', T, H, r), ('aughfl', A, G, R2)]:
    arcinfo = asset_pin(arc)
    assert arcinfo['sha256'] in rd(report).lower()
    val, hs, area = scan(arc, True)
    ident = json.loads(val['RUN_STARTED.json'])['identity']
    assert ident['input_sha256'] == a0['sha256']
    conf = json.loads(val['config.resolved.json'])
    key = arm + '_fidelity'
    assert h(val[key + '.json']) == json.loads(val['CONTRACT_' + key + '.json'])['records'][key]['sha256'].lower()
    assert j(folder / 'RUN_TIMING.json') == json.loads(val['RUN_TIMING.json'])
    log = next(folder.glob('*log.txt'))
    tx = log.read_text('utf8', errors='replace')
    if arm == 'rahfl':
        for n in ['RESULT_SUMMARY.json', 'MODERATE_PREDICTIONS.npz']:
            val[n] = (K / 'analysis' / n).read_bytes()
        for c in range(4):
            p = RA / f'checkpoints/client_{c}.pt'
            assert [v['sha256'] for n, v in area.items() if n.endswith('/checkpoints/' + p.name)] == [sha(p)]
        assert h(val['MODERATE_PREDICTIONS.npz']) in rd(report).lower()
        assert h(val['RESULT_SUMMARY.json']) in rd(report).lower()
    with np.load(io.BytesIO(val['MODERATE_PREDICTIONS.npz']), allow_pickle=False) as pred:
        keys = pred.files
    a = json.loads(val['RESULT_SUMMARY.json'])['rows'][key]
    traces[arm] = labels(val['local_batch_trace.jsonl'])
    out['training'][arm] = dict(
        archive=arcinfo,
        files=hs,
        checkpoint_members=area,
        run=ident,
        config=conf,
        log=asset_pin(log),
        round_upload_lines=[l[:220] for l in tx.splitlines() if 'Copied' in l and 'progress_round_' in l][:6],
        routing_lines=tx.count('[routing] audit accuracies'),
        init_log_lines=tx.count('[checkpoint] loaded client='),
        public_fallback='Falling back to direct' in tx,
        timing=j(folder / 'RUN_TIMING.json'),
        metrics=metrics(val['metrics.csv'], arm == 'aughfl'),
        prediction_digest=h(val['MODERATE_PREDICTIONS.npz']),
        npz_keys=keys,
        summary_digest=h(val['RESULT_SUMMARY.json']),
        historical_only={k: v if k == 'pooled_dsa' else v['pooled'] for k, v in a.items() if k in ['pooled_dsa', 'operator_grid_accuracy', 'clean_accuracy', 'corrupted_balanced_accuracy', 'rho05_mixed_accuracy']},
    )
for nm, record in [('m2s0', B['training_arms']['m2']), *[(k + 's1', v) for k, v in J['training_arms'].items()]]:
    p = Path(record['archive'])
    check(p, record['archive_sha256'])
    vals, fs, _ = scan(p)
    for k in ['metrics.csv', 'local_batch_trace.jsonl', 'config.resolved.json', 'LOADED_INITIALIZATION.json']:
        assert h(vals[k]) == record['runtime']['artifacts_sha256'][k]
    run = record['runtime']
    traces[nm] = labels(vals['local_batch_trace.jsonl'])
    out['training'][nm] = dict(
        archive=asset_pin(p),
        elapsed=run['elapsed_before_pack_seconds'],
        metrics=metrics(vals['metrics.csv']),
        environment=run['environment'],
        actual=run['actual_compute'],
        checkpoint40=record['checkpoints_sha256']['40'],
        loaded_init=h(vals['LOADED_INITIALIZATION.json']),
        config=json.loads(vals['config.resolved.json']),
        trace=record['pairing_sha256'],
    )
out['first_label_match_to_R'] = {k: sum((t.get(q) == v for q, v in traces['rahfl'].items())) for k, t in traces.items()}
out['hashes'] = [asset_pin(p) for p in [r, R2, AA / 'manifest.json', MM / 'TRAINING_INPUT.json', Z / 'PHASE3A_TRAINING_ACCEPTANCE.json', Q / 'PHASE2B_TRAINING_ACCEPTANCE.json', Q / 'internal_dev_recovered/PHASE2B_DEV_RESULTS.json', X / 'analysis/formal_stats/PHASE3B_RESULTS.json', X / 'analysis/FIT_AUDIT.json', X / 'inputs/B3_RECEIPT.json', I / 'PHASE2A_CACHE_RECEIPT.json', I / 'PHASE2A_BIAS_STATISTICS.json', C / 'RAHFL.pdf', AU / 'HHF/AugHFL.py', UP / 'HHF/RAHFL.py']]
out['code'] = {p: {rev: h(subprocess.check_output(['git', 'show', rev + ':' + p])) for rev in [old, '99e3f3e']} for p in [loc, asy, bas, 'fedprime/data/loaders.py', 'fedprime/communication/public_logits.py', 'fedprime/engine/cle_v2_factorial.py', 'scripts/analyze_cle_v2_moderate.py', 'RAHFL-master/loss.py', *['RAHFL-master/Network/Models_Def/' + n + '.py' for n in ('resnet', 'shufflenet', 'mobilnet_v2')]]}
save(Y / 'STRONG_BASELINES.json', out)
print('assets done')


# C. Analytical cost model based on the four frozen architectures.
t=j(Y/'STRONG_BASELINES.json')['training']
diag=j(Y/'FIT_MARGIN.json')


def conv(n,x,y,k=1,g=1):
    return n*n*x*y*k*k//g


def backbone(c):
    n=32
    if c<2:
        x=64
        first=mac=conv(n,3,x,3)
        for y,rep in zip([64,128,256,512],[1+c,1,1,1]):
            for _ in range(rep):
                if x!=y:
                    n//=2
                    mac+=conv(n,x,y)
                mac+=conv(n,x,y,3)+conv(n,y,y,3)
                x=y
    elif c==2:
        x=24
        first=mac=conv(n,3,x)
        for y,rep in zip([200,400,800],[4,8,4]):
            for r in range(rep):
                out=y-x if r==0 else y
                mid=out//4
                mac+=conv(n,x,mid,1,1 if x==24 else 2)
                if r==0:n//=2
                mac+=conv(n,mid,mid,3,mid)+conv(n,mid,out,1,2)
                x=y
    else:
        x=32
        first=mac=conv(n,3,x,3)
        for mul,y,rep,step in [(1,16,1,1),(6,24,2,1),(6,32,3,2),(6,64,4,2),(6,96,3,1),(6,160,3,2),(6,320,1,1)]:
            for r in range(rep):
                mid=mul*x
                mac+=conv(n,x,mid)
                if r==0 and step==2:n//=2
                elif x!=y:mac+=conv(n,x,y)
                mac+=conv(n,mid,mid,3,mid)+conv(n,mid,y)
                x=y
        mac+=conv(n,x,1280)
        x=1280
    assert n==4
    return dict(backbone=mac,full=mac+x*10+x*1024+2*1024**2,backbone_grad=2*mac-first,
                logits_grad=2*(mac+x*10)-first,width=x)
shapes=list(map(backbone,range(4)))
matrix={}
for arm,row in t.items():
    aug=arm=='aughfl'
    rah=arm=='rahfl'
    mv=aug or rah
    m=row['metrics']
    clients=[]
    for c,sp in enumerate(shapes):
        full,bb,df,db=[sp[k] for k in ('full','backbone','logits_grad','backbone_grad')]
        count=163840
        views=3 if mv else 1
        back=m['student_bw_per_client'][c]
        audit=0 if aug else [1499,1500,1504,1502][c]*40
        # Eight B^2 D dot products per example-batch unit B^2 D for DCL's three matrices.
        # Forward 4+2+2, backward 8+0+4 (weak similarity target detached).
        dcl_unit=64*64*sp['width']*2560 if rah else 0
        cost=dict(private_f=count*(views*full+rah*3*bb),private_b=count*(views*df+rah*3*db),
                  dcl_f=8*dcl_unit,dcl_b=12*dcl_unit,public_f=160*128*(3 if aug else 2)*full,
                  public_b=back*128*(3 if aug else 1)*df,routing_f=audit*full)
        clients.append(dict(client=c,mac=cost,core_flops=2*sum(cost.values()),public_back=back,
            routing_images=audit,public_up_bytes=160*128*10*4,public_down_bytes=back*128*10*4,
            public_unmerged_down_bytes=m['edges_per_receiver'][c]*128*10*4,quality_up_bytes=160*4 if aug else 40*4,
            legacy_eval_separate_flops=2*15000*40*full if mv else 0))
    matrix[arm]=dict(estimate_core_TFLOP=sum(x['core_flops'] for x in clients)/1e12,
        measured_seconds=row['timing']['training_seconds'] if mv else row['elapsed'],
        measured_peak_torch_MiB=m['peak_MiB'],private_samples=655360,private_class_calls=10240,
        private_extra_backbone_calls=10240 if rah else 0,private_back=10240,public_calls=640 if aug else 1280,
        public_back_derived=sum(m['student_bw_per_client']),audit_calls=0 if aug else 960,
        public_up=sum(x['public_up_bytes'] for x in clients),public_down=sum(x['public_down_bytes'] for x in clients),
        unmerged_down=sum(x['public_unmerged_down_bytes'] for x in clients),quality_up=sum(x['quality_up_bytes'] for x in clients),
        separate_legacy_round_eval_calls=4800 if mv else 0,
        evidence='Axis II calls inferred from code and logs' if mv else 'logged counts except public backward derived',
        clients=clients)
# Dense FP64 evidence and moments, uint32 sample/class counts, direct unicast of each peer's parameters.


def offline(b,peers):
    up=5*(4+40*b+(21*10*b+40)*peers)
    down=5*(40*b+3*(21*10*b+40)*peers)
    return dict(per_client_up=up,per_client_down=down,total_bytes=4*(up+down))
ledger=dict(units='conv + linear MAC incl projector forward only, no input gradients; DCL matrix products. Two FLOPs per MAC. Not device FLOPs or elapsed time.',shapes=shapes,arms=matrix,
           one_time_bytes={arm:{str(b):offline(b,arm=='m2') for b in [4,8]} for arm in ('m1','m2')},
           offline_cache_bytes={arm:sum(d['arms'][arm]['cache']['bytes'] for d in diag.values()) for arm in ['m1','m2','b3_graph']},
           missing=['wire bytes and actual serialization','synchronized device time','CPU augmentation and IO','matched end-to-end','host RSS','all auxiliary scalar operations, softmax, BN, optimizer, indexing','isolated offline stages'])
(Y/'COST_LEDGER.json').write_text(json.dumps(ledger,indent=2)+'\n',encoding='utf8')
print(shapes,ledger['offline_cache_bytes'],ledger['one_time_bytes'])
for name,x in matrix.items():print(name,x['estimate_core_TFLOP'],x['public_down'],x['unmerged_down'],sum(v['legacy_eval_separate_flops'] for v in x['clients'])/1e12)
