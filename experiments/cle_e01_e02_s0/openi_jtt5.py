'''E02 only. Reuse the locked S0 training and Recovery-first evaluation path.'''
import argparse
import csv
import math
import os
import signal
import sys
import time
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.cle_e01_e02_s0 import contract as base
from experiments.cle_e01_e02_s0.contract import ROOT, T, lf, read, sha, require
from experiments.cle_e01_e02_s0.openi import deliver, job, dev, environment, validate_models

ARM = 'jtt5_s0'
SPEC = base.HERE / 'jtt5_s0.json'
LOCK = base.HERE / 'jtt5_s0_lock.json'


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            parser.error('duplicate ' + option_string)
        setattr(namespace, self.dest, values)


def authorize(argv=None, *, admission=False):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--arm', choices=[ARM], required=True, action=Once)
    ap.add_argument('--source_lock_sha256', required=True, action=Once)
    ap.add_argument('--confirm_full', choices=['true'], required=True, action=Once)
    args = ap.parse_args(argv)
    require(lf(LOCK) == args.source_lock_sha256, 'E02 lock hash')
    gate = read(LOCK)
    require(gate['arm'] == ARM and gate['launch_authorized'] is True
            and type(gate['authorized_runs']) is int and gate['authorized_runs'] == 1
            and gate['retry'] is False and (admission or os.name == 'posix'), 'LOCKED')
    parent = base.lock(base.ERM)
    required = [Path(__file__).resolve(), SPEC, parent]
    require(gate['files'] == {f.relative_to(ROOT).as_posix(): lf(f) for f in required},
            'E02 source or input binding drift')
    # Reuse the parent dependency manifest, never its launch authorization.
    for manifest in (parent, T/'PHASE3B_SOURCE_LOCK.json', T/'JTT5_S1_LOCK.json',
                     ROOT/'experiments/ls_ccrd_p_s0/source_lock.json'):
        for name, expected in read(manifest)['files'].items():
            path = (ROOT/name).resolve()
            require(path.is_relative_to(ROOT) and lf(path) == expected, 'dependency drift ' + name)
    return policy(), args.source_lock_sha256


def policy():
    p = base.policy(base.ERM, True)
    delta = read(SPEC)
    require(set(delta) == {'arm', 'method', 'fit', 'identification', 'auxiliary',
                           'expected_error_exposures'} and delta['arm'] == ARM
            and p['status'] == 'FROZEN', 'scope')
    for c in range(4):
        pin = delta['fit'][str(c)]
        require(set(pin) == {'mask', 'errors'} and type(pin['errors']) is int
                and 0 < pin['errors'] < p['fit'][str(c)]['rows'], 'mask metadata')
        p['fit'][str(c)].update(pin)
    p.update({k: v for k, v in delta.items() if k != 'fit'})
    m = p['identification']
    require(m['arm'] == base.ERM and m['training_seed'] == 0 and m['round'] == 20
            and m['fit_only'] is True and m['training'] is False and m['batch'] == 64
            and m['source_lock'] == lf(base.lock(base.ERM))
            and m['file'] == 'cle_jtt5_s0_erm_r20_mask.tar.gz'
            and m['reset'] == 'T0 fresh Adam and RNG', 'R20 provenance')
    require(p['method'] == read(T/'v012_next_s1.json')['arms']['jtt5_s1']['method']
            == {'name': 'jtt_batch_weighted', 'upweight': 5}, 'JTT-5')
    require(p['auxiliary']['stage1_core'] == base.r20_core(p, m['public_steps'])
            and p['auxiliary']['identification_core'] == 2 * sum(
                s['full'] * p['fit'][str(i)]['rows'] for i, s in enumerate(p['cost']['shapes'])),
            'auxiliary cost')
    return p


def inventory(roots, p):
    m = p['identification']
    pins = {job.TRAIN_ARCHIVE: p['training']['input_archive_sha256'],
            dev.DEV: p['evaluation']['dev_sha256'], m['file']: m['sha256']}
    paths = {}
    for name, expected in pins.items():
        matches = [f for root in roots for f in root.rglob(name)]
        require(len(matches) == 1 and not matches[0].is_symlink(), 'missing or ambiguous ' + name)
        path = job.locate(roots, name)
        require(any(path.is_relative_to(root.resolve()) for root in roots)
                and sha(path) == expected, 'wrong input ' + name)
        paths[name] = path
    require(paths[m['file']].stat().st_size == m['bytes'], 'mask size')
    # Mount metadata is not a training input. Only consume the three pinned archives.
    for root in roots:
        for f in root.rglob('*'):
            if f.name in pins or f.is_dir():
                continue
            if (f.parent.name + '/' + f.name) in {
                    'public/cifar-100-python.tar.gz',
                    *(f'initial_states/client_{i}.pt' for i in range(4)),
                    *(f'cache/client_{i}.npz' for i in range(4))}:
                continue
            require(not f.name.lower().endswith(('.tar.gz', '.tgz', '.tar', '.zip', '.tar.xz',
                                                  '.tar.bz2', '.u8', '.pt', '.pth'))
                    and f.name not in {f'client_{i}.npz' for i in range(4)}, 'unexpected sidecar ' + f.name)
    return paths


def prepare(inp, side, out, p, device):
    from experiments.cle_e01_e02_s0.train import Experiment, config
    from experiments.tf_saci.external_s1_train import ExternalData
    from experiments.tf_saci.gate0 import SPLIT

    class MaskData(ExternalData):
        # The S1 constructor restricts arm names. Inherit its exact lookup and objective.
        def __init__(self):
            self.root, self.output, self.spec, self.masks = inp, out, p, side
            self.arm = ARM
            self.smoke = True  # enables public trace writes
            self.views, self.tables = {}, {}
            self.loss_rows, self.backward_calls = {}, {}
            self.exposures, self.backward_totals, self.error_exposures = [0]*4, [0]*4, [0]*4

    require(p['arm'] == ARM and side.is_dir() and sha(inp/SPLIT) == p['identification']['split'],
            'split or sidecar')
    cfg = config(inp, out, device, p)
    rng = cfg['method']['paired_local_rng']
    require(p['training']['paired_local_rng'] == 'round_client_epoch_reset_v1'
            and rng['enabled'] is True and rng['base_seed'] == 20260909
            and cfg['stage5a']['local_objective'] == 'jtt_batch_weighted', 'T0 method')
    return Experiment(cfg, MaskData())


def train(root, roots, lock, started, p):
    from experiments.tf_saci.ssa_mixstyle_data import extract
    PREFIX = 'cle_' + ARM
    env = environment(p)
    conf = p['training']
    paths = inventory(roots, p)
    print(f'[{ARM}] verified 3 pinned input archives', flush=True)
    inp, side = root/'training_input', root/'errors'
    m = p['identification']
    extract(paths[job.TRAIN_ARCHIVE], inp, conf['input_archive_sha256'], conf['train_manifest_sha256'])
    job.unpack_sidecar(paths[m['file']], side, [f'client_{c}.u8' for c in range(4)], m['sha256'])
    out = root/'results'/ARM
    exp = prepare(inp, side, out, p, 'cuda')
    rec=dict(name=PREFIX,arm=ARM,partition_seed=0,training_seed=0,training=conf,method=p['method'],
             identification=p['identification'],fit=p['fit'],environment=env,pid=os.getpid(),
             source_lock_sha256=lock,protocol_lf_sha256=lf(SPEC),scientific_evidence=False,start_unix=time.time())
    job.write(out/'RUN_STARTED.json',rec)
    print(f'[{ARM}] verified inputs, Seed 0 and V100S; {p["method"]["name"]}',flush=True)
    start=time.monotonic()
    exp.run()
    rec=job.finish(out,dict(rec,training_seconds=time.monotonic()-start,elapsed_before_pack_seconds=time.monotonic()-started))
    rec.update(exp.extra_receipt())
    with (out/'metrics.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    require([int(r['round']) for r in rows]==list(range(40)) and
            all(math.isfinite(float(r[k])) for r in rows for k in ('local_loss','col_loss')),'metrics')
    rec['routing']=[[float(r[f'routing_acc_c{c}']) for c in range(4)] for r in rows]
    a=rec['artifacts_sha256']
    if (out/'teacher_edges.csv').is_file():
        a['teacher_edges.csv']=sha(out/'teacher_edges.csv')
    rec['checkpoints']=validate_models(out,a)
    rec['endpoints']={f'client_{c}.pt':a[f'checkpoints/client_{c}.pt'] for c in range(4)}
    rec['pairing']={k:a[k] for k in p['pairing']}
    rec['paired']=(rec['pairing']==p['pairing'] and rec['fresh_adam'] and
                   rec['error_exposures']==p['expected_error_exposures'] and rec['actual_compute']==p['expected_compute'])
    job.write(out/'TRAINING_COMPLETE.json',rec)
    return rec


def main():
    started=time.monotonic()
    p,lock=authorize()
    PREFIX='cle_'+ARM
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    def timeout(*_):
        raise TimeoutError('T0 deadline')
    signal.signal(signal.SIGALRM,timeout)
    stage='initial'
    def phase(key):
        nonlocal stage
        stage=key
        remaining=p['delivery'][key]-(time.monotonic()-started)
        require(remaining>0,'deadline')
        signal.setitimer(signal.ITIMER_REAL,remaining)
    phase('training_cutoff')
    ctx=job.prepare_c2net()
    job.require_upload_context(ctx)
    from c2net.context import upload_output
    require(callable(upload_output) and ctx.dataset_path and not any(Path(ctx.output_path).glob(PREFIX+'_*')),'context')
    roots=[Path(ctx.dataset_path)]
    root=ROOT/'local_runs'/PREFIX
    root.mkdir(parents=True,exist_ok=False)
    log=root/(PREFIX+'_TRAIN.log')
    try:
        with log.open('x',encoding='utf8',buffering=1) as f, redirect_stdout(job.Tee(sys.stdout,f)), redirect_stderr(job.Tee(sys.stderr,f)):
            rec=train(root,roots,lock,started,p)
        deliver(ctx,root,roots,rec,log,started,p,phase)
    except Exception as exc:
        failed=stage
        phase('hold_guard')
        hold=root/(PREFIX+'_HOLD.json')
        posted=(root/'recovery_upload_returned').exists()
        job.write(hold,dict(status='TECHNICAL_HOLD',stage=failed,arm=ARM,pid=os.getpid(),recovery_returned=posted,
                            elapsed=time.monotonic()-started,error=type(exc).__name__,message=str(exc)[:512]))
        files=[hold]+([log] if log.is_file() else [])
        if not posted and (root/'results').is_dir():
            status=root/(PREFIX+'_STATUS.json')
            if status.is_file():
                files.extend([status,root/(PREFIX+'_recovery_outputs.tar.gz')])
            else:
                files.append(job.package_recovery_outputs(root/'results',root/'no_configs',root/(PREFIX+'_partial.tar.gz')))
        job.upload(ctx,files)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    main()
