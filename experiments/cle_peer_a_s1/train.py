"""Dedicated A consumer. No aliases for earlier experiment arms."""
import io
import json
import tarfile
import numpy as np
from . import ARM, policy, digest, require
from ..tf_saci.cross_client_phase2a_bias import verify_cache
from ..tf_saci.cross_client_phase2a_train import Phase2Data, private_objective, sha
from ..tf_saci.external_s1_train import ExternalExperiment, phase3_config, verified_initialization
from ..tf_saci.cr_btd import core_cost


def unique_name(client):
    return f'{ARM}/client_{client}.npz'


def read_bundle(path, p):
    fixed = p['bias']
    require(p == policy() and path.name == fixed['file'] and not path.is_symlink(), 'wrong bundle')
    require(path.stat().st_size == fixed['archive']['bytes'], 'archive bytes')
    data = path.read_bytes()
    require(digest(data) == fixed['archive']['sha256'], 'archive hash')
    parts = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tar:
        for m in tar:
            require(m.isfile() and m.name in fixed['members'] and m.name not in parts, 'member')
            pin = fixed['members'][m.name]
            require(m.size == pin['bytes'], 'member size')
            parts[m.name] = tar.extractfile(m).read()
            require(digest(parts[m.name]) == pin['sha256'], 'member hash')
    require(set(parts) == {'contract.json'} | {unique_name(k) for k in range(4)}, 'inventory')
    raw = parts.pop('contract.json')
    require(digest(raw) == fixed['contract_sha256'], 'contract pin')
    q = json.loads(raw)
    require(q['arm'] == ARM and q['scenario'] == 'Moderate' and q['map'] == 2 and
            all(q[k] == p['training'][k] for k in ('training_seed','partition_seed','binding_seed',
                                                   'alpha','rho','gamma')) and
            q['features'] == 'phi_tex' and q['dimension'] == 20 and q['folds'] == 5 and
            q['classes'] == list(range(10)) and q['lambda_poe'] == .5 and
            q['inputs'] == fixed['input_hash'], 'method contract')
    return parts


def validate(a, client, fit, sources, labels, p):
    pin = p['bias']
    ident = p['fit'][str(client)]
    require(set(a) == set(pin['schema']), 'schema')
    for k, dtype in pin['schema'].items():
        require(a[k].dtype == np.dtype(dtype), 'dtype ' + k)
    for k, val in [('gamma', .9), ('training_seed', 1), ('target_rms', ident['target']),
                   ('scale', pin['scales'][client])]:
        require(a[k].shape == () and a[k].item() == val, 'value ' + k)
    require(np.array_equal(a['class_ids'], np.arange(10)), 'class order')
    rows = np.stack((fit, sources[fit], labels[fit]), axis=1).astype('<i8')
    require(len(fit) == ident['rows'] and digest(rows.tobytes()) == ident['identity'], 'fit')
    verify_cache(a, arm=ARM, client=client, sample_ids=fit, source_ids=sources[fit],
                 labels=labels[fit], contract_sha=pin['contract_sha256'],
                 input_fingerprints_sha=pin['input_hash'])
    fold = a['fold']
    require(digest(fold.astype('<i8').tobytes()) == ident['fold'], 'fold')
    for q in range(5):
        support = np.bincount(rows[fold != q, 2], minlength=10) >= 20
        require(np.all(a['active'][fold == q] == support), 'support')
    valid = a['active'][np.arange(len(fit)), a['labels']]
    require(valid.sum() == pin['valid'][client] and np.array_equal(a['bias'].any(1), valid),
            'unexpected CE')
    for v in a.values():
        v.flags.writeable = False


class PeerData(Phase2Data):
    def __init__(self, inp, package, out, spec):
        self.root, self.output, self.arm = inp, out, ARM
        self.spec = spec
        self.parts = read_bundle(package, spec)
        self.smoke = True  # inherited batch tracing, full schedule
        self.tables, self.views, self.loss_rows, self.backward_calls = {}, {}, {}, {}
        self.exposures, self.backward_totals = [0]*4, [0]*4

    def load_bias(self, client, fit, sources, labels):
        name = unique_name(client)
        raw = self.parts[name]
        require(digest(raw) == self.spec['bias']['members'][name]['sha256'], 'cache bytes')
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            require(len(set(f.files)) == len(f.files), 'duplicate field')
            table = {k:f[k] for k in f.files}
        validate(table, client, fit, sources, labels, self.spec)
        self.tables[client] = table

    def objective(self, client, logits, labels, identity):
        table = self.tables.get(client)
        require(self.arm == self.spec['arm'] == ARM and self.spec['method'] ==
                'common_intersection_peer_A' and table is not None and
                table['client_id'].item() == client and table['arm'].item() == ARM, 'A only')
        return private_objective(logits, labels, identity, table)


class PeerExperiment(ExternalExperiment):
    def extra_receipt(self):
        parts = core_cost(self.public_steps)
        return dict(fresh_adam=self.fresh_adam, public_steps=self.public_steps,
                    core_proxy_flops=parts, main_core=sum(parts.values()))


def prepare(inp, initial, package, out, device, p):
    require(p == policy(), 'policy drift')
    manifest = inp/'TRAINING_INPUT.json'
    sha(manifest, p['training']['train_manifest_sha256'])
    for name, value in json.loads(manifest.read_bytes())['files'].items():
        sha(inp/name, value)
    verified_initialization(initial, 1)
    cfg = phase3_config(inp, out, ARM, initial, device)
    m = cfg['method']
    require(cfg['train'] == p['schedule'] and cfg['seed'] == 1 and
            cfg['models']['names'] == p['training']['architectures'] and
            cfg['stage5a']['local_objective'] == 'ssa_poe_cached' and
            not cfg['stage5a']['assign_test_loader'] and cfg['checkpoints']['save_final'] and
            cfg['checkpoints']['save_rounds'] == [20,30] and m['cl_module'] == 'none' and
            m['communication'] == 'asymhfl_val' and m['strict_fit_audit']['loader_seed'] == 20260910 and
            m['paired_local_rng']['enabled'] and m['paired_local_rng']['base_seed'] == 20260909 and
            m['record_local_batch_trace'] and not m['use_prime'] and m['lambda_jsd'] == 0, 'config drift')
    return PeerExperiment(cfg, PeerData(inp, package, out, p))
