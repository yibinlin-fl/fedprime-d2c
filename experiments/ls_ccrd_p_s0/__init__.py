"""Independent replication of the P recipe under Phase 2B T0."""
from pathlib import Path
from experiments.ls_ccrd_p_s1 import ROOT, T, DEV, require, lf, sha, digest, read, save

HERE = Path(__file__).resolve().parent
ARM = 'ls_ccrd_p_s0'
PREFIX = 'cle_' + ARM
LOCK = HERE / 'source_lock.json'
CANDIDATE = HERE / 'candidate.json'
SPEC = HERE / 'formal.json'


def contract():
    p = read(SPEC)
    reviewed = read(CANDIDATE)
    require(lf(CANDIDATE) == p['reviewed_candidate_lf'], 'reviewed S0 candidate')
    reviewed['status'] = 'FROZEN'
    reviewed['rules']['status'] = 'FROZEN'
    require({k: v for k, v in reviewed.items() if k != 'authorization'} ==
            {k: v for k, v in p.items() if k not in
             ('authorization', 'reviewed_candidate_lf', 'reviewed_commit')}, 'reviewed contract drift')
    frozen = read(T/'cross_client_phase2b_protocol.json')['frozen']
    conf = p['training']
    old = ROOT/'experiments/ls_ccrd_p_s1/formal.json'
    s1 = read(old)
    require(p['s1_lf'] == lf(old) and p['arm'] == ARM and p['evaluation_v1'] == lf(DEV)
            and p['bias_origin_arm'] == s1['arm'] == p['bias']['definition']['arm']
            and len(p['pairing']) == 9 and len(p['initial_tensors']) == 4, 'identity')
    for k in ('method','schedule','bias','fit','expected_compute','environment_except_uuid','delivery','resources','cost'):
        require(p[k] == s1[k], k)
    for k, value in frozen.items():
        if k not in ('lambda','poe_weight','input_fingerprints_sha256','cache_receipt_sha256'):
            require(conf[k] == value, k)
    require(p['method']['strength'] == frozen['lambda'] == .5
            and p['method']['poe_weight'] == frozen['poe_weight'] == 1
            and conf['input_archive_sha256'] == s1['training']['input_archive_sha256']
            and 'initialization_archive_sha256' not in conf, 'T0')
    for k in ('manifest_sha256','dev_sha256','source_ids','row_order','matrix_hash_u16_le','bootstrap'):
        require(p['evaluation'][k] == s1['evaluation'][k], k)
    return p
