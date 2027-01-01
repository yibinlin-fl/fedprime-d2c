"""Offline candidate. Authorisation is disabled by default."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARM = 'peer_a_s1'
PREFIX = 'cle_' + ARM
SPEC = HERE / 'policy.json'
LOCK = HERE / 'lock.json'


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def lf(path):
    return digest(path.read_bytes().replace(b'\r\n', b'\n'))


def policy():
    p = json.loads(SPEC.read_bytes())
    require(p['arm'] == ARM and p['method'] == 'common_intersection_peer_A', 'method')
    t = p['training']
    require([t[k] for k in ('training_seed', 'partition_seed', 'binding_seed', 'gamma',
                             'rho', 'alpha', 'rounds')] == [1, 0, 2, .9, .5, 1, 40], 'scenario')
    require(len(p['pairing']) == 9 and p['delivery']['retry'] is False, 'contract')
    return p
