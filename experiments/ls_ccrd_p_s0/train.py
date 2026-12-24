"""Keep the original NPZ producer identity separate from the consumer arm."""
from . import ARM, read, sha, require
from ..ls_ccrd_p_s1.train import LSData, LSExperiment
from ..tf_saci.stage5a_train import make_config


class ReplicationData(LSData):
    def __init__(self, inp, side, p, out):
        require(p['arm'] == ARM, 'wrong consumer')
        # The inherited cache reader checks its producer, including arm and every hash.
        super().__init__(inp, side, dict(p, arm=p['bias_origin_arm']), out)
        self.spec, self.arm = p, ARM


class Replication(LSExperiment):
    def _load_models_if_configured(self, models):
        super()._load_models_if_configured(models)
        path = self.output_dir/'LOADED_INITIALIZATION.json'
        p = self.isolated_training.spec
        require(read(path) == p['initial_tensors']
                and sha(path) == p['pairing'][path.name], 'T0 initial tensors')


def config(inp, out, device, p):
    cfg = make_config(inp, out, 'erm', 0, inp/'initial_states', None, device)
    cfg['stage5a'].update(arm=ARM, local_objective='ssa_poe_cached')
    require(cfg['seed'] == 0 and cfg['train'] == p['schedule']
            and cfg['method']['strict_fit_audit']['loader_seed'] == 20260909
            and cfg['models']['names'] == p['training']['architectures']
            and cfg['method']['communication'] == 'asymhfl_val'
            and not cfg['stage5a']['assign_test_loader']
            and cfg['checkpoints']['save_rounds'] == [20,30], 'T0 config')
    return cfg


def verified_config(inp, out, device, p):
    manifest = inp/'TRAINING_INPUT.json'
    require(sha(manifest) == p['training']['train_manifest_sha256'], 'Gate1')
    for name, expected in read(manifest)['files'].items():
        require(sha(inp/name) == expected, name)
    return config(inp, out, device, p)


def prepare(inp, side, out, p):
    return Replication(verified_config(inp, out, 'cuda', p), ReplicationData(inp, side, p, out))
