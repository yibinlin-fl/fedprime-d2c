"""Seed 0 Gate1 initialization for E01."""
from torch.nn.functional import cross_entropy
from experiments.tf_saci.external_s1_train import ExternalData, ExternalExperiment
from experiments.ls_ccrd_p_s0.train import verified_config
from .contract import ERM, require, read, sha


class Data(ExternalData):
    def __init__(self, root, masks, p, out):
        self.root,self.output,self.spec,self.masks=root,out,p,masks
        self.arm=p['arm']
        require(self.arm==ERM and masks is None,'sidecar scope')
        self.smoke=True  # inherited switch enables trace writes only
        self.views,self.tables,self.loss_rows,self.backward_calls={},{},{},{}
        self.exposures,self.backward_totals,self.error_exposures=[0]*4,[0]*4,[0]*4

    def objective(self,client,logits,labels,identity):
        return cross_entropy(logits,labels)


class Experiment(ExternalExperiment):
    def _load_models_if_configured(self,models):
        super()._load_models_if_configured(models)
        f=self.output_dir/'LOADED_INITIALIZATION.json'
        p=self.isolated_training.spec
        require(read(f)==p['initial_tensors'] and sha(f)==p['pairing'][f.name],'T0 initialization')

    def _local_phase(self,**kw):
        result=super()._local_phase(**kw)
        if kw['round_idx']==19:
            self.steps_at_r20=list(self.public_steps)
        return result

    def extra_receipt(self):
        return dict(super().extra_receipt(),public_steps_r20=self.steps_at_r20)


def config(inp,out,device,p):
    cfg=verified_config(inp,out,device,p)
    cfg['stage5a'].update(arm=p['arm'],local_objective=p['method']['name'])
    m=cfg['method']
    require(m['cl_module']=='none' and m['lambda_jsd']==0 and not m['use_prime']
            and cfg['checkpoints']['load_dir']==str(inp/'initial_states')
            and cfg['train']['optimizer']==p['training']['optimizer'],'T0 optimizer')
    return cfg


def prepare(inp,side,out,p):
    return Experiment(config(inp,out,'cuda',p),Data(inp,side,p,out))
