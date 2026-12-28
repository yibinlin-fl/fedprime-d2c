"""S0 only. Producer names are never used to dispatch consumer losses."""
from pathlib import Path
import numpy as np
from torch.nn.functional import cross_entropy
from experiments.cle_e01_e02_s0.train import Experiment
from experiments.ls_ccrd_p_s0.train import verified_config
from experiments.tf_saci.external_s1_train import ExternalData
from experiments.tf_saci.cross_client_phase2a_train import private_objective
from experiments.tf_saci.v012_next import check_bias
from .contract import ERM,CCRD,PRODUCER,T,identity,require,read,sha

def verified_table(cache,c,fit,sources,labels,p,refs):
    require(p['arm']==CCRD and p['producer']==PRODUCER and cache['arm'].item()==PRODUCER,'bias producer')
    check_bias(cache,c,fit,sources,labels,dict(bias=p['bias'],gamma0={'refs':refs}))
    supported=cache['active'][np.arange(len(fit)),cache['labels']]
    require(int((~supported).sum())==p['fallback'][c],'unique fallback')
    tbl={k:cache[k] for k in ('sample_ids','source_ids','labels','bias')}
    return dict(tbl,client_id=c,producer=PRODUCER,consumer=CCRD)

class Data(ExternalData):
    def __init__(self,root,side,p,out):
        identity(p)
        self.root,self.output,self.arm,self.spec=root,out,p['arm'],p
        self.side=side
        require((self.arm==CCRD)==(side is not None),'sidecar scope')
        if self.arm==CCRD:
            require({q.name for q in side.iterdir()}=={f'client_{c}.npz' for c in range(4)},'bias inventory')
        self.masks=None
        self.smoke=True  # inherited public trace switch
        self.views,self.tables,self.loss_rows,self.backward_calls={},{},{},{}
        self.exposures,self.backward_totals,self.error_exposures=[0]*4,[0]*4,[0]*4

    def load_bias(self,client,fit,sources,labels):
        require(client in range(4) and client not in self.tables,'duplicate or missing client')
        super().load_bias(client,fit,sources,labels)
        if self.arm==ERM:
            require(self.side is None and self.masks is None,'ERM inputs')
            return
        require(self.arm==CCRD,'unknown consumer')
        f=self.side/f'client_{client}.npz'
        require(sha(f)==self.spec['bias']['clients'][str(client)],'bias hash')
        refs=read(T/'v012_next_s1.json')['gamma0']['refs']
        with np.load(f,allow_pickle=False) as cache:
            self.tables[client]=verified_table(cache,client,fit,sources,labels,self.spec,refs)

    def objective(self,client,logits,labels,identity):
        require(client in range(4) and self.arm==self.spec['arm'] and self.masks is None,'private arm')
        if self.arm==ERM:
            require(self.side is None and self.spec['bias'] is None,'unexpected ERM bias')
            return cross_entropy(logits,labels)
        if self.arm==CCRD:
            t=self.tables.get(client)
            require(isinstance(t,dict) and t['client_id']==client and t['producer']==PRODUCER
                    and t['consumer']==CCRD and self.spec['producer']==PRODUCER,'CCRD table')
            return private_objective(logits,labels,identity,t)
        raise ValueError('unknown arm')

def prepare(inp,side,out,p):
    identity(p)
    cfg=verified_config(inp,out,'cuda',p)
    cfg['stage5a'].update(arm=p['arm'],local_objective=p['method']['name'])
    m=cfg['method']
    require(m['cl_module']=='none' and m['lambda_jsd']==0 and not m['use_prime']
            and cfg['checkpoints']['load_dir']==str(inp/'initial_states')
            and cfg['train']['optimizer']==p['training']['optimizer'],'S0 contract')
    return Experiment(cfg,Data(inp,side,p,out))
