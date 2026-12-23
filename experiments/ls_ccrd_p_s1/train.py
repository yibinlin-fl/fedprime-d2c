"""One new cache identity, frozen private loss and launch contract."""
import numpy as np
from . import ARM, require, read, sha, digest
from ..tf_saci.cross_client_phase2a_bias import verify_cache
from ..tf_saci.cross_client_phase2a_train import private_objective
from ..tf_saci.external_s1_train import ExternalData, ExternalExperiment, phase3_config, verified_initialization

FIELDS=set("arm client_id contract_sha256 input_fingerprints_sha256 sample_ids source_ids labels fold active bias target_rms".split())

def load(path,client,fit,sources,labels,p,*,legacy=None):
    # Legacy is a CPU compatibility test only. The production hook has no legacy switch.
    k=str(client)
    pin=p['fit'][k]
    ref=p['bias'] if legacy is None else legacy
    require(sha(path)==ref['clients'][k],'cache hash')
    ids=np.stack((fit,sources[fit],labels[fit]),axis=1).astype('<i8')
    require(len(ids)==pin['rows'] and digest(ids.tobytes())==pin['identity'],'fit identity')
    with np.load(path,allow_pickle=False) as a:
        require(set(a.files)==FIELDS and len(a.files)==len(FIELDS),'schema')
        verify_cache(a,arm=ARM if legacy is None else 'm2',client=client,sample_ids=fit,source_ids=sources[fit],
                     labels=labels[fit],contract_sha=ref['contract_sha256'],input_fingerprints_sha=ref['input_sha256'])
        fold=a['fold']
        require(digest(fold.astype('<i8').tobytes())==pin['fold'] and float(a['target_rms'])==pin['target'],'fold/RMS')
        for f in range(5):
            support=np.bincount(ids[fold!=f,2],minlength=10)>=20
            require(np.all(a['active'][fold==f]==support),'OOF support')
        return {k:a[k] for k in ('sample_ids','source_ids','labels','bias')}

class LSData(ExternalData):
    def __init__(self,root,side,p,out):
        require(p['arm']==ARM,'LS only')
        self.root,self.output,self.spec,self.arm,self.side=root,out,p,ARM,side
        self.smoke=True  # enable inherited public batch trace
        self.views,self.tables,self.loss_rows,self.backward_calls={},{},{},{}
        self.exposures,self.backward_totals=[0]*4,[0]*4

    def load_bias(self,client,fit,sources,labels):
        self.tables[client]=load(self.side/f'client_{client}.npz',client,fit,sources,labels,self.spec)

    def objective(self,client,logits,labels,identity):
        return private_objective(logits,labels,identity,self.tables[client])

class LSExperiment(ExternalExperiment):
    def extra_receipt(self):
        from ..tf_saci.cr_btd import core_cost
        parts=core_cost(self.public_steps)
        return dict(public_steps=self.public_steps,fresh_adam=self.fresh_adam,core_proxy_flops=parts,
                    main_core=sum(parts.values()),public_upload_bytes=3276800,merged_download_bytes=5120*sum(self.public_steps))

def config(inp,out,initial,device,p):
    cfg=phase3_config(inp,out,ARM,initial,device)
    require(cfg['train']==p['schedule'] and cfg['models']['names']==p['training']['architectures']
            and cfg['method']['communication']=='asymhfl_val' and cfg['method']['cl_module']=='none'
            and cfg['method']['strict_fit_audit']['loader_seed']==20260910 and cfg['stage5a']['local_objective']=='ssa_poe_cached'
            and cfg['checkpoints']['save_rounds']==[20,30] and not cfg['stage5a']['assign_test_loader'],'training drift')
    return cfg

def prepare(inp,initial,side,out,p):
    manifest=inp/'TRAINING_INPUT.json'
    require(sha(manifest)==p['training']['train_manifest_sha256'],'manifest')
    for k,h in read(manifest)['files'].items():
        require(sha(inp/k)==h,k)
    verified_initialization(initial,1)
    return LSExperiment(config(inp,out,initial,'cuda',p),LSData(inp,side,p,out))

