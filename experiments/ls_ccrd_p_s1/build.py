"""One-way local preparation from locked aggregates/vectors only. No fits."""
import os,sys,time,tarfile,io,gzip
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from . import *
import numpy as np
from ..tf_saci import cross_client_phase2a_bias as B

BASE='f2a51ef252b97b5b06264ef02f3ee1c60a73072b'
TEXT='0e7a5ebc00cff014e064e2df024d7fbe21a7a18aecc01d0ba48ad56ae6c052b4'
def canonical(o):
    return digest(json.dumps(o,sort_keys=True,separators=(',',':')).encode())

def build(out,brief):
    start=time.perf_counter()
    post=out.parent/'ls_ccrd_postprocess_20261223'
    txt=post/'LS_CCRD_POSTPROCESS_JOINT_REVIEW_20261223_ZH.txt'
    require(sha(txt)==TEXT,'review digest')
    evidence=[json.loads(r) for r in txt.read_text('utf8').splitlines() if r.startswith('{')]
    pins=evidence[1]['sha256']
    for fn in ('summary.json','protocol.json','sources.py'):
        require(sha(post/fn)==pins[fn],fn)
    summary=read(post/'summary.json')
    require(summary['technical']=='PASS' and summary['receipt']['protocol']==pins['protocol.json'],'post')
    sys.path.insert(0,str(post))
    import sources as s
    from base import git
    previous=s.inputs['state']
    require(git('rev-parse','HEAD')==BASE==previous['head'] and
            git('status','--short','--branch','-uno')==previous['state'] and
            all(sha(ROOT/k)==h for k,h in previous['dirty'].items()),'baseline')
    for p in [s.M,s.Z/'FIT_INPUTS.json',s.G/'FIT_MANIFEST.json',T/'cross_client_phase2a_bias.py',s.F/'PHASE2A_BIAS_STATISTICS.json',*[s.bank('gamma09',c) for c in range(4)]]:
        require(sha(p)==s.frozen['pins'][str(p)],p)
    for c in range(4):
        for n in (20,25):
            name=f'score_gamma09_{n}_{c}.npz'
            require(sha(s.OLD/name)==s.lock['files'][name]==s.ver['artifacts'][name],name)
        require(sha(s.OLD/f'draw_gamma09_{c}.npz')==s.old['gamma09']['weights'][c],'slice identity')
    require(sha(s.a2)=='f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1','A2')
    g='gamma09'
    ds=[s.Data(g,c) for c in range(4)]
    require(len(np.unique(np.concatenate([d.src for d in ds])))==sum(len(d.y) for d in ds)==33995,'sources')
    spec=read(T/'jtt_s1.json')
    for key in ('proposal','identification','expected_error_exposures','auxiliary'):
        spec.pop(key)
    spec.update(status='CANDIDATE_NOT_FROZEN',arm=ARM,base=BASE,name='LS-CCRD P Seed 1',objective='paired 25 vs frozen M2-20',method=dict(name='ssa_poe_cached',strength=.5,poe_weight=1),evaluation_v1=lf(DEV),brief_sha256=sha(brief))
    spec['evaluation'].update(primary='dsa',references=['m2','m0',JTT],primary_vector={'endpoint':'dsa','support':['net_pp','CHR_pct','common_CHR_pct','mixed','clean','corrupted']})
    spec['fit']={str(d.c):dict(rows=len(d.y),identity=spec['fit'][str(d.c)]['identity'],fold=s.pin(d.fold),target=s.target(g,d.c,d,'tex')) for d in ds}
    definition=dict(arm=ARM,anchor='gamma09_A2_20_P',features='phi_full',dimension=25,projection='M2',cap=3,denominator='all_fit_x_10',precision='float64',post=pins['summary.json'],implementation=lf(T/'cross_client_phase2a_bias.py'))
    origins=dict(lock=s.sha(s.OLD/'scores.lock.json'),graphs=s.sha(s.OLD/'graphs.json'),inputs=s.sha(s.OLD/'inputs.json'),scores=[s.lock['files'][f'score_gamma09_25_{c}.npz'] for c in range(4)])
    contract_sha=canonical(definition)
    input_sha=canonical(origins)
    bias=dict(definition=definition,contract_sha256=contract_sha,input_sha256=input_sha,clients={},file=PREFIX+'_bias.tar.gz')
    blobs={};audit=[]; t=time.process_time()
    for d in ds:
        c=d.c;fit=spec['fit'][str(c)]
        ids=np.stack([d.rows,d.src,d.y],1).astype('<i8')
        require(digest(ids.tobytes())==fit['identity'],'fit identity')
        target=fit['target']
        u=d.u[3]
        b,a,mx=B.match_rms(u,target)
        ref=summary['data'][g]['P']['local'][c][3]
        np.testing.assert_allclose([a,mx,B.rms(b),target],[ref[k] for k in ('a','maximum','rms','target')],rtol=0,atol=1e-10)
        top=abs(u).max(1)
        factor=np.minimum(a,np.divide(B.SAFE_CAP,top,out=np.full(len(u),np.inf),where=top>0))
        np.testing.assert_array_equal(b,u*factor[:,None])
        require((factor<a).sum()==ref['limit_n'] and np.all(factor>0),'cap')
        cache=dict(arm=ARM,client_id=c,contract_sha256=contract_sha,input_fingerprints_sha256=input_sha,
                   sample_ids=d.rows,source_ids=d.src,labels=d.y,fold=d.fold,active=d.mask,bias=b,target_rms=target)
        buf=io.BytesIO()
        np.savez_compressed(buf,**cache)
        with np.load(io.BytesIO(buf.getvalue()),allow_pickle=False) as z:
            B.verify_cache(z,arm=ARM,client=c,sample_ids=d.rows,source_ids=d.src,labels=d.y,contract_sha=contract_sha,input_fingerprints_sha=input_sha)
            require(z['bias'].dtype==np.float64 and z['bias'].tobytes()==b.tobytes(),'precision')
        blobs[f'client_{c}.npz']=buf.getvalue()
        bias['clients'][str(c)]=digest(buf.getvalue())
        audit.append(dict(client=c,n=len(b),ce=int((~d.ok).sum()),zero=int((b==0).all(1).sum()),rms=B.rms(b),target=target,a=a,cap_n=ref['limit_n'],maxabs=abs(b).max(),row_sum=abs(b.sum(1)).max(),raw_fp64=digest(b.astype('<f8').tobytes())))
    require(sum(q['ce'] for q in audit)==15,'CE')
    path=out/'inputs'/bias['file']
    with path.open('xb') as fp,gzip.GzipFile(filename='',fileobj=fp,mode='wb',mtime=0) as gz,tarfile.open(fileobj=gz,mode='w|') as ar:
        for name,data in blobs.items():
            item=tarfile.TarInfo(name);item.size=len(data)
            ar.addfile(item,io.BytesIO(data))
    bias.update(sha256=sha(path),bytes=path.stat().st_size)
    spec['bias']=bias
    results=out.parent/'cle_v012_next_20261221/results_2/V012_RESULTS.json'
    v=read(results)
    require(v['technical']=='PASS' and v['training'][JTT]['paired'],'JTT5')
    spec['jtt5_results']=sha(results)
    spec['candidate_rules']=read(CANDIDATE)['candidate_rules']
    spec['cost_note']='complete core proxy from observed public steps. Report offline A2, phi_full, graph, serialization and communication separately. Include R20 and identification for JTT5.'
    spec['delivery']=dict(recovery_first=True,same_pid_uuid=True,retry=False,training_cutoff=18600,recovery_cutoff=19800,final_guard=21000,hold_guard=21540)
    require(spec==read(CANDIDATE),'candidate drift')
    save(out/'checks/BIAS.json',dict(data=bias,origins=origins,review=TEXT,clients=audit,new_fits=0,new_features=0,
         cpu_mapping_pack_seconds=time.process_time()-t,wall_seconds=time.perf_counter()-start,protocol=lf(CANDIDATE),state=previous))
    print(path,bias['bytes'],bias['sha256'],audit)

if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
