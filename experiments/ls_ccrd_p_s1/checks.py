"""Independent engineering checks, never run a training or evaluation job."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sys
import ast
import time
import tempfile
from copy import deepcopy
from unittest.mock import patch
import numpy as np
from . import *
from .decision import CLIENTS, FIELDS, LEVELS, decide, cells, competition, validate_counts
from . import score
from scripts import openi_ls_ccrd_p_s1 as cloud


def row(x,l,u):
    return dict(delta=x,ci95=[l,u],valid_draws=2000)


def table(a,b=0,c=0):
    result={k:dict(A=a,B=b,C=c,pairs=126000) for k in CLIENTS}
    result['overall']={k:sum(r[k] for r in result.values()) for k in FIELDS}
    return result


def synthetic():
    o=dict(dsa=row(-.010,-.02,-.003),net_pp=row(-1,-2,-.1),CHR_pct=row(-.8,-1,-.1),
           clean=row(-.8,-1.9,1),mixed=row(-.5,-1.4,1),corrupted=row(-.5,-.9,1))
    m=dict(left=ARM,right='m2',reference_A=[360000,320000],reference_counts=[table(90000),table(80000)],delta={'overall':o,**{k:deepcopy(o) for k in CLIENTS}},
           common_correct=[table(55000),table(55000)],
           common_delta={'overall':{'CHR_pct':row(-.1,-.2,.1)}})
    z=deepcopy(m)
    z['right']='m0'
    return m,z


def test_rules():
    seen={}
    def test(key,status,*mods,alert=False,ok=True):
        a,b=synthetic()
        for ref,c,k,r in mods:
            res=a if ref!='m0' else b
            sub='common_delta' if ref=='both' else 'delta'
            res[sub][c][k]=r
            if r.get('delta') is None and k=='CHR_pct':
                a['common_correct']=[table(0),table(0)]
                a['reference_counts'][1]=table(30000 if ref=='both' else 0)
                a['reference_A'][1]=a['reference_counts'][1]['overall']['A']
                a['common_delta']['overall']['CHR_pct']=r
        result=decide(a,b,technical_ok=ok)
        assert result['status']==status and bool(result['warnings'])==alert,(key,result)
        seen[key]=status+(' + warning' if alert else '')
    R,U,S,H='REVIEW','UNRESOLVED','STOP','TECHNICAL_HOLD'
    def mod(k,r,c='overall',ref='m2'):
        return ref,c,k,r
    test('all inclusive points equal',R)
    for k,x in [('dsa',-.010),('net_pp',-1),('CHR_pct',-.8)]:
        test(k+' U=0',S if k=='dsa' else U,mod(k,row(x,-2,0)))
        test(k+' weaker',U,mod(k,row(x+.0001,-2,-.001)))
    for k,x,l in [('clean',-.8,-2),('corrupted',-.5,-1),('mixed',-.5,-1.5)]:
        test(k+' L equal',U,mod(k,row(x,l,0)))
        test(k+' point below',U,mod(k,row(x-.0001,l+.01,0)))
    for k in ('net_pp','CHR_pct'):
        test(k+' L=0',U,mod(k,row(.1,0,.2)))
        test(k+' L>0',S,mod(k,row(.1,.01,.2)))
    test('common=0',U,mod('CHR_pct',row(0,-1,1),ref='both'))
    test('dsa=-.005',U,mod('dsa',row(-.005,-.01,-.001)))
    stop=mod('dsa',row(-.00499,-.01,-.001))
    test('dsa>-.005',S,stop)
    na=dict(delta=None,ci95=None,valid_draws=0)
    test('CHR NA',U,mod('CHR_pct',na))
    test('common NA',U,mod('CHR_pct',na,ref='both'))
    test('NA and observed stop',S,mod('CHR_pct',na),stop)
    test('missing',H,mod('mixed',{}),stop)
    test('inverted',H,mod('clean',row(0,1,0)))
    test('nonfinite',H,mod('mixed',row(float('nan'),0,1)))
    test('partial critical draws',H,mod('net_pp',dict(row(0,0,1),valid_draws=1999)))
    for ref,x,u in [('m0',-2,-5),('m2',-1,-3)]:
        for k in ('clean','mixed'):
            pre=ref+' '+k
            tie=R if ref=='m0' else U
            test(pre+' point equal',tie,mod(k,row(x,-4,-.1),ref=ref))
            test(pre+' upper equal',tie,mod(k,row(x-.1,-4,0),ref=ref))
            test(pre+' harmed',S,mod(k,row(x-.1,-4,-.01),ref=ref))
            test(pre+' client equal',R,mod(k,row(u-1,u-2,u),'C0',ref),alert=ref=='m2')
            test(pre+' client harmed',S,mod(k,row(u-1,u-2,u-.01),'C2',ref),alert=ref=='m2')
            test(pre+' warning equal',R,mod(k,row(-2,-4,0),'C1',ref))
    test('C3 point equal',R,mod('dsa',row(.005,.001,.01),'C3'))
    test('C3 L equal',R,mod('dsa',row(.006,0,.01),'C3'))
    risk=mod('dsa',row(.006,.0001,.01),'C3')
    test('C3 review warning',R,risk,mod('mixed',row(-2.1,-4,0),'C1'),alert=True)
    test('C3 unresolved warning',U,risk,mod('CHR_pct',na),alert=True)
    test('priority',H,risk,stop,alert=True,ok=False)
    test('m0 veto even if promoted',S,risk,mod('mixed',row(-2.1,-4,-.1),ref='m0'),alert=True)
    return seen


def count_cases():
    cases={}
    def trial(name,mutate,expected='TECHNICAL_HOLD'):
        a,b=synthetic()
        mutate(a)
        result=decide(a,b,technical_ok=True)
        assert result['status']==expected,(name,result)
        cases[name]=expected
    for bad in (True,False,np.bool_(True),1.5,55000.,'55000',None):
        trial('K '+repr(bad)+' '+type(bad).__name__,lambda x:x['common_correct'][0]['C0'].update(A=bad))
    for k in FIELDS:
        trial('reject float '+k,lambda x:x['reference_counts'][0]['overall'].update({k:float(x['reference_counts'][0]['overall'][k])}))
    for vals in [(80000,0,-1),(80000,2,3),(80000,80001,1),(126001,2,1)]:
        trial('A B C '+str(vals),lambda x:x['reference_counts'].__setitem__(1,table(*vals)))
    trial('wrong N',lambda x:x['reference_counts'][1]['C0'].update(pairs=126001))
    trial('pooled mismatch',lambda x:x['reference_counts'][1]['C3'].update(B=3))
    trial('A missing',lambda x:x.pop('reference_A'))
    for args in ([360000],[360000.,320000],[True,320000],[320000,360000],[360000,320001]):
        trial('reference_A '+str(args),lambda x:x.update(reference_A=args))
    trial('K disagreement',lambda x:x['common_correct'].__setitem__(1,table(55001)))
    for k,status in [(43999,'TECHNICAL_HOLD'),(44000,'REVIEW'),(80000,'REVIEW'),(80001,'TECHNICAL_HOLD')]:
        trial('K '+str(k),lambda x:x.update(common_correct=[table(k),table(k)]),status)
    def local_only(x):
        for side in x['common_correct']:
            side['C0']['A']=43999
            side['C1']['A']=66001
    trial('local violation with valid pool',local_only)
    trial('float draw count',lambda x:x['delta']['overall']['dsa'].update(valid_draws=2000.0))
    trial('unexplained NA',lambda x:x['common_delta']['overall']['CHR_pct'].update(delta=None,ci95=None,valid_draws=0))
    trial('zero with nonmissing estimate',lambda x:x.update(reference_counts=[table(90000),table(30000)],
          reference_A=[360000,120000],common_correct=[table(0),table(0)]))
    return cases


def breakdown(binding,names):
    rows=[{names[i]:0. for i in indices} for indices in binding]
    right={'dsa_by_client_operator':rows}
    left=deepcopy(right)
    x=left['dsa_by_client_operator']
    x[1]['brightness']=-.375
    x[2]['frost']=-.125
    r=cells(left,right,binding,names,-.0125)
    assert abs(r['brightness_share']-.75)<1e-12 and not r['concentrated']
    x[2]['frost']=0.
    assert cells(left,right,binding,names,-.375/40)['concentrated']
    x[1]['brightness']=0.
    assert cells(left,right,binding,names,0)['brightness_share'] is None
    pair=synthetic()[0]
    pair['right']=JTT
    for k in ('clean','corrupted','mixed'):
        pair['delta']['overall'][k]=row(1,0,2)
    assert competition(pair,None,2)['pareto_dominant']=='UNDETERMINED'
    assert competition(pair,1,2)['pareto_dominant']==ARM
    assert competition(pair,3,2)['pareto_dominant']=='NO_STRICT_DOMINANCE'


def contrast(w,binding):
    # Synthetic top-1 array. Keep true labels and predictions unrelated to real Dev.
    y=np.arange(1000)%10
    pred=np.broadcast_to(y[None,:,None],(4,1000,15)).copy()
    levels={c:dict.fromkeys(contract()['evaluation']['metrics'],0.) for c in CLIENTS+['overall']}
    draws={k:np.zeros(2000) for k in levels['overall']}
    def make(n,pred):
        hit=pred==y[None,:,None]
        counts=score.tr.counts(pred,y,binding,hit)
        data=deepcopy(levels)
        for i,k in enumerate(LEVELS):
            abc=counts[i].sum(0) if i<4 else counts.sum((0,1))
            data[k].update(score.tr.transfer(abc,126000 if i<4 else 504000))
        return dict(arm=n,levels=data,draws=draws,clients=[draws]*4,pred=pred,counts=counts,
                    correct=hit,response=np.zeros((5,2001,len(score.KEYS))))
    right=make('m2',pred.copy())
    pred[:,:,binding[0,1]]=1
    left=make(ARM,pred)
    pair=score.validated_pair(left,right,y,binding,w,{})
    assert pair['reference_A']==[left['levels']['overall']['A'],504000]
    assert pair['common_correct'][0]['overall']['A']==pair['reference_A'][0]
    for bad in (left['counts'].astype(float),left['counts'].copy()):
        if bad.dtype.kind=='i':
            bad[0,0,1]=127
        try:
            score.validated_pair(dict(left,counts=bad),right,y,binding,w,{})
        except ValueError:
            continue
        raise AssertionError('invalid source counts passed')
    r=pair['common_delta']['overall']['CHR_pct']
    assert r['valid_draws']==2000 and r['delta']>0
    rev=score.stats.compare(right,left,y,binding,w)['common_delta']['overall']['CHR_pct']
    np.testing.assert_allclose(np.negative(r['ci95'][::-1]),rev['ci95'])
    return 'synthetic common CHR, 2000 actual shared draws, sign & interval reversal'


def handoff(d,p,fail):
    work=Path(tempfile.mkdtemp(dir=d/'checks',prefix='mock_'))
    out=work/'results'/ARM
    out.mkdir(parents=True)
    log=work/'log'
    log.write_bytes(b'mock')
    (out/'TRAINING_COMPLETE.json').write_bytes(b'mock')
    (out/'receipt').write_bytes(b'x')
    rec=dict(paired=True,pid=os.getpid(),environment={'gpu_uuid':'mock'},artifacts_sha256={'receipt':digest(b'x')})
    events=[]
    def upload(ctx,files):
        events.append('publish'+str(len(files)))
        if len(files)==3:
            assert read(files[1])['recovery_verified']
        else:
            assert read(files[1])['predictions_sha256']==sha(files[0])
    def infer(root,roots,r,dest,policy):
        assert (root/'recovery_upload_returned').is_file()
        events.append('mock_infer')
        if fail:
            raise ValueError('simulated')
        dest.write_bytes(b'mock')
    with patch.object(cloud.job,'upload',upload),patch.object(cloud,'infer',infer),patch.object(
            cloud,'snapshot',return_value=dict(uuid='mock',pid=os.getpid(),device=0)):
        try:
            cloud.deliver(None,work,[],rec,log,time.monotonic(),p,events.append)
            assert not fail
        except ValueError as e:
            assert fail and str(e)=='simulated'
    assert events==['recovery_cutoff','publish3','final_guard','mock_infer']+([] if fail else ['publish2'])
    assert (work/(PREFIX+'_STATUS.json')).is_file()
    return events


def check(d):
    require(__debug__,'enable assertions')
    lock,p=cloud.verify_sources(lf(LOCK))
    assert lock['launch_authorized']==bool(lock['authorized_runs']) and lock['authorized_runs'] in (0,1)
    for key,reason in [(lf(LOCK),'LOCKED'),('0'*64,'lock identity')]:
        if reason=='LOCKED' and lock['launch_authorized']:
            continue
        try:
            cloud.authorize(['--arm',ARM,'--source_lock_sha256',key,'--confirm_full','true'])
        except ValueError as e:
            assert str(e)==reason
        else:
            raise AssertionError('authorization bypass')
    for path in [*HERE.glob('*.py'),Path(cloud.__file__)]:
        ast.parse(path.read_text('utf8'),feature_version=(3,10))
    replay=read(d/'checks/REPLAY.json')
    assert replay['implementation']==lf(HERE/'replay.py') and replay['train']==lf(HERE/'train.py')
    assert replay['protocol']==lf(CANDIDATE)==p['reviewed_candidate_lf']==read(d/'checks/BIAS.json')['protocol']
    original=read(CANDIDATE)
    prior=original.pop('candidate_rules')
    assert all(p[k]==value for k,value in original.items() if k!='status')
    assert all(p['rules'][k]==value for k,value in prior.items() if k not in ('status','missing'))
    frozen=read(T/'cross_client_phase3a_protocol.json')['frozen']
    assert frozen['cache_receipt_sha256']==replay['receipt20']
    assert all(frozen[k]==z for k,z in p['training'].items())
    assert frozen['lambda']==.5 and frozen['poe_weight']==1
    assert p['cost']==read(T/'cr_btd_s1.json')['cost']
    cases=test_rules()
    added=count_cases()
    hist,prev,home,v,w,y,binding,names=score.references(d,p)
    breakdown(binding,names)
    shared=contrast(w,binding)
    for bad in (w[::-1],w.astype('float64')):
        try:
            score.stats.validate_draws(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('wrong draws')
    jt=v['training'][JTT]
    assert jt['complete_core']==jt['main_core']+sum(jt['auxiliary'].values())
    data=dict(status='LOCAL_CPU_PASS',source_lock_lf=lf(LOCK),prior_lock_entries=len(read(T/'PHASE3B_SOURCE_LOCK.json')['files']),
              lock_entries=len(lock['files']),gpu_authorized=lock["launch_authorized"],wrong_lock_rejected=True,closed_rejected=not lock["launch_authorized"],python310_ast=True,
              count_cases=added,protocol=lf(SPEC),synthetic_cases=cases,cell_tests='40 cells, C1 share equal to .75, >.75 and no decline',
              pareto='complete, missing and conflicting cost',handoff_mock=handoff(d,p,False),failure_mock=handoff(d,p,True),
              launch='no GPU, cloud, real model, or new experiment',contract20=True,phase3a_hashes=True,
              shared=shared,draws_file=p['evaluation']['draws_file_sha256'],matrix=score.stats.validate_draws(w),
              sources=p['evaluation']['source_ids'],order=p['evaluation']['row_order'],jtt5_report=sha(home/'V012_RESULTS.json'),
              jtt5_draws=v['draws_sha256'],jtt5_complete_core=jt['complete_core'],jtt5_auxiliary=jt['auxiliary'],
              historical_m2=v['historical_core']['m2s1'],ccrd_g0_seconds=v['training']['ccrd_g0_s1']['training_seconds'],
              historical_eight_model_dev_s=v['prediction_receipts']['recovery_dev']['inference']['inference_seconds'])
    save(d/'checks'/('CPU_FROZEN_'+lf(LOCK)[:12]+'.json'),data)
    print('CPU PASS',len(cases),len(added))


if __name__=='__main__':
    check(Path(sys.argv[1]))
