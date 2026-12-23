"""Frozen decisions. Inputs are unrounded V1 paired contrasts."""
from math import isfinite, fsum, isclose
from numbers import Integral, Real
from operator import lt, le, gt, ge
from . import ARM, JTT, HERE, contract, read, require

CLIENTS=['C0','C1','C2','C3']
CMP={'<':lt,'<=':le,'>':gt,'>=':ge}


LEVELS=CLIENTS+['overall']
FIELDS=('A','B','C','pairs')


def count(x):
    # No implicit int(float), numeric strings or bool-as-int.
    require(isinstance(x,Integral) and not isinstance(x,bool),'non-integer count')
    return int(x)


def counts(row,n):
    a,b,c,total=(count(row[k]) for k in FIELDS)
    require(total==n and 0<=c<=b<=a<=total,'invalid C/B/A/N')
    return a,b,c,total


def validate_counts(pair):
    refs=pair['reference_counts']
    joint=pair['common_correct']
    passed=pair['reference_A']
    require(all(isinstance(x,(list,tuple)) and len(x)==2 for x in (refs,joint,passed)),'two arms required')
    for side in (*refs,*joint):
        for client in CLIENTS:
            counts(side[client],126000)
        counts(side['overall'],504000)
        for k in FIELDS:
            require(sum(count(side[c][k]) for c in CLIENTS)==side['overall'][k],'pooled count drift')
    require([count(x) for x in passed]==[r['overall']['A'] for r in refs],'reference_A mismatch')
    for level in LEVELS:
        a,b=(count(r[level]['A']) for r in refs)
        n=count(refs[0][level]['pairs'])
        k=count(joint[0][level]['A'])
        require(k==joint[1][level]['A'] and max(0,a+b-n)<=k<=min(a,b),'common subset intersection')
        for ref,sub in zip(refs,joint):
            # Each common event, including the non-target errors, is a subset.
            def partitions(r):
                x,y,z,_=counts(r[level],n)
                return (x-y,y-z,z)
            require(all(x<=y for x,y in zip(partitions(sub),partitions(ref))),'common subset counts')


def interval(row, *, conditional=False):
    x,ci,n=row['delta'],row['ci95'],row['valid_draws']
    n=count(n)
    if conditional and x is None and ci is None and n==0:
        return None
    require(n==2000 and len(ci)==2 and ci[0]<=ci[1] and all(isinstance(z,Real) and not isinstance(z,bool) and isfinite(z) for z in (x,*ci)), 'invalid interval')
    return x,*ci


def decide(m2,m0,*,technical_ok):
    warnings=[]
    try:
        rules=contract()['rules']
        require(rules==read(HERE/'rules.json'),'decision drift')
        warn=rules['warning']
        stop=rules['stop']
        reasons=[]
        for ref,res in [('m2',m2),('m0',m0)]:
            require((res['left'],res['right'])==(ARM,ref),'contrast')
            for k in stop['utilities']:
                for c in CLIENTS:
                    x,l,u=interval(res['delta'][c][k])
                    if ref=='m2' and x<warn['client_delta_lt']:
                        warnings.append(c+' '+k)
                    if u<stop[ref]['client_U_lt']:
                        reasons.append(ref+' '+c+' '+k)
                x,l,u=interval(res['delta']['overall'][k])
                if x<stop[ref]['pooled_lt'] and u<stop[ref]['paired_U_lt']:
                    reasons.append(ref+' overall '+k)
            if ref=='m2':
                x,l,u=interval(res['delta']['C3']['dsa'])
                if x>warn['C3_DSA_gt'] and l>warn['C3_L_gt']:
                    warnings.append('C3 dsa')
        validate_counts(m2)
        validate_counts(m0)
        require(m2['reference_counts'][0]==m0['reference_counts'][0],'left counts differ')
        passed={}
        missing=[]
        for k,r in rules['promotion'].items():
            common=k.startswith('common_')
            row=m2['common_delta' if common else 'delta']['overall'][k.removeprefix('common_')]
            conditional=k.endswith('CHR_pct')
            if conditional:
                a=[z['overall']['A'] for z in m2['common_correct']] if common else m2['reference_A']
                require(len(a)==2 and min(a)>=0 and (not common or a[0]==a[1])
                        and (min(a)==0)==(row['delta'] is None),'conditional denominator')
            values=interval(row,conditional=conditional)
            if values is None:
                missing.append(k)
                passed[k]=False
                continue
            x,l,u=values
            passed[k]=bool(CMP[r[0]](x,r[1]) and (common or CMP[r[2][1:]](l if r[2][0]=='L' else u,r[3])))
            if k=='dsa' and (x>stop['dsa_gt'] or u>=stop['dsa_U_ge']):
                reasons.append('insufficient DSA')
            if k in ('net_pp','CHR_pct') and l>stop['net_or_CHR_L_gt']:
                reasons.append('worse '+k)
        require(technical_ok is True,'technical gate')
        reasons.sort(key=lambda s:not s.startswith('m0'))
        status='STOP' if reasons else ('REVIEW' if all(passed.values()) else 'UNRESOLVED')
        return dict(status=status,stop=reasons,criteria=passed,warnings=warnings,na=missing)
    except (ValueError,KeyError,TypeError,IndexError,OverflowError) as e:
        return dict(status='TECHNICAL_HOLD',error=str(e),warnings=warnings)


def cells(a,b,binding,names,total):
    values={}
    for c,indices in enumerate(binding):
        for j,i in enumerate(indices):
            op=names[i]
            x,y=(z['dsa_by_client_operator'][c][op] for z in (a,b))
            values[f'C{c} '+op]=dict(target=j,left=x,right=y,delta=x-y,contribution=(x-y)/40)
    require(len(values)==40 and isclose(fsum(v['contribution'] for v in values.values()),total,
                                        rel_tol=0,abs_tol=1e-12),'40-cell reconciliation')
    key='C1 brightness'
    fraction=values[key]['contribution']/total if total<0 else None
    return dict(cells=values,delta=total,mean_other39=fsum(v['delta'] for k,v in values.items() if k!=key)/39,
                brightness_share=fraction,concentrated=None if fraction is None else bool(fraction>.75),
                frost=[values[c+' frost'] for c in ('C2','C3')])


def competition(result,core,jtt_core):
    require((result['left'],result['right'])==(ARM,JTT),'direct JTT-5 pair')
    keys=['dsa','net_pp','clean','corrupted','mixed']
    benefits=[s*interval(result['delta']['overall'][k])[0] for k,s in zip(keys,[-1,-1,1,1,1])]
    def sign(data):
        return '+' if min(data)>=0 and max(data)>0 else '-' if max(data)<=0 and min(data)<0 else '0'
    label=sign(benefits[:2])+sign(benefits[2:])
    dominant='UNDETERMINED'
    cost=None
    if core is not None and jtt_core is not None:
        require(all(isfinite(x) and x>0 for x in (core,jtt_core)),'invalid cost')
        cost=jtt_core-core
        dominant={'+':ARM,'-':JTT,'0':'NO_STRICT_DOMINANCE'}[sign(benefits+[cost])]
    return dict(descriptive='other' if '0' in label else label,pareto_dominant=dominant,
                left_benefits=dict(zip(keys+['core_flop'],benefits+[cost])))
