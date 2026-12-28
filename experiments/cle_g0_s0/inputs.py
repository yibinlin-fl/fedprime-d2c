"""Only pinned archives. No fallback to directories or alternate versions."""
from pathlib import Path,PurePosixPath
import tarfile,shutil
from .contract import ERM,CCRD,T,identity,require,read,sha

def select(src,dst,expected,*,only_i0=False):
    if only_i0:
        require(set(expected)=={f'initial_states/client_{i}.pt' for i in range(4)},'I0 whitelist')
    todo=dict(expected)
    seen=set()
    with tarfile.open(src,'r|gz') as t:
        for m in t:
            n=m.name
            require(n not in seen and not n.startswith('/') and '..' not in PurePosixPath(n).parts
                    and chr(92) not in n and (m.isfile() or m.isdir()),'unsafe archive')
            seen.add(n)
            if m.isdir() or (only_i0 and n not in expected):
                continue
            require(n in todo and 0<m.size<=256*2**20,'unexpected member')
            target=dst/n
            require(target.resolve().is_relative_to(dst.resolve()),'unsafe target')
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as out:
                shutil.copyfileobj(t.extractfile(m),out,length=1<<20)
            require(sha(target)==todo.pop(n),'member '+n)
    require(not todo,'missing member')

def inventory(roots,p):
    identity(p)
    found={}
    expected={x['filename']:k for k,x in p['inputs'].items()}
    require(len(expected)==len(p['inputs']),'duplicate filename')
    for root in roots:
        for q in root.rglob('*'):
            if q.is_dir():continue
            require(q.is_file() and not q.is_symlink() and q.name in expected
                    and q.resolve().is_relative_to(root.resolve()),'extra or unpacked input')
            k=expected[q.name]
            require(k not in found,'duplicate input')
            found[k]=q
    require(set(found)==set(p['inputs']),'missing input')
    for k,path in found.items():
        x=p['inputs'][k]
        require(path.stat().st_size==x['bytes'] and sha(path)==x['sha256'],'archive '+k)
    return found

def stage(roots,root,p):
    paths=inventory(roots,p)
    g=read(T/'v012_next_s1.json')['gamma0']
    inp=root/'training_input'
    select(paths['train'],inp,dict(g['members'],**{'TRAINING_INPUT.json':g['manifest_sha256']}))
    require(read(inp/'TRAINING_INPUT.json')==dict(role='training_only',partition_seed=0,gamma=0,
            rho=.5,alpha=1,files=g['members']),'gamma0')
    select(paths['gate'],inp,p['i0_files'],only_i0=True)
    side=None
    if p['arm']==CCRD:
        side=root/'ccrd_bias'
        select(paths['bias'],side,{f'client_{i}.npz':h for i,h in p['bias']['clients'].items()})
    return inp,side
