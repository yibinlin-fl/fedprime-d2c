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
    """Select pinned archives, never consume generated mount metadata or loose data."""
    from scripts.openi_tf_saci_stage5a_entry import locate
    identity(p)
    roots=tuple(roots)
    expected={x['filename']:k for k,x in p['inputs'].items()}
    require(len(expected)==len(p['inputs']),'duplicate filename')
    found={}
    for name,k in expected.items():
        # Use the same unique resolved archive as E01 and the later Dev reader.
        try:
            path=locate(roots,name)
        except ValueError as exc:
            raise ValueError(f"{p['arm']} {k}: {exc}. Mount the original archive, not just extracted files.") from exc
        require(any(path.is_relative_to(root.resolve()) for root in roots),
                f"{k}: resolved target outside dataset mount: {name}")
        x=p['inputs'][k]
        size=path.stat().st_size
        require(size==x['bytes'],f"{k}: {name} expected {x['bytes']} bytes, got {size}")
        require(sha(path)==x['sha256'],f"{k}: SHA-256 mismatch for {name}")
        found[k]=path

    # Reject unintended training sidecars. Ignore platform files and extracted
    # copies: only the verified archives above can reach select() or Dev.
    for root in roots:
        for q in root.rglob('*'):
            if q.name in expected or q.is_dir():
                continue
            name=q.name.lower()
            if name.endswith(('.tar.gz','.tgz','.tar','.zip','.tar.xz','.tar.bz2')):
                if name=='cifar-100-python.tar.gz' and q.parent.name=='public':
                    continue
                if q.resolve() not in found.values():
                    raise ValueError(f"unexpected mounted archive: {q.name!r}")
            if name.endswith('.u8') or (p['arm']==ERM and name in {f'client_{i}.npz' for i in range(4)}):
                raise ValueError(f"unexpected training sidecar: {q.name!r}")
    print(f"[{p['arm']}] verified {len(found)} pinned input archives",flush=True)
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
