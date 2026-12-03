"""Build CINIC-10 ImageNet-origin evaluation assets from a pinned tar stream."""

import argparse
import csv
import gzip
import hashlib
import io
import pickle
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
from scipy.fft import dctn

from fedprime.data.loaders import _cifar10_train_from_tar, cifar100_train_images_from_tar
from scripts.prepare_cle_v2_factorial_data import EVAL_SEED, make_test_arrays, write_arrays

from .audit_dev_sources import MAIN_PATH
from .cc_mix_data import load_moderate
from .gate0 import REPO, read_json, sha256, verify, write_json
from .stage4a_diagnose import PROTOCOL


CLASSES = ("airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck")
SPLITS = ("train","valid","test")
IMAGE = re.compile(r"(n\d{8})_(\d+)\.png\Z")
CIFAR = re.compile(r"cifar-?10-(?:train|test)-\d+\.png\Z")
META = ("README.md","imagenet-contributors.csv","synsets-to-cifar-10-classes.txt")


def normalized(name):
    path=PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid release member path: {name}")
    return path.as_posix()


def archive_receipt(path,settings):
    if path.stat().st_size!=settings["archive_bytes"]:
        raise ValueError("CINIC-10 archive size does not match Edinburgh release")
    md5=hashlib.md5(usedforsecurity=False)
    sha=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            md5.update(block)
            sha.update(block)
    if md5.hexdigest()!=settings["archive_md5"]:
        raise ValueError("CINIC-10 archive MD5 does not match official published value")
    return dict(path=str(path),bytes=path.stat().st_size,md5=md5.hexdigest(),sha256=sha.hexdigest(),
                official_url=settings["official_archive_url"])


def release_catalogue(path):
    listed,metadata={},{}
    cifar=Counter()
    with tarfile.open(path,"r|gz") as bundle:
        for member in bundle:
            if not member.isfile():
                continue
            clean=normalized(member.name)
            parts=PurePosixPath(clean).parts
            name=parts[-1]
            if name in META:
                if name in metadata:
                    raise ValueError(f"Duplicate archive metadata: {name}")
                metadata[name]=bundle.extractfile(member).read()
                continue
            if not name.endswith(".png"):
                continue
            split,category=parts[-3:-1]
            if split not in SPLITS or category not in CLASSES:
                raise ValueError(f"Unknown class/split: {clean}")
            match=IMAGE.fullmatch(name)
            if match is None:
                if not CIFAR.fullmatch(name):
                    raise ValueError(f"Unknown image origin: {clean}")
                cifar[(split,category)]+=1
                continue
            synset,id_part=match.groups()
            key=split,category,synset,int(id_part)
            if key in listed:
                raise ValueError(f"Duplicate ImageNet member: {key}")
            listed[key]=clean
    if set(metadata)!=set(META):
        raise ValueError("Archive provenance documentation is incomplete")
    lines=metadata["imagenet-contributors.csv"].decode("utf-8-sig").splitlines()
    documented=set()
    for synset,index,split,category in list(csv.reader(lines,skipinitialspace=True))[1:]:
        key=split.strip(),category.strip(),synset.strip(),int(index)
        if key in documented:
            raise ValueError(f"Duplicate row in published contributors: {key}")
        documented.add(key)
    if documented!=set(listed):
        raise ValueError(f"Archive and contributor list differ on {len(documented ^ set(listed))} members")
    counts=Counter((s,c) for s,c,_,_ in listed)
    expected=set((s,c) for s in SPLITS for c in CLASSES)
    if set(cifar)!=expected or set(counts)!=expected or set(cifar.values())!={2000} or set(counts.values())!={7000}:
        raise ValueError("Unexpected official CINIC release class/split counts")
    return listed,metadata,cifar,counts


def prescreen(catalogue,settings):
    identities=Counter((wnid,idx) for _,_,wnid,idx in catalogue)
    pools=defaultdict(list)
    for (split,c,wnid,idx),path in catalogue.items():
        if split not in (settings["confirmation_split"],settings["engineering_split"]):
            continue
        if identities[(wnid,idx)]!=1:
            continue
        identity=f"{wnid}_{idx}"
        ranking=hashlib.sha256(f"{settings['selection_seed']}/{split}/{c}/{identity}".encode()).hexdigest()
        pools[split,c].append((ranking,identity,path))
    take=settings["screen_per_class_per_split"]
    if any(len(pools[s,c])<take for s in (settings["confirmation_split"],settings["engineering_split"]) for c in CLASSES):
        raise ValueError("Too few independently identifiable candidates")
    candidates=[(s,c,identity,path) for (s,c),pool in sorted(pools.items())
                for _,identity,path in sorted(pool)[:take]]
    return candidates,{f"{s}/{c}":len(p) for (s,c),p in sorted(pools.items())},sum(v>1 for v in identities.values())


def decode_shortlist(path, candidates):
    lookup={item[3]:i for i,item in enumerate(candidates)}
    images=np.empty((len(candidates),32,32,3),dtype=np.uint8)
    seen=set()
    with tarfile.open(path,"r|gz") as bundle:
        for member in bundle:
            label=normalized(member.name)
            if label not in lookup or not member.isfile():
                continue
            payload=bundle.extractfile(member).read()
            with Image.open(io.BytesIO(payload)) as image:
                array=np.asarray(image.convert("RGB"))
            if array.shape!=(32,32,3) or lookup[label] in seen:
                raise ValueError(f"Unexpected selected image: {label}")
            images[lookup[label]]=array
            seen.add(lookup[label])
    if len(seen)!=len(candidates):
        raise ValueError("CINIC shortlist is incomplete in second stream")
    return images


def original_test(path,member):
    # This file is a checksum-pinned public CIFAR source used for image duplication checks.
    with tarfile.open(path,"r|gz") as archive:
        for entry in archive:
            if entry.name==member:
                batch=pickle.load(archive.extractfile(entry),encoding="latin1")
                return np.asarray(batch["data"],dtype=np.uint8).reshape(-1,3,32,32).transpose(0,2,3,1)
    raise ValueError(f"Missing official CIFAR source member: {member}")


def broad_reference(workspace,moderate,base):
    ten=workspace/"RAHFL-master/Dataset/cifar_10/cifar-10-python.tar.gz"
    hundred=moderate/"public/cifar-100-python.tar.gz"
    from .cc_mix_data import STAGE
    ten_digest=verify(ten,read_json(STAGE)["cifar10_archive_sha256"])
    hundred_digest=verify(hundred,base["public"]["sha256"])
    train10,_=_cifar10_train_from_tar(ten.parent)
    source={
        "CIFAR-10 train":train10,
        "CIFAR-10 original test":original_test(ten,"cifar-10-batches-py/test_batch"),
        "CIFAR-100 train":cifar100_train_images_from_tar(hundred.parent),
        "CIFAR-100 original test":original_test(hundred,"cifar-100-python/test"),
    }
    return source,{str(ten):ten_digest,str(hundred):hundred_digest}


def pixel_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def phashes(images):
    parts=[]
    for start in range(0,len(images),512):
        gray=images[start:start+512].astype(np.float32) @ np.array([.299,.587,.114],dtype=np.float32)
        small=dctn(gray,type=2,axes=(1,2),norm="ortho")[:,:8,:8].reshape(-1,64)
        bits=small>np.median(small[:,1:],axis=1,keepdims=True)
        bits[:,0]=False
        packed=np.packbits(bits,axis=1,bitorder="little").copy()
        parts.extend(int(x) for x in packed.view("<u8")[:,0])
    return parts


class NearIndex:
    """Find all hashes at Hamming distance <=4 using five disjoint bands."""
    def __init__(self, hashes):
        self.hashes=hashes
        self.buckets=[defaultdict(list) for _ in range(5)]
        for i,value in enumerate(hashes):
            for band,table in enumerate(self.buckets):
                table[(value>>(13*band)) & 8191].append(i)

    def matches(self,value,limit):
        possible=set()
        for band,table in enumerate(self.buckets):
            possible.update(table.get((value>>(13*band)) & 8191,()))
        return [(i,(self.hashes[i]^value).bit_count()) for i in sorted(possible)
                if (self.hashes[i]^value).bit_count()<=limit]


def screen_pixels(images,candidates,reference,settings):
    limit=settings["near_duplicate_dct_hash_max_hamming"]
    if limit!=4:
        raise ValueError("The declared verified Hamming search uses five fixed bands")
    exact_reference=defaultdict(list)
    ref_hash,ref_ids=[],[]
    for namespace,source in reference.items():
        ids=[f"{namespace}/{i}" for i in range(len(source))]
        ref_ids.extend(ids)
        ref_hash.extend(phashes(source))
        for identifier,image in zip(ids,source,strict=True):
            exact_reference[pixel_hash(image)].append(identifier)
    exact_local=defaultdict(list)
    candidate_hash=phashes(images)
    flip_hash=phashes(images[:,:,::-1,:])
    pixels=[pixel_hash(x) for x in images]
    for i,digest in enumerate(pixels):
        exact_local[digest].append(i)
    ref_near,local_near=NearIndex(ref_hash),NearIndex(candidate_hash)
    rejected={}
    for i,(p,flip) in enumerate(zip(candidate_hash,flip_hash,strict=True)):
        entries={"exact_reference":exact_reference.get(pixels[i],[]),
                 "exact_shortlist":[candidates[j][2] for j in exact_local[pixels[i]] if j!=i],
                 "near_reference":sorted({(ref_ids[j],d) for h in (p,flip) for j,d in ref_near.matches(h,limit)}),
                 "near_shortlist":sorted({(candidates[j][2],d) for h in (p,flip)
                                           for j,d in local_near.matches(h,limit) if j!=i})}
        if any(entries.values()):
            rejected[i]=entries
    # A flip comparison can be asymmetric under the median hash; exclude both endpoints.
    by_identity={item[2]:i for i,item in enumerate(candidates)}
    for i,reason in list(rejected.items()):
        for name,distance in reason.get("near_shortlist",[]):
            other=by_identity[name]
            if other not in rejected:
                rejected[other]={"near_shortlist_reciprocal":[(candidates[i][2],distance)]}
    return rejected,pixels


def archive_sources(output,catalogue,metadata):
    with (output/"IMAGENET_MEMBERS.csv.gz").open("xb") as raw:
        with gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as stream:
            with io.TextIOWrapper(stream,encoding="utf-8",newline="") as text:
                writer=csv.writer(text)
                writer.writerow(("split","class","wnid","imagenet_image_number","archive_member"))
                for key,member in sorted(catalogue.items()):
                    writer.writerow((*key,member))
    return {name:hashlib.sha256(value).hexdigest() for name,value in metadata.items()}


def expose_protocol(directory,images,labels,records,base,protocol,mode,provenance):
    directory.mkdir(parents=True,exist_ok=False)
    if EVAL_SEED!=protocol["external"]["corruption_seed"]:
        raise ValueError("Drift in frozen corruption generation seed")
    options=protocol["external"]
    ops=base["operators"]
    maps=base["class_operator_map"]
    if len(ops)!=15 or set(base["seen_operators"]).intersection(base["unseen_operators"]):
        raise ValueError("Invalid operator partition for external evaluation")
    if set(base["seen_operators"]+base["unseen_operators"])!=set(ops) or len(maps)!=4 or any(
        set(m)!=set(map(str,range(10))) or not set(m.values())<=set(ops) for m in maps.values()):
        raise ValueError("Invalid class/operator binding for external evaluation")
    source_ids=np.arange(len(labels),dtype=np.int64)
    ids={op:i for i,op in enumerate(ops)}
    write_json(directory/"SOURCE_MANIFEST.json",records)
    write_arrays(directory/"data/gamma09/test_clean",
                 dict(test_images=images,test_labels=labels,test_source_ids=source_ids))
    balanced=[make_test_arrays(images,labels,source_ids,base[tag],ids,fixed_severity=None)
              for tag in ("seen_operators","unseen_operators")]
    write_arrays(directory/"data/gamma09/test_balanced",
                 {k:np.concatenate([part[k] for part in balanced]) for k in balanced[0]})
    grid=make_test_arrays(images,labels,source_ids,ops,ids,fixed_severity=options["grid_severity"])
    write_arrays(directory/"evaluation/paired_dsa",grid)
    write_json(directory/"manifest.json",{
        "mode":mode,"classes":list(CLASSES),"class_operator_map":maps,"operators":ops,
        "seen_operators":base["seen_operators"],"unseen_operators":base["unseen_operators"],
        "sources":len(labels),"class_counts":np.bincount(labels,minlength=10).tolist(),
        "external_protocol_sha256":sha256(PROTOCOL),"source_provenance_sha256":provenance,
        "corruption_rng_seed":EVAL_SEED,"grid_severity":options["grid_severity"],
        "balanced_severities":[1,2,3,4,5],"mixed_clean_weight":.5,
        "source_bootstrap_seed":options["bootstrap_seed"],"source_bootstrap_draws":options["bootstrap_draws"],
        "allocator_sha256":sha256(REPO/"scripts/prepare_cle_v2_factorial_data.py"),
        "files":{p.relative_to(directory).as_posix():sha256(p) for p in sorted(directory.rglob("*")) if p.is_file()}})


def build(workspace,archive,output):
    protocol=read_json(PROTOCOL)
    settings=protocol["external"]
    original=archive_receipt(archive,settings)
    catalogue,meta,cifar,imagenet=release_catalogue(archive)
    candidates,pools,repeat_ids=prescreen(catalogue,settings)
    print(f"[cinic] {len(catalogue)} documented ImageNet members; decoding {len(candidates)} fixed shortlist views",flush=True)
    images=decode_shortlist(archive,candidates)
    moderate=workspace/"local_runs"/MAIN_PATH
    base=load_moderate(moderate)
    ref,ref_digest=broad_reference(workspace,moderate,base)
    red,pixels=screen_pixels(images,candidates,ref,settings)
    output.mkdir(parents=True,exist_ok=False)
    member_meta=archive_sources(output,catalogue,meta)
    screened={f"{s}/{c}":int(sum((p[0],p[1])==(s,c) and i in red for i,p in enumerate(candidates)))
              for s in (settings["confirmation_split"],settings["engineering_split"]) for c in CLASSES}
    recovery={}
    for mode,subset,count in (
        ("confirmation_locked_candidate",settings["confirmation_split"],settings["confirmation_per_class"]),
        ("engineering_only",settings["engineering_split"],settings["engineering_per_class"]),
    ):
        selected=[]
        for c in CLASSES:
            items=[i for i,p in enumerate(candidates) if p[:2]==(subset,c) and i not in red][:count]
            if len(items)!=count:
                raise ValueError(f"Frozen class target unavailable: {mode}/{c}")
            selected.extend(items)
        labels=np.array([CLASSES.index(candidates[i][1]) for i in selected],dtype=np.int64)
        records=[{"source_position":j,"imagenet_source":candidates[i][2],
                  "archive_member":candidates[i][3],"original_split":subset,
                  "label":int(labels[j]),"class":candidates[i][1],"rgb_sha256":pixels[i]} for j,i in enumerate(selected)]
        recovery[mode]=(selected,labels,records)
    test=recovery["confirmation_locked_candidate"][2]
    smoke=recovery["engineering_only"][2]
    if {x["imagenet_source"] for x in test}.intersection(x["imagenet_source"] for x in smoke):
        raise ValueError("Engineering and confirmation identities overlap")
    provenance_path=output/"PROVENANCE.json"
    write_json(provenance_path,{
        "archive":original,"release_license":settings["license"],"archive_embedded_metadata_sha256":member_meta,
        "imagenet_members":len(catalogue),"cifar_members_excluded":sum(cifar.values()),
        "split_class_imagenet_counts":{"/".join(k):n for k,n in sorted(imagenet.items())},
        "split_class_cifar_exclusions":{"/".join(k):n for k,n in sorted(cifar.items())},
        "imagenet_identity_duplicates":repeat_ids,"candidate_pool_after_identity_check":pools,
        "screened_shortlist_n":len(candidates),"excluded_shortlist_n":len(red),"excluded_by_split_and_class":screened,
        "duplicate_reasons":dict(Counter(reason for v in red.values() for reason,items in v.items() if items)),
        "duplicate_evidence":{candidates[i][3]:v for i,v in red.items()},
        "frozen_label_mapping":dict(enumerate(CLASSES)),"known_reference_count":{k:len(v) for k,v in ref.items()},
        "known_reference_archive_sha256":ref_digest,
        "duplicate_method":"exact RGB SHA-256; 63 AC 2D-DCT sign/median bits; up to 4 Hamming with horizontal flip",
        "selection":settings,"sources_selected":{k:len(v[0]) for k,v in recovery.items()},
        "historical_boundary":"Covered public CIFAR source universes, including known internal Dev and prior CIFAR evaluations. No archived sealed benchmark arrays/predictions were opened. Unavailable historical assets and cross-domain near duplicates remain unverified.",
        "independence":"qualified external-source holdout candidate; not independently certified",
        "asset_policy":"No model selection or prediction on confirmation; valid/test identities are distinct and no screened group is shared.",
    })
    for mode,(selected,labels,records) in recovery.items():
        expose_protocol(output/mode,images[selected],labels,records,base,protocol,mode,sha256(provenance_path))
    write_json(output/"EXTERNAL_FREEZE.json",{
        "source_catalogue_sha256":sha256(output/"IMAGENET_MEMBERS.csv.gz"),"provenance_sha256":sha256(provenance_path),
        "asset_manifest_sha256":{mode:sha256(output/mode/"manifest.json") for mode in recovery},
        "frozen_protocol_sha256":sha256(PROTOCOL)})
    print(f"[cinic] screened {len(candidates)} candidates, excluded {len(red)}; froze 1,000 external and 20 engineering sources",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("workspace","archive","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    build(args.workspace.resolve(),args.archive.resolve(),args.output.resolve())


if __name__=="__main__":
    main()
