"""Engineering smoke and separately authorized external CINIC-10 evaluation."""

import argparse
from pathlib import Path

import numpy as np
import torch

from fedprime.engine.cle_v2_factorial import compute_operator_dsa
from scripts.analyze_cle_v2_factorial import infer_arm, load_grid
from scripts.analyze_cle_v2_mechanism_stage1 import grid_accuracy

from .cc_mix_evaluate import accuracy, check_models, read_split, slices
from .gate0 import read_json, sha256, verify, write_json
from .pilot_evaluate import group_metrics
from .ssa_mixstyle_evaluate import ARMS, HISTORIC, bootstrap_scores, contrast, dense_corrupted
from .stage4a_cinic import CLASSES
from .stage4a_diagnose import PROTOCOL


def verified_asset(root, expected_sha, mode, approved):
    if mode=="full" and not approved:
        raise ValueError("Full external confirmation requires explicit approved execution")
    verify(root/"manifest.json",expected_sha)
    manifest=read_json(root/"manifest.json")
    options=read_json(PROTOCOL)["external"]
    asset_mode="engineering_only" if mode=="smoke" else "confirmation_locked_candidate"
    count=options["engineering_per_class"] if mode=="smoke" else options["confirmation_per_class"]
    if (manifest["mode"]!=asset_mode or manifest["classes"]!=list(CLASSES)
        or manifest["class_counts"]!=[count]*10 or manifest["sources"]!=count*10
        or manifest["external_protocol_sha256"]!=sha256(PROTOCOL)):
        raise ValueError("Wrong external evaluation role or configuration")
    for name,digest in manifest["files"].items():
        target=root/name
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError("Unexpected manifest path")
        verify(target,digest)
    source=read_json(root/"SOURCE_MANIFEST.json")
    source_split=options["engineering_split"] if mode=="smoke" else options["confirmation_split"]
    if ([entry["source_position"] for entry in source]!=list(range(manifest["sources"]))
        or not all(entry["original_split"]==source_split for entry in source)
        or len({entry["imagenet_source"] for entry in source})!=manifest["sources"]):
        raise ValueError("Wrong or nonunique external source identities")
    return manifest,source


def evaluate(root, expected_sha, stage3_freeze, output, device, mode, approved=False):
    manifest,source=verified_asset(root,expected_sha,mode,approved)
    protocol=read_json(PROTOCOL)
    verify(stage3_freeze,protocol["stage3_freeze_sha256"])
    locks=read_json(stage3_freeze)["arm_locks"]
    if tuple(locks)!=(*HISTORIC,*ARMS):
        raise ValueError("Unexpected Stage 3 reference arms")
    wanted=HISTORIC[:1] if mode=="smoke" else tuple(locks)
    for arm in wanted:
        pin=locks[arm]
        chks=pin["checkpoint_sha256_by_round"]["40"] if "checkpoint_sha256_by_round" in pin else pin["sha256"]
        check_models(Path(pin["checkpoint_root"]),chks)
    grid,labels,operators,binding=load_grid(root)
    if ([entry["label"] for entry in source]!=labels.tolist()
        or manifest["operators"]!=operators):
        raise ValueError("External grid source/label mismatch")
    n=len(labels)
    keep=np.ones(n,bool)
    split=root/"data/gamma09"
    clean_dir,corrupt_dir=split/"test_clean",split/"test_balanced"
    c_source=np.load(clean_dir/"test_source_ids.npy",allow_pickle=False)
    r_source=np.load(corrupt_dir/"test_source_ids.npy",allow_pickle=False)
    op=np.load(corrupt_dir/"test_corruption_ids.npy",allow_pickle=False)
    if not np.array_equal(np.sort(c_source),np.arange(n)) or len(op)!=15*n:
        raise ValueError("External source multiplicities do not match protocol")
    rows,draws={},{}
    if mode=="full":
        rng=np.random.default_rng(manifest["source_bootstrap_seed"])
        weights=np.stack([np.bincount(rng.integers(n,size=n),minlength=n)
                          for _ in range(manifest["source_bootstrap_draws"])]).astype(float)
    output.mkdir(parents=True,exist_ok=False)
    for arm in wanted:
        checkpoint=Path(locks[arm]["checkpoint_root"])
        prob=infer_arm(checkpoint,grid,device,128)
        dsa=compute_operator_dsa(prob,labels,binding)
        grid_hits=prob.argmax(-1)==labels[None,:,None]
        clean,c_label,_=read_split(clean_dir,checkpoint,device,keep)
        corrupt,r_label,_=read_split(corrupt_dir,checkpoint,device,keep)
        if (not np.isfinite(prob).all() or not np.array_equal(c_label,labels[c_source])
            or not np.array_equal(r_label,labels[r_source])):
            raise ValueError("External views do not match their source labels")
        dense=dense_corrupted(corrupt,r_source,op,n,len(operators))
        sorted_clean=clean[:,np.argsort(c_source)]
        u,v=accuracy(clean),accuracy(corrupt)
        mixed=(np.array(u["clients"])+v["clients"])/2
        rows[arm]={"dsa":dsa.pooled,"dsa_by_client":dsa.client.tolist(),"clean":u,"corrupted":v,
                   "mixed":{"pooled":float(mixed.mean()),"clients":mixed.tolist()},
                   "operator_grid":grid_accuracy(prob,labels),**group_metrics(corrupt,r_label,op),
                   "per_client_groups":[group_metrics(x[None],r_label,op) for x in corrupt],
                   "clean_by_class":slices(clean,c_label),"corrupt_by_class":slices(corrupt,r_label),
                   "corrupt_by_operator":slices(corrupt,op),
                   "grid_by_operator":{name:accuracy(grid_hits[:,:,i]) for i,name in enumerate(operators)},
                   "grid_by_class":{int(c):accuracy(grid_hits[:,labels==c].reshape(4,-1)) for c in np.unique(labels)}}
        if mode=="full":
            draws[arm]=bootstrap_scores(weights,labels,sorted_clean,dense,grid_hits,dsa)
            np.save(output/f"{arm}_paired_probabilities.npy",prob,allow_pickle=False)
            np.savez_compressed(output/f"{arm}_source_correct.npz",clean=sorted_clean,corrupted=dense)
    if mode=="smoke":
        write_json(output/"ENGINEERING_SMOKE.json",{
            "status":"passed","asset_role":manifest["mode"],"manifest_sha256":expected_sha,"sources":n,
            "operators":15,"checked_model_arm":wanted[0],"client_checkpoints_loaded":4,
            "checks":["hashes","class/split identity","CIFAR-10 normalization","paired DSA",
                      "Clean/Corrupted/Mixed/Grid","WCCA/CFG","label/operand pairing","finite probabilities"],
            "scientific_results_written":False,
        })
    else:
        contrasts={arm:{control:contrast(rows,draws,{arm:1,control:-1})
                        for control in (HISTORIC[0],ARMS[0]) if control!=arm} for arm in wanted}
        write_json(output/"EXTERNAL_RESULTS.json",{
            "manifest_sha256":expected_sha,"checkpoint_lock_sha256":sha256(stage3_freeze),
            "scope":"CINIC-10 ImageNet-only external source, fixed source bootstrap; one training seed",
            "rows":rows,"contrasts":contrasts,"operators":operators,"sources":n,
        })


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("asset","stage3-freeze","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--manifest-sha256",required=True)
    parser.add_argument("--mode",choices=("smoke","full"),default="smoke")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--confirm-external",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.asset.resolve(),args.manifest_sha256,args.stage3_freeze.resolve(),
             args.output.resolve(),torch.device(args.device),args.mode,args.confirm_external)


if __name__=="__main__":
    main()
