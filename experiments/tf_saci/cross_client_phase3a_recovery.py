"""Accept the OpenI Seed 1 triplet before any evaluation."""
import argparse
import json
from pathlib import Path, PurePosixPath

from scripts.openi_tf_saci_phase2b_entry import sha, write
from scripts.openi_tf_saci_phase3a_entry import ARMS, PROTO

from .cross_client_phase2b_recovery import accept_arm, require
from .cross_client_phase3a_train import phase3_config


def expected_config(actual, arm):
    initial = PurePosixPath(actual["checkpoints"]["load_dir"])
    root = initial.parent
    require(initial.name == "initialization" and root.name == f"tf_saci_phase3a_{arm}_s1",
            "Wrong Seed 1 initialization root")
    return phase3_config(root/"training_input", root/"results"/arm, arm, initial, "cuda")


def accept(downloads, preflight, output):
    import torch
    torch.set_num_threads(1)
    policy=json.loads(PROTO.read_bytes())
    pre=json.loads(preflight.read_bytes())
    require(pre["status"]=="CPU_LAUNCH_CHECK_PASSED", "CPU preflight not passed")
    pins=pre["runtime_pins"]
    records={}
    for a in ARMS:
        records[a]=accept_arm(downloads,a,pins,policy,pre["initialization_tensor_sha256"],
                              {key:value for key,value in pre["bias_cache_receipt"].items() if key.startswith(a+"/")},
                              prefix=f"tf_saci_phase3a_{a}_s1",expected_config=expected_config)
        require(records[a]["runtime"]["training_seed"]==1 and records[a]["runtime"]["partition_seed"]==0,
                "Wrong training or partition seed")
    pairings=[entry["pairing_sha256"] for entry in records.values()]
    require(all(pins==pairings[0] for pins in pairings), "Private/public/audit or actual compute pairing drift")
    envs=[{k:v for k,v in entry["runtime"]["environment"].items() if k!="gpu_uuid"} for entry in records.values()]
    require(all(env==envs[0] for env in envs), "Environment differs across the triplet")
    write(output,{"status":"TRAINING_TRIPLET_ACCEPTED","training_arms":records,
                  "preflight_sha256":sha(preflight),"strict_seed":1})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("downloads","preflight","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    args=p.parse_args()
    accept(args.downloads.resolve(),args.preflight.resolve(),args.output.resolve())
