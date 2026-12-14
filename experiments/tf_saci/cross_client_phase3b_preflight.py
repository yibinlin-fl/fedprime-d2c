"""CPU pairing replay only. No model training or real predictions."""
import argparse
import gzip
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
from unittest.mock import patch

from scripts import openi_tf_saci_phase3b_entry as entry
from . import cross_client_phase3a_train as parent
from .cross_client_phase3a_preflight import phase3_arm
from .cross_client_phase2a_audit import sha
from .cross_client_phase3b_train import ARM, MEMBERS, POLICY, PROTO, lf, prepare


def pack(folder):
    path = folder/entry.BIAS
    if not path.exists():
        with path.open("xb") as out, gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w|") as tar:
                for key in MEMBERS:
                    data = (folder/key).read_bytes()
                    info = tarfile.TarInfo(key)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
    with tarfile.open(path) as tar:
        assert tar.getnames() == MEMBERS
        for key in MEMBERS:
            assert tar.extractfile(key).read() == (folder/key).read_bytes()
    return sha(path)


def run(workspace, out):
    if not __debug__:
        raise ValueError("Enable assertions")
    local = workspace/"local_runs"
    hist = local/"tf_saci_cross_client_phase3a_20261211"
    assert lf(PROTO.with_name("cross_client_phase3a_protocol.json")) == POLICY["parent_protocol_lf_sha256"]
    f = POLICY["frozen"]
    archives = [(local/"tf_saci_gate1_pilot_20261125"/entry.TRAIN_ARCHIVE, f["input_archive_sha256"]),
                (local/"tf_saci_stage5a_20261208"/entry.INIT_ARCHIVE, f["initialization_archive_sha256"]),
                (out.parent/"phase3a_cloud_eval_20261212/inputs"/entry.DEV, POLICY["evaluation"]["dev_sha256"]),
                (hist/"PHASE3A_CPU_PREFLIGHT.json", POLICY["phase3a_preflight_sha256"]),
                (hist/"PHASE3A_TRAINING_ACCEPTANCE.json", POLICY["phase3a_training_acceptance_sha256"])]
    pins = {str(path):sha(path, expected) for path,expected in archives}
    ref = json.loads(archives[-2][0].read_bytes())["arms"]
    history = json.loads(archives[-1][0].read_bytes())
    assert history["status"] == "TRAINING_TRIPLET_ACCEPTED"
    for record in history["training_arms"].values():
        assert record["pairing_sha256"] == POLICY["training_pairing"]
        entry.check_env(record["runtime"]["environment"])
        entry.check_training(record["runtime"])
    actual = history["training_arms"]["m2"]["runtime_config"]
    initial = PurePosixPath(actual["checkpoints"]["load_dir"])
    expected = parent.phase3_config(initial.parent/"training_input", initial.parent/"results/m2",
                                    ARM, initial, "cuda")
    expected["names"] = f["architectures"]
    assert expected == {**actual, "stage5a":dict(actual["stage5a"], arm=ARM)}
    folder = out/"analysis/preflight"
    folder.mkdir()
    def factory(train, unused_cache, unused_receipt, arm, unused_init, into, device):
        assert arm == ARM and device == "cpu"
        return prepare(train, out/"inputs", hist/"initialization", into, device)
    with patch.object(parent,"prepare_experiment",factory):
        phase3_arm(workspace, folder, ARM)
    cpu = json.loads((folder/ARM/"CPU_ARM.json").read_bytes())
    for arm in ("m0","m1","m2"):
        assert ref[arm]["bias_clients_verified"] == (0 if arm=="m0" else 4)
        assert cpu == dict(ref[arm],bias_clients_verified=4)
    result = dict(status="CPU_REPLAY_PASS", archive_pins=pins, arm=cpu,
                  same_except_arm_at_same_paths=True, sidecar_sha256=pack(out/"inputs"),
                  private_sampler_rows=655360, transformed_first_batches=160,
                  public_batches=4, audit_batches_per_client=1, model_forward_count=0,
                  actual_cloud_pairing="PENDING")
    entry.write(folder/"PREFLIGHT.json",result)
    print(result["status"],result["sidecar_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.workspace, args.out)
