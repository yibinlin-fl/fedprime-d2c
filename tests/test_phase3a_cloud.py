"""CPU only. Use dummy checkpoint bytes and synthetic outputs; no model execution."""
import io
import tarfile
import hashlib
from types import SimpleNamespace

import pytest
from scripts import openi_phase3a_dev as cloud


def test_lock_and_historical_reuse():
    with pytest.raises(ValueError, match="fingerprint"):
        cloud.contract("bridge", "exports", "0"*64)
    with pytest.raises(ValueError, match="reuse"):
        cloud.contract("bridge", "terminal", cloud.fingerprint())
    pins = cloud.contract("formal", "exports", cloud.fingerprint())
    assert [sum(len(x["endpoints"]) for x in pins[k]["models"].values())
            for k in ("bridge","formal")] == [8,12]


@pytest.mark.parametrize("source", ["exports","terminal"])
def test_scoped_terminal_read(tmp_path, source):
    path = tmp_path / ("model.tar.gz" if source == "exports" else cloud.TERMINAL)
    prefix = "outputs/m2/checkpoints/" if source=="exports" else "m2/"
    with tarfile.open(path, "w:gz") as t:
        for member in ["round_020/client_0.pt", "client_0.pt", "../../untrusted"]:
            x=tarfile.TarInfo(prefix+member)
            x.size=3
            t.addfile(x,io.BytesIO(b"abc"))
    hashes={"client_0.pt": hashlib.sha256(b"abc").hexdigest()}
    slot=dict(file=path.name,sha256=cloud.sha(path),endpoints=hashes)
    pins=dict(formal={"models":{"m2":slot}},terminal_sha256=cloud.sha(path))
    target=tmp_path/"dest"
    cloud.terminal_files([tmp_path],pins,"formal",source,target)
    assert [p for p in target.rglob("*") if p.is_file()]==[target/"m2/client_0.pt"]
    hashes["client_0.pt"]="bad"
    with pytest.raises(ValueError, match="pin mismatch"):
        cloud.terminal_files([tmp_path],pins,"formal",source,None)


def test_no_weights_in_output(tmp_path):
    pred=tmp_path/"pred"
    (pred/"m2").mkdir(parents=True)
    (pred/"m2/client_0.pt").write_bytes(b"weight")
    f=pred/"m2/client_0.npz"
    f.write_bytes(b"prediction")
    dest=tmp_path/"bundle.tar.gz"
    cloud.package(pred,dest,{"outputs":{"m2":{f.name:cloud.sha(f)}}})
    with tarfile.open(dest) as t:
        assert t.getnames()==["INFERENCE_RUN.json","m2/client_0.npz"]


def test_no_gpu_or_training_and_bridge_environment_fail_closed(tmp_path,monkeypatch):
    import torch
    import sys
    testdir=tmp_path/"job"
    monkeypatch.setattr(cloud,"ROOT",testdir)
    monkeypatch.setattr(cloud,"os",SimpleNamespace(name="posix",environ={}))
    monkeypatch.setattr(sys,"argv",["entry","--mode","formal","--weights","exports",
                                    "--code_sha256","test","--bridge_env_sha256","invalid"])
    monkeypatch.setattr(cloud,"prepare_c2net",lambda:SimpleNamespace(output_path="out",dataset_path="data"))
    monkeypatch.setattr(cloud,"contract",lambda *_:{})
    monkeypatch.setattr(cloud,"terminal_files",lambda *_:None)
    monkeypatch.setattr(cloud,"prepare_views",lambda *_:None)
    monkeypatch.setattr(cloud,"environment",lambda *_:{"gpu_name":"fake"})
    monkeypatch.setattr(cloud,"predict",lambda *_:pytest.fail("Must not reach inference"))
    sent=[]
    monkeypatch.setattr(cloud,"upload",lambda ctx,paths:sent.extend(paths))
    with pytest.raises(ValueError,match="environment differs"):
        cloud.main()
    assert len(sent)==2 and all(p.suffix in (".json",".log") for p in sent)
    assert not torch.cuda.is_initialized()
