import io
import json

import pytest

from experiments.tf_saci import phase3a_intermittent as probe


@pytest.mark.parametrize("temp,result", [(67,"ok"), (68,"pause"), (74,"pause"),
                                         (75,"stop_75"), (82,"stop_75"), (83,"stop_83")])
def test_temperature_boundaries(temp, result):
    assert probe.action(temp, [], 0) == result


def test_rise_and_resource_limits():
    assert probe.action(63, [(0,53)], 2) == "stop_rise"
    assert probe.action(67, [(0,52)], 5) == "stop_rise"
    assert not probe.memory_stop(65,4096,10000,20000*probe.MIB,1280)
    for mem, spare, limit in [(80,1280,20000*probe.MIB),(65,1023,20000*probe.MIB),(65,1280,None)]:
        assert probe.memory_stop(mem,4096,10000,limit,spare)


def test_fresh_read_on_every_observation_and_stop(monkeypatch):
    samples = iter([(58, 512, 3584),(58,512,3584),(83,512,3584)])
    log = io.StringIO()
    monkeypatch.setattr(probe,"memory_stop",lambda *_:False)
    watch = probe.Watch(lambda:next(samples), log)
    watch.check("first")
    watch.check("second")
    with pytest.raises(RuntimeError, match="stop_83"):
        watch.check("third")
    rows = list(map(json.loads,log.getvalue().splitlines()))
    assert [r["seq"] for r in rows] == [1,2,3]
    assert [r["gpu_c"] for r in rows] == [58,58,83]


def test_cooling_requires_continuous_recovery(monkeypatch):
    clock = [0]
    monkeypatch.setattr(probe.time,"monotonic",lambda:clock[0])
    monkeypatch.setattr(probe.time,"sleep",lambda s:clock.__setitem__(0,clock[0]+s))
    watch = probe.Watch(None,None)
    monkeypatch.setattr(watch, "read", lambda _: 68 if clock[0] in (0,9) else 59)
    watch.check("test")
    assert clock[0] >= 12 and watch.pauses == 1
    monkeypatch.setattr(watch, "read", lambda _: 61)
    with pytest.raises(RuntimeError, match="timeout"):
        watch.cool("test",10)


def test_sensor_failure_propagates():
    def broken():
        raise RuntimeError("driver error")
    with pytest.raises(RuntimeError, match="driver error"):
        probe.Watch(broken,io.StringIO()).check("test")


def test_during_batch_fault_latches_even_if_it_cools(monkeypatch):
    watch = probe.Watch(None, io.StringIO())
    sampled = probe.threading.Event()
    def read(phase):
        if phase.endswith("active"):
            sampled.set()
            raise RuntimeError("stop_83")
        return 55
    monkeypatch.setattr(watch, "read", read)
    with pytest.raises(RuntimeError, match="stop_83"):
        watch.work("batch", sampled.wait, 1)


def test_during_batch_pause_latches(monkeypatch):
    watch = probe.Watch(None, io.StringIO())
    sampled = probe.threading.Event()
    def read(phase):
        if phase.endswith("active") and not sampled.is_set():
            sampled.set()
            return 68
        return 59
    calls = []
    monkeypatch.setattr(watch, "read", read)
    monkeypatch.setattr(watch, "cool", lambda phase, delay: calls.append(delay))
    assert watch.work("batch", sampled.wait, 1)[0]
    assert calls == [10]
