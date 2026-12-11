from copy import deepcopy

import pytest

from experiments.tf_saci.cross_client_phase3a_decision import decide


@pytest.fixture
def matched():
    base={"wcca":15.,"cfg":28.,"mixed_by_class":{"5":{"pooled":40.,"clients":[40.]*4}}}
    arms={key:deepcopy(base) for key in ("m0","m1","m2")}
    pair={"dsa":{"delta":-.015,"source_bootstrap_95":[-.019,-.009]},
          "clean":{"delta":1.,"source_bootstrap_95":[.1,2.]},
          "mixed":{"delta":1.,"source_bootstrap_95":[.1,2.]},
          "per_client":{"dsa":[-.015]*4,"clean":[1.]*4,"mixed":[1.]*4}}
    return arms,deepcopy(pair),deepcopy(pair)


def test_pass_and_technical_hold(matched):
    assert decide(*matched,technical_pass=True)["decision"]=="REPLICATION_PASS"
    assert decide(*matched,technical_pass=False)["decision"]=="TECHNICAL_HOLD"


def test_tail_and_class_limits_are_strict_where_specified(matched):
    arms,_,_=matched
    arms["m0"]["wcca"]=12.
    arms["m2"]["wcca"]=12.
    arms["m2"]["cfg"]=30.
    arms["m2"]["mixed_by_class"]["5"]={"pooled":32.,"clients":[25.,34.,34.,35.]}
    assert decide(*matched,technical_pass=True)["decision"]=="REPLICATION_PASS"
    arms["m2"]["mixed_by_class"]["5"]["clients"][0]=24.9
    assert decide(*matched,technical_pass=True)["decision"]=="DIAGNOSTIC_HOLD"


def test_stop_precedes_diagnostic_and_exact_boundaries(matched):
    arms,_,vs0=matched
    arms["m2"]["cfg"]=33.25
    vs0["dsa"]["source_bootstrap_95"]=[-.010,0.]
    assert decide(*matched,technical_pass=True)["decision"]=="SCIENTIFIC_HOLD"
    vs0["dsa"]["source_bootstrap_95"]=[-.00999,0.]
    assert decide(*matched,technical_pass=True)["decision"]=="STOP"


def test_wcca_lower_than_m0_holds_even_when_main_paths_pass(matched):
    arms,_,_=matched
    arms["m2"]["wcca"]=14.75
    decision=decide(*matched,technical_pass=True)
    assert not decision["gate_c"]["tail"]["wcca_vs_m0"]["pass"]
    assert decision["decision"]=="DIAGNOSTIC_HOLD"
