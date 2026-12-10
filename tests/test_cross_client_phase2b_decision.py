from fractions import Fraction
from unittest import TestCase

from experiments.tf_saci.cross_client_phase2b_decision import decide


def pair(dsa=-.005, ci=(-.007,-.001), clean="0", mixed="0", mci=(-.1,.1), per_dsa=(-.005,)*4, worst=None):
    def row(x,bounds):
        return {"delta":x,"source_bootstrap_95":bounds}
    c,m=Fraction(clean),Fraction(mixed)
    return {"dsa":row(dsa,ci),"clean":row(c,(-2.,2.)),"mixed":row(m,mci),
            "per_client":{"dsa":list(per_dsa),"clean":[c]*3+[c if worst is None else Fraction(worst)],"mixed":[m]*4}}


class Phase2BGatesTest(TestCase):
    def setUp(self):
        self.history=pair(-.01,(-.02,-.001),"-1","-1",worst="-3")

    def test_debias_equality_and_red_flag_strict(self):
        main=pair(clean="-.5",mixed="-.5",per_dsa=(.02,-.02,-.01,-.01),worst="-3")
        self.assertEqual(decide(main,self.history,technical_pass=True)["decision"],"SCREENING_PASS")
        main["per_client"]["dsa"][0]=.0200001
        result=decide(main,self.history,technical_pass=True)
        self.assertEqual(result["decision"],"DIAGNOSTIC_HOLD")
        self.assertEqual(result["local_dsa_red_flag_clients"],[0])

    def test_utility_path_clean_point_mixed_lower_dsa_upper_equality(self):
        main=pair(0,(-.001,.002),".8",".8",mci=(.1,1.8))
        r=decide(main,self.history,technical_pass=True)
        self.assertEqual(r["decision"],"SCREENING_PASS")
        self.assertFalse(r["path_debias"]["pass"])
        main["mixed"]["source_bootstrap_95"]=(0,1.8)
        self.assertEqual(decide(main,self.history,technical_pass=True)["decision"],"SCIENTIFIC_HOLD")

    def test_path_one_upper_zero_and_history_failure_hold(self):
        self.assertEqual(decide(pair(ci=(-.02,0)),self.history,technical_pass=True)["decision"],"SCIENTIFIC_HOLD")
        history=pair(-.009,(-.015,-.003))
        self.assertEqual(decide(pair(),history,technical_pass=True)["decision"],"SCIENTIFIC_HOLD")

    def test_stop_prior_to_red_flag_and_historical_effect_excluded(self):
        m=pair(worst="-3.001",per_dsa=(.021,0,0,0))
        self.assertEqual(decide(m,self.history,technical_pass=True)["decision"],"STOP")
        self.assertEqual(decide(pair(),pair(-.006,(-.009,-.001)),technical_pass=True)["decision"],"STOP")
        self.assertEqual(decide(pair(.005,(.00201,.007)),self.history,technical_pass=True)["decision"],"STOP")
        self.assertEqual(decide(pair(clean="-.50001"),self.history,technical_pass=True)["decision"],"STOP")

    def test_technical_hold_precedence_and_malformed(self):
        self.assertEqual(decide(None,None,technical_pass=False)["decision"],"TECHNICAL_HOLD")
        self.assertEqual(decide(pair(ci=(.02,.01)),self.history,technical_pass=True)["decision"],"TECHNICAL_HOLD")
        self.assertEqual(decide(pair(per_dsa=(0,0,0,float("nan"))),self.history,technical_pass=True)["decision"],"TECHNICAL_HOLD")
