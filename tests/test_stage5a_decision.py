"""Exercise frozen decision boundaries without training data or models."""

import unittest

import numpy as np

from experiments.tf_saci.stage5a_decision import allocation_evidence, decide, exact_client_pp, wcca_cells, wcca_gate


def metric(point, low=None, high=None):
    return {"delta": point, "source_bootstrap_95": [point if low is None else low, point if high is None else high]}


def pair(dsa, clean=0.0, mixed=0.0):
    return {"dsa": dsa, "clean": metric(clean), "mixed": metric(mixed),
            "per_client": {"clean": [0] * 4, "mixed": [0] * 4}}


class Stage5ADecisionTest(unittest.TestCase):
    def setUp(self):
        self.a6_erm = pair(metric(-.010, -.012, -.001), -1, -1)
        self.a6_ber = pair(metric(0, -.004, 0), .5)
        self.a8_erm = pair(metric(-.018, -.020, -.006))
        self.a8_ber = pair(metric(-.004, -.006, -.001), .5)
        self.a8_a6 = pair(metric(-.005, -.008, -.001), -.5, -.5)
        self.a8_a6["wcca"] = metric(-2, -4, 0)

    def decision(self, **kwargs):
        return decide(self.a6_erm, self.a6_ber, self.a8_erm, self.a8_ber, self.a8_a6, **kwargs)

    def test_wcca_boundaries(self):
        cases = [
            (-3.00001, -5, 0, "STOP"), (-3, -5, 0, "SCIENTIFIC_HOLD"),
            (-3, -5, -.1, "STOP"), (-2.00001, -4, -.1, "STOP"),
            (-2.00001, -4, 0, "SCIENTIFIC_HOLD"),
            (-2, -4, -.001, "SCIENTIFIC_HOLD"), (-2, -4, 0, "PASS"),
            (-2, -2, 0, "PASS"), (-1, -2, -.001, "SCIENTIFIC_HOLD"),
            (0, 1, -1, "TECHNICAL_HOLD"),
        ]
        for point, low, high, status in cases:
            with self.subTest(point=point, low=low, high=high):
                result = wcca_gate(metric(point, low, high))
                self.assertEqual(result["status"], status)
                if status != "TECHNICAL_HOLD":
                    self.assertEqual(result["noninferiority"], low >= -2)
        self.assertEqual(wcca_gate(metric(float("nan")))["status"], "TECHNICAL_HOLD")
        self.assertEqual(wcca_gate(metric(-9), technical_ok=False)["status"], "TECHNICAL_HOLD")

    def test_replacement_effect_flag_is_independent(self):
        result = self.decision()
        self.assertEqual(result["a8"], "ADVANCE")
        self.assertFalse(result["strong_replacement_flag"])
        self.a8_ber["dsa"] = metric(-.005, -.007, -.001)
        self.assertTrue(self.decision()["strong_replacement_flag"])
        self.a8_ber["dsa"] = metric(-.005, -.007, 0)
        result = self.decision()
        self.assertTrue(result["a8_gate_c"])
        self.assertEqual(result["a8"], "SCIENTIFIC_HOLD")

    def test_a0_and_a6_guards_stop_with_exact_same_denominator(self):
        edge = exact_client_pp(455, 485, 1000)
        self.a8_erm["per_client"]["clean"][3] = edge
        self.a8_a6["per_client"]["mixed"][1] = edge
        self.a8_ber["per_client"]["clean"][0] = -25
        self.assertEqual(self.decision()["a8"], "ADVANCE")
        self.a8_a6["per_client"]["mixed"][1] = exact_client_pp(454, 485, 1000)
        decision = self.decision()
        self.assertEqual(decision["a8"], "STOP")
        self.assertEqual(decision["next"], "REVIEW_SEED2_THREE_ARMS")
        self.assertEqual(decision["a8_stop_reasons"], ["A6_client_utility_guard"])
        self.assertEqual(self.decision(technical_ok=False)["a8"], "TECHNICAL_HOLD")
        self.a8_erm["dsa"] = metric(-.01, -1, float("inf"))
        self.assertEqual(self.decision()["a8"], "TECHNICAL_HOLD")

    def test_a6_valid_but_not_promoted(self):
        self.a6_erm["dsa"] = metric(-.009, -.010, 0)
        result = self.decision()
        self.assertEqual(result["a6"], "SCIENTIFIC_HOLD")
        self.assertEqual(result["a8"], "ADVANCE")
        self.assertEqual(result["next"], "REQUEST_AUTHOR_APPROVAL_FOR_A9")

    def test_stop_has_priority_over_a_scientific_hold(self):
        self.a8_ber["dsa"] = metric(-.002, -.006, 0)
        self.a8_a6["wcca"] = metric(-3.001, -5, .5)
        self.assertEqual(self.decision()["a8"], "STOP")
        self.a8_a6["wcca"] = metric(-3, -5, 0)
        self.assertEqual(self.decision()["next"], "MANUAL_CROSS_REVIEW")

    def test_f_and_g_boundaries(self):
        upgrade = pair(metric(-.005, -.007, -.00001), -.5, -.5)
        self.assertTrue(allocation_evidence(upgrade, True, matched=True)["gate_f"]["branch1_pass"])
        self.assertEqual(allocation_evidence(upgrade, True, matched=False)["status"], "TECHNICAL_HOLD")
        upgrade = pair(metric(.001, -.003, .002), .8, .8)
        upgrade["mixed"] = metric(.8, .001, .9)
        self.assertTrue(allocation_evidence(upgrade, True, matched=True)["gate_f"]["branch2_pass"])
        self.a8_a6.update(upgrade)
        self.assertTrue(self.decision()["a8_gate_g"]["branch2_pass"])
        upgrade["mixed"] = metric(.8, 0, .9)
        self.assertEqual(allocation_evidence(upgrade, True, matched=True)["status"], "SCIENTIFIC_HOLD")
        excluded = pair(metric(.003, .0021, .006), -.7, -.7)
        self.assertEqual(allocation_evidence(excluded, True, matched=True)["status"], "BOTH_EFFECT_PATHS_EXCLUDED")
        excluded["per_client"]["clean"][0] = -3.01
        self.assertEqual(allocation_evidence(excluded, True, matched=True)["status"], "CLIENT_PROTECTION_TRIGGERED")

    def test_wcca_recalculates_worst_cell_in_each_draw(self):
        labels = np.repeat(np.arange(10), 3)
        correct = np.ones((4, len(labels), 15), dtype=bool)
        correct[:, :2, 0] = False
        correct[:, 3:5, 2] = False
        weights = np.ones((2, len(labels)))
        weights[0, 2] = 0
        weights[0, 5] = 5
        weights[1, 2] = 5
        weights[1, 5] = 1
        result = wcca_cells(weights, labels, correct)
        self.assertAlmostEqual(result["point_wcca"], 100 / 3)
        np.testing.assert_allclose(result["bootstrap_wcca"], [0, 100 / 3])
        self.assertEqual(result["worst_cell"]["class"], 0)
        self.assertEqual(result["bottom5"][1]["class"], 1)
        self.assertEqual(result["zero_cell_counts_by_client"], [0] * 4)
        weights[0, :3] = 0
        with self.assertRaises(ValueError):
            wcca_cells(weights, labels, correct)


if __name__ == "__main__":
    unittest.main()
