import unittest

import numpy as np

from experiments.tf_saci.cross_client_phase2a import (
    FitClient, class_graph, edge_differences, fit_outer_fold, pooled_basis, validate_partition,
)
from experiments.tf_saci.cross_client_p1_models import scaler


def path_counts():
    return np.array([[20, 20, 20], [20, 20, 19], [19, 20, 20], [20, 20, 20]])


class GraphProjectionTest(unittest.TestCase):
    def test_incomplete_graph_uses_all_nodes_and_recovers_path_consistent_scores(self):
        g = class_graph(path_counts(), 0)
        self.assertEqual(g.edges, ((0, 1), (1, 2)))
        self.assertEqual(g.peers, ((1, 3), (2, 3)))
        np.testing.assert_array_equal(g.nodes, [0, 1, 2])
        truth = np.array([[-2.0, 3.0, -1.0], [4.0, 0.0, -4.0]])
        u = g.project(truth @ g.incidence.T)
        np.testing.assert_allclose(u, truth, atol=1e-12, rtol=0)
        np.testing.assert_allclose(u.sum(axis=1), 0, atol=1e-12, rtol=0)

    def test_disconnect_is_rejected_before_single_peer_fallback(self):
        bad = path_counts()
        bad[2, 1] = 19
        with self.assertRaisesRegex(ValueError, "disconnected"):
            class_graph(bad, 0)

    def test_known_inconsistent_triangle_agrees_with_constrained_lstsq(self):
        g = class_graph(np.full((4, 3), 25), 0)
        margins = np.array([[2., -1., 4.], [0., 5., 3.]])
        u = g.project(margins)
        root = np.vstack((g.incidence, np.ones(3)))
        expect = np.column_stack([np.linalg.lstsq(root, np.r_[row, 0], rcond=None)[0] for row in margins]).T
        np.testing.assert_allclose(u, expect, atol=1e-12, rtol=0)
        np.testing.assert_allclose((u @ g.incidence.T - margins) @ g.incidence, 0, atol=1e-12, rtol=0)

    def test_shift_invariance_absent_peer_nan_and_oriented_margin(self):
        g = class_graph(path_counts(), 0)
        evidence = tuple(np.asarray(v) for v in (
            [[4., 1., -2.], [1., -1., 1.]],
            [[1., 3., np.nan], [0., 1., np.nan]],
            [[np.nan, 0., -4.], [np.nan, 3., 2.]],
            [[0., 2., -2.], [0., 2., 7.]],
        ))
        residual = edge_differences(g, evidence)
        np.testing.assert_allclose(residual, [[5., -1.], [3.5, 0.]])
        shifted = tuple(a+np.array([[i+3], [10-2*i]]) for i, a in enumerate(evidence))
        np.testing.assert_array_equal(residual, edge_differences(g, shifted))
        oriented = np.zeros((len(residual), 3, 3))
        for d, (a, b) in enumerate(g.edges):
            oriented[:, a, b] = residual[:, d]
            oriented[:, b, a] = -residual[:, d]
        np.testing.assert_array_equal(oriented, -oriented.transpose(0, 2, 1))
        reversed_classes = tuple(a[:, ::-1] for a in evidence)
        reversed_graph = class_graph(path_counts()[:, ::-1], 0)
        np.testing.assert_array_equal(edge_differences(reversed_graph, reversed_classes)[0], [1., -5.])
        invalid = list(evidence)
        invalid[1] = invalid[1].copy()
        invalid[1][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            edge_differences(g, tuple(invalid))

    def test_shared_first_second_moments_reproduce_pooled_basis(self):
        r = np.random.default_rng(13)
        clients = tuple(r.normal(c, 1+c, size=(20+c*3, 20)) for c in range(4))
        expect = scaler(np.concatenate(clients))
        for x, y in zip(pooled_basis(clients), expect, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-13, rtol=0)


class OuterFoldIntegrationTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(21)
        labels = np.repeat(np.arange(3), 45)
        folds = np.tile(np.arange(5), 27)
        x = tuple(rng.standard_normal((len(labels), 20)) for _ in range(4))
        self.clients = tuple(FitClient(a, labels.copy(), folds.copy(), np.arange(len(labels))+i*10000)
                             for i, a in enumerate(x))

    def test_held_rows_cannot_change_basis_support_models_or_fixed_scores(self):
        reference = fit_outer_fold(self.clients, 2)
        mutated = []
        for client in self.clients:
            hold = client.folds == 2
            x, y = client.features.copy(), client.labels.copy()
            x[hold] += 100
            y[hold] = (y[hold]+7) % 10
            mutated.append(FitClient(x, y, client.folds, client.sources))
        probe = fit_outer_fold(tuple(mutated), 2)
        np.testing.assert_array_equal(reference.train_counts, probe.train_counts)
        for left, right in zip(reference.models, probe.models, strict=True):
            np.testing.assert_array_equal(left.mean, right.mean)
            np.testing.assert_array_equal(left.scale, right.scale)
            np.testing.assert_array_equal(left.params, right.params)
        x = self.clients[0].features[self.clients[0].folds == 2]
        for a, b in zip(reference.score(0, x), probe.score(0, x), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_source_overlap_or_fold_disagreement_fails(self):
        a, b, *others = self.clients
        sources = b.sources.copy()
        sources[0] = a.sources[0]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            validate_partition((a, FitClient(b.features, b.labels, b.folds, sources), *others))
        sources = a.sources.copy()
        sources[1] = sources[0]
        with self.assertRaisesRegex(ValueError, "Source grouping"):
            FitClient(a.features, a.labels, a.folds, sources).validate()


if __name__ == "__main__":
    unittest.main()
