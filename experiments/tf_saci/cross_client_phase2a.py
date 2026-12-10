"""Fit-only graph projection of shared-coordinate, out-of-fold probe contrasts."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .cross_client_p1_models import MIN_ROWS, NPEERS, Linear, fit_one


@dataclass(frozen=True)
class ClassGraph:
    client: int
    nodes: np.ndarray
    edges: tuple[tuple[int, int], ...]
    peers: tuple[tuple[int, ...], ...]
    incidence: np.ndarray
    projection: np.ndarray

    def project(self, margins: np.ndarray) -> np.ndarray:
        """Map rows of oriented edge margins to the zero-sum node coordinates."""
        if margins.ndim != 2 or margins.shape[1] != len(self.edges) or not np.isfinite(margins).all():
            raise ValueError("Expected finite margins in the graph's fixed edge order")
        return margins @ self.projection.T


def class_graph(counts: np.ndarray, client: int) -> ClassGraph:
    """Build a connected graph with all local reliable classes and actual peer support."""
    if (counts.ndim != 2 or counts.shape[0] != 4 or counts.dtype.kind not in "iu"
            or (counts < 0).any() or not 0 <= client < 4):
        raise ValueError("Expected four clients' nonnegative, outer-training class counts")
    reliable = counts >= MIN_ROWS
    nodes = np.flatnonzero(reliable[client])
    if len(nodes) < 2:
        raise ValueError(f"C{client} has fewer than two reliable local classes")
    edges, peers, edge_rows = [], [], []
    for (i, k), (j, q) in combinations(enumerate(nodes.tolist()), 2):
        supported = tuple(d for d in range(4) if d != client and reliable[d, k] and reliable[d, q])
        if len(supported) >= NPEERS:
            edge = np.zeros(len(nodes), dtype=np.float64)
            edge[i], edge[j] = 1, -1
            edges.append((k, q))
            peers.append(supported)
            edge_rows.append(edge)
    incidence = np.array(edge_rows, dtype=np.float64).reshape(-1, len(nodes))
    if not len(edges) or np.linalg.matrix_rank(incidence) != len(nodes) - 1:
        raise ValueError(f"C{client} reliable class graph is disconnected; nodes={nodes.tolist()}, edges={edges}")
    laplacian = incidence.T @ incidence
    projection = np.linalg.pinv(laplacian, hermitian=True) @ incidence.T
    return ClassGraph(client, nodes, tuple(edges), tuple(peers), incidence, projection)


def edge_differences(graph: ClassGraph, evidence: tuple[np.ndarray, ...]) -> np.ndarray:
    """Subtract equally weighted, aligned peer margins without looking at unsupported classes."""
    if len(evidence) != 4 or any(a.ndim != 2 or a.shape != evidence[0].shape for a in evidence):
        raise ValueError("Expected one aligned row-by-class evidence matrix per client")
    result = np.empty((len(evidence[0]), len(graph.edges)), dtype=np.float64)
    local = evidence[graph.client]
    for i, ((k, q), peers) in enumerate(zip(graph.edges, graph.peers, strict=True)):
        peer = np.stack([evidence[d][:, k] - evidence[d][:, q] for d in peers], axis=1)
        result[:, i] = (local[:, k] - local[:, q]) - peer.mean(axis=1)
    if not np.isfinite(result).all():
        raise ValueError("An edge included nonfinite evidence from a supported class")
    return result


@dataclass(frozen=True)
class FitClient:
    features: np.ndarray
    labels: np.ndarray
    folds: np.ndarray
    sources: np.ndarray

    def validate(self) -> None:
        n = len(self.labels)
        if (self.features.shape != (n, 20) or self.features.dtype != np.float64
                or not np.isfinite(self.features).all()):
            raise ValueError("Expected finite Float64 phi_tex features")
        if (any(a.shape != (n,) or a.dtype.kind not in "iu" for a in (self.labels, self.folds, self.sources))
                or not np.isin(self.labels, np.arange(10)).all() or not np.isin(self.folds, np.arange(5)).all()
                or len(np.unique(self.folds)) != 5 or (self.sources < 0).any()):
            raise ValueError("Expected task labels, all five folds, and fit source IDs")
        sources, starts, inverse = np.unique(self.sources, return_index=True, return_inverse=True)
        if (not np.array_equal(self.folds, self.folds[starts][inverse])
                or not np.array_equal(self.labels, self.labels[starts][inverse])):
            raise ValueError(f"Source grouping or source label integrity failed across {len(sources)} sources")


def validate_partition(clients: tuple[FitClient, ...]) -> None:
    """Frozen within-partition clients have disjoint fit sources."""
    if len(clients) != 4:
        raise ValueError("Expected four fit clients")
    for client in clients:
        client.validate()
    all_sources = np.concatenate([np.unique(client.sources) for client in clients])
    if len(np.unique(all_sources)) != len(all_sources):
        raise ValueError("Fit sources must be disjoint between clients in this partition")


def pooled_basis(training: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Pool local first and second moments without centralizing row-level feature matrices."""
    n = np.array([len(x) for x in training], dtype=np.int64)
    if (n == 0).any():
        raise ValueError("A client has an empty outer-training fold")
    means = np.stack([x.mean(axis=0) for x in training])
    second = np.stack([((x - m) ** 2).sum(axis=0) for x, m in zip(training, means, strict=True)])
    mean = (n[:, None] * means).sum(axis=0) / n.sum()
    variance = (second + n[:, None] * (means - mean) ** 2).sum(axis=0) / n.sum()
    spread = np.sqrt(variance)
    return mean, np.where(spread > 1e-10, spread, 1.0)


@dataclass(frozen=True)
class OuterFit:
    fold: int
    train_counts: np.ndarray
    graphs: tuple[ClassGraph, ...]
    models: tuple[Linear, ...]

    def score(self, client: int, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return oriented residual edge margins and their zero-sum projection on graph nodes."""
        graph = self.graphs[client]
        evidence = tuple(model.evidence(features) for model in self.models)
        edges = edge_differences(graph, evidence)
        return edges, graph.project(edges)


def fit_outer_fold(clients: tuple[FitClient, ...], fold: int) -> OuterFit:
    """Build every graph before fitting; only training rows enter each model or shared moments."""
    if not 0 <= fold < 5:
        raise ValueError("Outer fold must be in [0, 4]")
    validate_partition(clients)
    train = tuple(c.folds != fold for c in clients)
    training = tuple(c.features[mask] for c, mask in zip(clients, train, strict=True))
    labels = tuple(c.labels[mask] for c, mask in zip(clients, train, strict=True))
    counts = np.stack([np.bincount(y, minlength=10) for y in labels])
    graphs = tuple(class_graph(counts, c) for c in range(4))
    basis = pooled_basis(training)
    models = tuple(fit_one(x, y, basis) for x, y in zip(training, labels, strict=True))
    return OuterFit(fold, counts, graphs, models)
