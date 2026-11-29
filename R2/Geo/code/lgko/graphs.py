from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import networkx as nx
import numpy as np
from scipy.linalg import eigh

GraphFamily = Literal["grid", "sbm", "barbell", "hypercube"]


@dataclass(frozen=True)
class GraphInstance:
    family: str
    name: str
    n_nodes: int
    edges: np.ndarray  # shape (m, 2), integer node indices
    edge_features: np.ndarray  # standardized design matrix, first column is one
    true_weights: np.ndarray
    wrong_weights: np.ndarray
    node_features: np.ndarray


def _relabel_to_integers(graph: nx.Graph) -> nx.Graph:
    return nx.convert_node_labels_to_integers(graph, ordering="sorted")


def _connected_sbm(seed: int) -> nx.Graph:
    rng = np.random.default_rng(seed)
    sizes = [25, 25, 25, 25]
    probs = np.full((4, 4), 0.012)
    np.fill_diagonal(probs, 0.20)
    # Retry until connected; fixed seeds preserve reproducibility.
    for _ in range(50):
        graph_seed = int(rng.integers(0, 2**31 - 1))
        graph = nx.stochastic_block_model(sizes, probs, seed=graph_seed)
        if nx.is_connected(graph):
            return _relabel_to_integers(graph)
    # Deterministic repair if the random graph is disconnected.
    graph = _relabel_to_integers(graph)
    components = [list(c) for c in nx.connected_components(graph)]
    for left, right in zip(components[:-1], components[1:]):
        graph.add_edge(left[0], right[0])
    return graph


def _base_graph(family: GraphFamily, seed: int) -> nx.Graph:
    if family == "grid":
        graph = nx.grid_2d_graph(10, 10)
        return _relabel_to_integers(graph)
    if family == "sbm":
        return _connected_sbm(seed)
    if family == "barbell":
        return _relabel_to_integers(nx.barbell_graph(40, 20))
    if family == "hypercube":
        return _relabel_to_integers(nx.hypercube_graph(7))
    raise ValueError(f"Unknown graph family: {family}")


def _normalized_laplacian_from_graph(graph: nx.Graph) -> np.ndarray:
    n = graph.number_of_nodes()
    adjacency = np.zeros((n, n), dtype=float)
    for i, j in graph.edges():
        adjacency[i, j] = 1.0
        adjacency[j, i] = 1.0
    degree = adjacency.sum(axis=1)
    inv_sqrt = np.zeros_like(degree)
    positive = degree > 0
    inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
    normalized = inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
    return np.eye(n) - normalized


def _spectral_node_features(graph: nx.Graph, seed: int, n_spectral: int = 4) -> np.ndarray:
    laplacian = _normalized_laplacian_from_graph(graph)
    _, vectors = eigh(laplacian)
    spectral = vectors[:, 1 : 1 + n_spectral]
    # Eigenvector signs are arbitrary; sign fixing makes outputs reproducible.
    for j in range(spectral.shape[1]):
        pivot = int(np.argmax(np.abs(spectral[:, j])))
        if spectral[pivot, j] < 0:
            spectral[:, j] *= -1
    rng = np.random.default_rng(seed + 7919)
    cheap_descriptors = rng.normal(size=(graph.number_of_nodes(), 2))
    # Smooth the random descriptors over the known unweighted topology.
    adjacency = nx.to_numpy_array(graph, dtype=float)
    degree = np.maximum(adjacency.sum(axis=1), 1.0)
    transition = adjacency / degree[:, None]
    for _ in range(4):
        cheap_descriptors = 0.55 * cheap_descriptors + 0.45 * transition @ cheap_descriptors
    features = np.column_stack([spectral, cheap_descriptors])
    features -= features.mean(axis=0, keepdims=True)
    scale = features.std(axis=0, keepdims=True)
    scale[scale < 1e-10] = 1.0
    return features / scale


def _edge_design_matrix(edges: np.ndarray, node_features: np.ndarray) -> np.ndarray:
    left = node_features[edges[:, 0]]
    right = node_features[edges[:, 1]]
    absolute_difference = np.abs(left - right)
    product = left * right
    raw = np.column_stack(
        [
            np.ones(edges.shape[0]),
            absolute_difference,
            product,
        ]
    )
    # Standardize non-intercept columns using all cheap descriptors.
    standardized = raw.copy()
    mean = raw[:, 1:].mean(axis=0)
    std = raw[:, 1:].std(axis=0)
    std[std < 1e-10] = 1.0
    standardized[:, 1:] = (raw[:, 1:] - mean) / std
    return standardized


def _weights_from_theta(features: np.ndarray, theta: np.ndarray, heterogeneity: float = 1.35) -> np.ndarray:
    score = features @ theta
    score -= score.mean()
    std = score.std()
    if std < 1e-10:
        std = 1.0
    # The log-conductance model is exactly linear in the cheap edge descriptors.
    # This makes the information level m interpretable: with more observations,
    # ridge regression can genuinely approach the oracle geometry.
    log_weights = heterogeneity * score / std
    weights = np.exp(log_weights)
    return weights / np.mean(weights)


def build_graph_instance(family: GraphFamily, seed: int) -> GraphInstance:
    graph = _base_graph(family, seed)
    edges = np.array(sorted((min(i, j), max(i, j)) for i, j in graph.edges()), dtype=int)
    node_features = _spectral_node_features(graph, seed)
    edge_features = _edge_design_matrix(edges, node_features)

    rng = np.random.default_rng(seed + 104729)
    theta_true = rng.normal(size=edge_features.shape[1])
    theta_true[0] *= 0.2
    theta_wrong = rng.normal(size=edge_features.shape[1])
    theta_wrong[0] *= 0.2
    true_weights = _weights_from_theta(edge_features, theta_true)
    wrong_weights = _weights_from_theta(edge_features, theta_wrong)

    return GraphInstance(
        family=family,
        name=f"{family}_seed{seed}",
        n_nodes=graph.number_of_nodes(),
        edges=edges,
        edge_features=edge_features,
        true_weights=true_weights,
        wrong_weights=wrong_weights,
        node_features=node_features,
    )


def learn_edge_weights(
    graph: GraphInstance,
    observed_edge_indices: np.ndarray,
    observation_noise: float,
    ridge: float,
    seed: int,
) -> np.ndarray:
    """Estimate all edge conductances from noisy observations on a subset of edges."""
    indices = np.asarray(observed_edge_indices, dtype=int)
    if indices.size == 0:
        return np.ones_like(graph.true_weights)
    rng = np.random.default_rng(seed)
    design = graph.edge_features
    y = np.log(graph.true_weights[indices]) + observation_noise * rng.normal(size=indices.size)
    x_train = design[indices]
    regularizer = ridge * np.eye(design.shape[1])
    regularizer[0, 0] = ridge * 0.1
    theta = np.linalg.solve(x_train.T @ x_train + regularizer, x_train.T @ y)
    prediction = design @ theta
    prediction = np.clip(prediction, -4.5, 4.5)
    weights = np.exp(prediction)
    return weights / np.mean(weights)
