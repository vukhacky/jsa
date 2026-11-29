from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .geometry import weighted_adjacency
from .graphs import GraphInstance


@dataclass(frozen=True)
class ObjectiveInstance:
    kind: str
    values: np.ndarray
    global_index: int
    local_center: int
    centers: tuple[int, ...]
    distances: np.ndarray
    dirichlet_energy: float
    global_basin_mask: np.ndarray


def oracle_distances(graph: GraphInstance) -> np.ndarray:
    adjacency = weighted_adjacency(graph.n_nodes, graph.edges, graph.true_weights)
    lengths = np.zeros_like(adjacency)
    positive = adjacency > 0
    lengths[positive] = 1.0 / adjacency[positive]
    sparse = csr_matrix(lengths)
    return np.asarray(dijkstra(sparse, directed=False), dtype=float)


def _farthest_centers(distances: np.ndarray, seed: int, count: int = 3) -> list[int]:
    rng = np.random.default_rng(seed)
    n = distances.shape[0]
    first = int(rng.integers(n))
    centers = [first]
    while len(centers) < count:
        nearest = np.min(distances[:, centers], axis=1)
        nearest[centers] = -np.inf
        centers.append(int(np.argmax(nearest)))
    return centers


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = values - np.min(values)
    maximum = np.max(values)
    if maximum > 0:
        values = values / maximum
    return values


def _dirichlet_energy(values: np.ndarray, laplacian: np.ndarray) -> float:
    centered = values - values.mean()
    denominator = float(centered @ centered)
    if denominator < 1e-14:
        return 0.0
    return float(centered @ laplacian @ centered / denominator)


def generate_objective(
    graph: GraphInstance,
    oracle_laplacian: np.ndarray,
    kind: str,
    seed: int,
) -> ObjectiveInstance:
    distances = oracle_distances(graph)
    centers = _farthest_centers(distances, seed + 17, count=3)
    global_center, local_center, third_center = centers
    finite_distances = distances[np.isfinite(distances)]
    diameter = float(np.max(finite_distances))
    # A narrow global well and broader suboptimal wells create a genuine
    # exploration problem from a local initial design.
    width_global = max(0.075 * diameter, 1e-6)
    width_local = max(0.27 * diameter, 1e-6)
    width_third = max(0.23 * diameter, 1e-6)

    wells = np.column_stack(
        [
            (distances[:, global_center] / width_global) ** 2,
            0.055 + (distances[:, local_center] / width_local) ** 2,
            0.13 + (distances[:, third_center] / width_third) ** 2,
        ]
    )
    winning_well = np.argmin(wells, axis=1)
    global_basin_mask = (winning_well == 0) & (distances[:, global_center] <= 1.6 * width_global)
    global_basin_mask[global_center] = True
    aligned = np.min(wells, axis=1)
    aligned = _normalize(aligned)

    rng = np.random.default_rng(seed + 31337)
    if kind == "aligned":
        values = aligned
    elif kind == "moderate":
        rough = rng.normal(size=graph.n_nodes)
        # A few Jacobi smoothing steps create a component that is structured but not
        # fully aligned with the oracle weighted geometry.
        adjacency = weighted_adjacency(graph.n_nodes, graph.edges, np.ones_like(graph.true_weights))
        degree = np.maximum(adjacency.sum(axis=1), 1.0)
        transition = adjacency / degree[:, None]
        for _ in range(3):
            rough = 0.45 * rough + 0.55 * transition @ rough
        rough = _normalize(rough)
        values = _normalize(0.72 * aligned + 0.28 * rough)
    elif kind == "misaligned":
        permutation = rng.permutation(graph.n_nodes)
        values = aligned[permutation]
        values = _normalize(values)
        global_basin_mask = global_basin_mask[permutation]
    else:
        raise ValueError(f"Unknown objective kind: {kind}")

    global_index = int(np.argmin(values))
    return ObjectiveInstance(
        kind=kind,
        values=values,
        global_index=global_index,
        local_center=local_center,
        centers=tuple(centers),
        distances=distances,
        dirichlet_energy=_dirichlet_energy(values, oracle_laplacian),
        global_basin_mask=global_basin_mask,
    )


def local_initial_design(objective: ObjectiveInstance, count: int) -> np.ndarray:
    order = np.argsort(objective.distances[:, objective.local_center])
    selected: list[int] = []
    for index in order:
        integer = int(index)
        if objective.global_basin_mask[integer]:
            continue
        selected.append(integer)
        if len(selected) == count:
            break
    return np.array(selected, dtype=int)


def generate_kernel_aligned_objective(
    graph: GraphInstance,
    oracle_laplacian: np.ndarray,
    oracle_kernel: np.ndarray,
    seed: int,
) -> ObjectiveInstance:
    """Strong positive control built from low-frequency oracle eigenvectors.

    The function is intentionally smooth in the oracle geometry. Its purpose is to
    verify that the optimization pipeline can exploit a genuinely geometry-aligned
    task before testing more realistic, only partially aligned objectives.
    """
    del oracle_kernel  # the eigensystem of L is sufficient for this control.
    distances = oracle_distances(graph)
    eigenvalues, eigenvectors = np.linalg.eigh(oracle_laplacian)
    rng = np.random.default_rng(seed + 211)
    rank = min(6, graph.n_nodes - 1)
    coefficients = rng.normal(size=rank)
    coefficients /= np.arange(1, rank + 1) ** 1.4
    values = eigenvectors[:, 1 : 1 + rank] @ coefficients
    # Add a weaker nonlinear low-frequency interaction while keeping the task smooth.
    if rank >= 2:
        values += 0.20 * eigenvectors[:, 1] * eigenvectors[:, 2]
    values = _normalize(values)
    global_index = int(np.argmin(values))
    farthest_order = np.argsort(distances[:, global_index])[::-1]
    local_center = int(next(index for index in farthest_order if index != global_index))
    third_center = int(farthest_order[min(5, len(farthest_order) - 1)])
    diameter = float(np.max(distances[np.isfinite(distances)]))
    basin_radius = max(0.13 * diameter, 1e-8)
    global_basin_mask = distances[:, global_index] <= basin_radius
    global_basin_mask[global_index] = True
    return ObjectiveInstance(
        kind="kernel_aligned",
        values=values,
        global_index=global_index,
        local_center=local_center,
        centers=(global_index, local_center, third_center),
        distances=distances,
        dirichlet_energy=_dirichlet_energy(values, oracle_laplacian),
        global_basin_mask=global_basin_mask,
    )

