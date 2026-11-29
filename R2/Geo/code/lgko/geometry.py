from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass(frozen=True)
class GeometryObjects:
    laplacian: np.ndarray
    kernel: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray


def weighted_adjacency(n_nodes: int, edges: np.ndarray, weights: np.ndarray) -> np.ndarray:
    adjacency = np.zeros((n_nodes, n_nodes), dtype=float)
    for (i, j), weight in zip(edges, weights, strict=True):
        adjacency[i, j] = float(weight)
        adjacency[j, i] = float(weight)
    return adjacency


def normalized_laplacian(n_nodes: int, edges: np.ndarray, weights: np.ndarray) -> np.ndarray:
    adjacency = weighted_adjacency(n_nodes, edges, weights)
    degree = adjacency.sum(axis=1)
    if np.any(degree <= 0):
        raise ValueError("The weighted graph must have no isolated vertices.")
    inv_sqrt = 1.0 / np.sqrt(degree)
    normalized_adjacency = inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
    laplacian = np.eye(n_nodes) - normalized_adjacency
    return 0.5 * (laplacian + laplacian.T)


def heat_kernel(laplacian: np.ndarray, diffusion_time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eigenvalues, eigenvectors = eigh(laplacian)
    heat_eigenvalues = np.exp(-diffusion_time * eigenvalues)
    kernel = (eigenvectors * heat_eigenvalues[None, :]) @ eigenvectors.T
    kernel = 0.5 * (kernel + kernel.T)
    diagonal = np.maximum(np.diag(kernel), 1e-14)
    kernel = kernel / np.sqrt(diagonal[:, None] * diagonal[None, :])
    kernel = 0.5 * (kernel + kernel.T)
    np.fill_diagonal(kernel, 1.0)
    return kernel, eigenvalues, eigenvectors


def build_geometry(n_nodes: int, edges: np.ndarray, weights: np.ndarray, diffusion_time: float) -> GeometryObjects:
    laplacian = normalized_laplacian(n_nodes, edges, weights)
    kernel, eigenvalues, eigenvectors = heat_kernel(laplacian, diffusion_time)
    return GeometryObjects(laplacian, kernel, eigenvalues, eigenvectors)


def relative_spectral_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    denominator = np.linalg.norm(truth, ord=2)
    return float(np.linalg.norm(estimate - truth, ord=2) / max(denominator, 1e-14))


def relative_frobenius_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    denominator = np.linalg.norm(truth, ord="fro")
    return float(np.linalg.norm(estimate - truth, ord="fro") / max(denominator, 1e-14))


def low_frequency_subspace_error(
    estimate_vectors: np.ndarray,
    truth_vectors: np.ndarray,
    rank: int = 6,
) -> float:
    # Skip the constant eigenvector.
    u = truth_vectors[:, 1 : 1 + rank]
    v = estimate_vectors[:, 1 : 1 + rank]
    singular_values = np.linalg.svd(u.T @ v, compute_uv=False)
    singular_values = np.clip(singular_values, 0.0, 1.0)
    sin_theta = np.sqrt(1.0 - singular_values**2)
    return float(np.linalg.norm(sin_theta, ord=2))
