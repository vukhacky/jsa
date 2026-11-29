from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class OptimizationRun:
    selected: np.ndarray
    best_values: np.ndarray
    regrets: np.ndarray
    auc_regret: float
    final_regret: float
    hit_time: int | None


def surrogate_and_novelty(
    kernel: np.ndarray,
    evaluated: np.ndarray,
    observations: np.ndarray,
    ridge: float,
) -> tuple[np.ndarray, np.ndarray]:
    submatrix = kernel[np.ix_(evaluated, evaluated)]
    system = submatrix + ridge * np.eye(evaluated.size)
    coefficients = np.linalg.solve(system, observations)
    cross = kernel[:, evaluated]
    prediction = cross @ coefficients
    solved = np.linalg.solve(system, cross.T)
    novelty = np.diag(kernel) - np.sum(cross * solved.T, axis=1)
    novelty = np.maximum(novelty, 0.0)
    return prediction, novelty


def target_value(
    observations: np.ndarray,
    depth: float,
    minimum_scale: float = 0.08,
) -> float:
    scale = max(float(np.std(observations)), minimum_scale)
    return float(np.min(observations) - depth * scale)


def run_optimizer(
    kernel: np.ndarray | None,
    objective: np.ndarray,
    initial_indices: Iterable[int],
    budget: int,
    schedule: list[float],
    ridge: float,
    novelty_stabilizer: float,
    seed: int,
    hit_threshold: float = 0.05,
    random_search: bool = False,
) -> OptimizationRun:
    rng = np.random.default_rng(seed)
    selected = [int(index) for index in initial_indices]
    initial_count = len(selected)
    if len(set(selected)) != len(selected):
        raise ValueError("Initial indices must be distinct.")
    n = objective.size
    if budget > n:
        raise ValueError("Budget cannot exceed the number of candidates.")

    while len(selected) < budget:
        evaluated = np.array(selected, dtype=int)
        available = np.ones(n, dtype=bool)
        available[evaluated] = False
        candidates = np.flatnonzero(available)
        if random_search:
            next_index = int(rng.choice(candidates))
        else:
            if kernel is None:
                raise ValueError("A kernel is required unless random_search=True.")
            observations = objective[evaluated]
            prediction, novelty = surrogate_and_novelty(kernel, evaluated, observations, ridge)
            depth = schedule[(len(selected) - initial_count) % len(schedule)]
            if np.isinf(depth):
                scores = -novelty[candidates]
            else:
                target = target_value(observations, float(depth))
                scores = (target - prediction[candidates]) ** 2 / (
                    novelty[candidates] + novelty_stabilizer
                )
            minimum = np.min(scores)
            ties = candidates[np.flatnonzero(np.isclose(scores, minimum, rtol=1e-12, atol=1e-14))]
            next_index = int(rng.choice(ties))
        selected.append(next_index)

    selected_array = np.array(selected, dtype=int)
    observed = objective[selected_array]
    best_values = np.minimum.accumulate(observed)
    optimum = float(np.min(objective))
    regrets = best_values - optimum
    auc_regret = float(np.mean(regrets))
    hit_indices = np.flatnonzero(regrets <= hit_threshold)
    hit_time = int(hit_indices[0] + 1) if hit_indices.size else None
    return OptimizationRun(
        selected=selected_array,
        best_values=best_values,
        regrets=regrets,
        auc_regret=auc_regret,
        final_regret=float(regrets[-1]),
        hit_time=hit_time,
    )


def acquisition_vector(
    kernel: np.ndarray,
    objective: np.ndarray,
    evaluated: np.ndarray,
    depth: float,
    ridge: float,
    novelty_stabilizer: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observations = objective[evaluated]
    prediction, novelty = surrogate_and_novelty(kernel, evaluated, observations, ridge)
    target = target_value(observations, depth)
    acquisition = (target - prediction) ** 2 / (novelty + novelty_stabilizer)
    return prediction, novelty, acquisition
