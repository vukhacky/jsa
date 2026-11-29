"""Calibrated rank completion for n=m-1 centered Gaussian observations.

A factorization is retained in log eigenvalues so extremely large determinants
do not force a premature conversion to floating-point covariance entries.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import digamma


@dataclass(frozen=True)
class Completion:
    basis: np.ndarray
    log_eigenvalues: np.ndarray

    def matrix(self) -> np.ndarray:
        """Return the dense covariance only within representable float range."""
        with np.errstate(over="raise", under="raise", invalid="raise"):
            eigenvalues = np.exp(self.log_eigenvalues)
            covariance = (self.basis * eigenvalues) @ self.basis.T
        return 0.5 * (covariance + covariance.T)


def complete(observations: np.ndarray, log_determinant: float) -> Completion:
    """Return the completion of an m by m-1 real, centered observation matrix.

    The model assumes known zero mean. Do not subtract the column average.
    If rank loss prevents a numerical result the routine raises an error.
    """
    x = np.asarray(observations, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] != x.shape[0] - 1:
        raise ValueError("Expected m by (m-1) observations with m >= 2")
    if not np.isfinite(x).all() or not np.isfinite(log_determinant):
        raise ValueError("Observations and requested log determinant must be finite")
    m, n = x.shape
    basis, singular_values, _ = np.linalg.svd(x, full_matrices=True)
    if singular_values[-1] <= np.finfo(float).eps * m * singular_values[0]:
        raise np.linalg.LinAlgError("Sample rank is unresolved at machine precision")
    log_alpha = math.log(n / 2) - np.mean(digamma(np.arange(2, m + 1) / 2))
    log_range = log_alpha + 2 * np.log(singular_values) - math.log(n)
    missing = log_determinant - math.fsum(log_range)
    return Completion(basis, np.append(log_range, missing))


def squared_fisher_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Generalized symmetric eigenproblem for two numerically SPD matrices."""
    spectrum = eigh(a, b, eigvals_only=True, check_finite=True)
    if np.any(spectrum <= 0):
        raise np.linalg.LinAlgError("Generalized eigenvalues are not numerically positive")
    log_eigenvalues = np.log(spectrum)
    return float(log_eigenvalues @ log_eigenvalues / 2)


def self_check(seed: int = 20261128) -> dict:
    rng = np.random.default_rng(seed)
    errors = {"log_determinant": 0., "completion_distance_squared": 0.,
              "sample_subspace": 0., "conditional_lipschitz_excess": 0.}
    cases = 0
    for m in (2, 3, 5, 8):
        for condition in (1., 16., 64.):
            orientation, _ = np.linalg.qr(rng.normal(size=(m, m)))
            eigenvalues = np.geomspace(condition ** -0.5, condition ** 0.5, m)
            root = orientation * np.sqrt(eigenvalues)
            covariance = root @ root.T
            for _ in range(15):
                x = root @ rng.normal(size=(m, m-1))
                true_logdet = np.linalg.slogdet(covariance)[1]
                correct = complete(x, true_logdet)
                a = correct.matrix()
                for drift in (-1.5, 0., .5, 1.5):
                    fitted = complete(x, true_logdet + drift)
                    b = fitted.matrix()
                    observed_distance = squared_fisher_distance(a, b)
                    errors["log_determinant"] = max(errors["log_determinant"],
                        abs(np.linalg.slogdet(b)[1] - true_logdet - drift))
                    errors["completion_distance_squared"] = max(errors["completion_distance_squared"],
                        abs(observed_distance - drift**2/2))
                    errors["sample_subspace"] = max(errors["sample_subspace"],
                        np.linalg.norm((a-b) @ x) / max(1., np.linalg.norm(a-b)*np.linalg.norm(x)))
                    def log_conditional(mat):
                        return np.linalg.slogdet(mat)[1] - np.linalg.slogdet(mat[:-1, :-1])[1]
                    diff = abs(log_conditional(b) - log_conditional(covariance))
                    distance = np.sqrt(2 * squared_fisher_distance(b, covariance))
                    errors["conditional_lipschitz_excess"] = max(errors["conditional_lipschitz_excess"],
                                                                 diff-distance)
                    cases += 1
    for key, value in errors.items():
        if value > 5e-7:
            raise AssertionError(f"{key}: maximum discrepancy {value}")
    return {"seed": seed, "test_cases": cases, "tolerance": 5e-7,
            "max_absolute_errors": {k: float(v) for k, v in errors.items()},
            "scope": "Finite-dimensional floating-point identities on seeded inputs."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(self_check(), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")
