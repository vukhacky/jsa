"""Estimate the radial-normalized Fisher form from matched signs in noisy majority.

The output is the explicit large-dimension form. The proved relative-error
budget requires odd n >= max(n0(a,b), C(a,b) * eta**(-4)).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from majority_fisher import brute_force, spectrum


def shape_coefficients(rho: float) -> tuple[float, float]:
    """Return coefficients of squared Euclidean norm and squared coordinate sum."""
    if not np.isfinite(rho) or not 0 < rho < 1:
        raise ValueError("The channel correlation must lie strictly between zero and one.")
    square = rho * rho
    magnetization_square = max(0.0, 2 * square - 1)
    return square * (1 - magnetization_square), square * magnetization_square


def fit(paired_signs, interval: tuple[float, float]) -> tuple[float, tuple[float, float]]:
    """Estimate one common correlation from the independent products of paired bits."""
    a, b = interval
    if not 0 < a < b < 1:
        raise ValueError("The known interval must satisfy 0 < a < b < 1.")
    signs = np.asarray(paired_signs)
    if not signs.size or not np.all((signs == -1) | (signs == 1)):
        raise ValueError("Provide at least one matched sign, with values in {-1,1}.")
    rho = float(np.clip(np.mean(signs, dtype=float), a, b))
    return rho, shape_coefficients(rho)


def quadratic_form(direction, coefficients: tuple[float, float]):
    """Evaluate a form on one or multiple directions, last axis (radial, coordinates)."""
    h = np.asarray(direction, dtype=float)
    if h.ndim == 0 or h.shape[-1] < 4 or (h.shape[-1] - 1) % 2 != 1:
        raise ValueError("Expected one radial coordinate and odd n >= 3 other coordinates.")
    if not np.isfinite(h).all():
        raise ValueError("All direction coordinates must be finite.")
    z = h[..., 1:]
    alpha, beta = coefficients
    return h[..., 0] ** 2 + alpha * np.sum(z * z, axis=-1) + beta * np.sum(z, axis=-1) ** 2


def checks(seed: int = 20261128) -> dict:
    rng = np.random.default_rng(seed)
    grid = np.unique(np.append(np.linspace(0.3, 0.9, 19), [2 ** -0.5, 0.705, 0.710]))
    comparisons = []
    for n in (7, 31, 127, 511):
        z = rng.normal(size=(32, n))
        z /= np.sum(abs(z), axis=1)[:, None]
        boundary = np.column_stack((-np.ones(len(z)), z))
        axes = np.zeros((3, n + 1))
        axes[:, 0] = -1
        axes[1, 1] = 1
        axes[2, 1:] = 1 / n
        h = np.vstack((boundary, axes))
        max_error = 0.0
        max_relative_error = 0.0
        for rho in grid:
            finite = spectrum(n, float(rho))
            actual = (finite.transverse_over_J,
                      finite.synchronous_over_nJ - finite.transverse_over_J / n)
            limiting = shape_coefficients(float(rho))
            coefficient_bound = sum(abs(x - y) for x, y in zip(actual, limiting))
            reference = quadratic_form(h, actual)
            relative = float(np.max(abs(quadratic_form(h, limiting) - reference) / reference))
            if relative > coefficient_bound + 2e-12:
                raise AssertionError("Failed the cone comparison for the finite spectrum.")
            max_error = max(max_error, coefficient_bound)
            max_relative_error = max(max_relative_error, relative)
        comparisons.append(dict(n=n, correlations=len(grid), directions=len(h),
                                max_coefficient_l1_error=max_error,
                                max_observed_cone_relative_error=max_relative_error))
    direct_cube_error = 0.0
    for n in (3, 5, 7):
        for rho in (0.25, 0.7, 0.9):
            radial, transverse, parallel = brute_force(n, rho)
            finite = spectrum(n, rho)
            direct = (transverse / radial, (parallel - transverse) / (n * radial))
            compressed = (finite.transverse_over_J,
                          finite.synchronous_over_nJ - finite.transverse_over_J / n)
            direct_cube_error = max(direct_cube_error,
                                    max(abs(x - y) for x, y in zip(direct, compressed)))
    if direct_cube_error > 1e-8:
        raise AssertionError("Compressed coefficients disagree with the full cube.")
    signs = rng.choice([-1, 1], size=1024, p=(0.15, 0.85))
    fitted, coefficients = fit(signs, (0.3, 0.9))
    assert fitted == float(np.mean(signs))
    assert fit([1, 1, 1], (0.3, 0.9))[0] == 0.9
    assert fit([-1, -1], (0.3, 0.9))[0] == 0.3
    return dict(seed=seed, finite_spectrum=comparisons,
                direct_cube_comparisons=9, largest_direct_cube_absolute_error=direct_cube_error,
                fitted_pilot=dict(signs=len(signs), fitted_rho=fitted, coefficients=coefficients),
                scope="Finite floating-point validation. The uniform n-dependent bias bound has an analytic proof.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(checks(), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")
