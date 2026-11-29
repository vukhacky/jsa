"""Exact rational separation of two radial Fisher entries for noisy majority."""
from __future__ import annotations

import argparse
from fractions import Fraction
from math import ceil, comb
import json
from pathlib import Path


def radial_entry(n: int, rho: Fraction) -> Fraction:
    """Compute J=E[u(Y)^2/(1-u(Y)^2)] without any floating point."""
    if n < 1 or n % 2 == 0 or not 0 < rho < 1:
        raise ValueError("The dimension must be positive odd and 0 < rho < 1.")
    high = rho.denominator + rho.numerator
    low = rho.denominator - rho.numerator
    denominator = (2 * rho.denominator) ** n
    half = (n - 1) // 2
    total = Fraction(0)
    for positive in range(half + 1, n + 1):
        negative = n - positive
        # Conditional majority minority probability. In the positive Y group,
        # a positive latent X has probability high/(2*den); in the negative
        # Y group it has probability low/(2*den).
        minority = 0
        for i in range(min(positive, half) + 1):
            group = comb(positive, i) * high ** i * low ** (positive - i)
            for j in range(min(negative, half - i) + 1):
                minority += group * comb(negative, j) * low ** j * high ** (negative - j)
        assert 0 < 2 * minority < denominator
        weight = Fraction((denominator - 2 * minority) ** 2,
                          4 * minority * (denominator - minority))
        total += 2 * comb(n, positive) * weight
    return total / 2 ** n


def separating_pair(n: int, a: Fraction, b: Fraction, eta: Fraction,
                    delta: Fraction) -> dict:
    """Choose a rational grid from exact endpoint-ratio comparisons."""
    if not 0 < a < b < 1 or not 0 < eta < 1 or not 0 < delta < Fraction(1, 2):
        raise ValueError("Expected interior endpoints, 0 < eta < 1 and 0 < delta < 1/2.")
    a_value, b_value = radial_entry(n, a), radial_entry(n, b)
    ratio = (1 + eta) / (1 - eta)
    k = 0
    trial = a_value
    while trial * ratio < b_value:
        k += 1
        trial *= ratio
    if not k:
        return dict(n=n, intervals=0, separation=False)
    step = (b - a) / k
    low_rho, low_value = a, a_value
    for index in range(1, k + 1):
        high_rho = a + index * step
        high_value = b_value if index == k else radial_entry(n, high_rho)
        if (1 - eta) * high_value > (1 + eta) * low_value:
            # Testing two Bernoulli-product pilots requires TV >= 1-2*delta.
            # Pinsker and KL <= N * step**2 / (1-high_rho**2) give this bound.
            lower = 2 * (1 - 2 * delta) ** 2 * (1 - high_rho ** 2) / step ** 2
            return dict(n=n, intervals=k, separation=True, low_rho=str(low_rho),
                        high_rho=str(high_rho), low_J=str(low_value), high_J=str(high_value),
                        integer_pilot_lower_bound=ceil(lower))
        low_rho, low_value = high_rho, high_value
    raise AssertionError("The exact endpoint ratio requires a separating grid cell.")


def certificates() -> dict:
    a, b = Fraction(3, 4), Fraction(9, 10)
    eta, delta = Fraction(1, 10), Fraction(1, 4)
    # If all observation bits were identical, majority would equal that bit.
    for r in (a, b):
        assert radial_entry(1, r) == r*r / (1-r*r)
    rows = [separating_pair(n, a, b, eta, delta) for n in (7, 15, 31)]
    assert all(row['separation'] for row in rows)
    for row in rows:
        assert (1 - eta) * Fraction(row['high_J']) > (1 + eta) * Fraction(row['low_J'])
    return dict(interval=[str(a), str(b)], distortion=str(eta), failure_probability=str(delta),
                arithmetic="integer and rational; no floating-point step", results=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(certificates(), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")
