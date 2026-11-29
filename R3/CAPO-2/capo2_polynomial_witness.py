#!/usr/bin/env python3
"""Construct a finite Laplace-kernel witness for a forbidden quadratic profile.

Polynomial coefficients and grid points use exact Fraction arithmetic.
Transcendental evaluations use mpmath's arbitrary-precision interval context.
The independent paper example has a standard-library-only rational certificate
in capo2_rational_witness.py. This script implements the general construction.

Examples:
  python3 capo2_polynomial_witness.py
  python3 capo2_polynomial_witness.py --c=-4/5 --v1=1/3 --delta=1/2

Finite runtime limits are explicit. Failure to find a witness within those
limits is not evidence of realizability. The proof guarantees eventual
negativity as h tends to zero, with precision increased as necessary.
"""

from __future__ import annotations

import argparse
from fractions import Fraction as F
import json
import math

import mpmath as mp


def add_scaled(out, p, factor, offset=0):
    for j, coefficient in enumerate(p):
        out[j + offset] += factor * coefficient


def witness_polynomial(v0: F, v1: F, c: F):
    if v0 <= 0 or c >= 0:
        raise ValueError("Require v0 > 0 and a forbidden negative c.")
    nu = -F(2) / c
    if nu.denominator == 1:
        raise ValueError("c=-2/n for an integer n is realizable, not forbidden.")
    n = nu.numerator // nu.denominator + 2
    if n > 80:
        raise ValueError(f"Required degree {n} exceeds this script's limit 80.")
    previous, current = [F(1)], [F(0), F(1)]
    for j in range(1, n):
        following = [F(0)] * (j + 2)
        add_scaled(following, current, F(1), offset=1)
        add_scaled(following, current, -j * v1)
        add_scaled(following, previous, -j * v0 * (1 + (j - 1) * c / 2))
        previous, current = current, following
    norm = F(math.factorial(n)) * v0**n
    for j in range(n):
        norm *= 1 + j * c / 2
    assert norm < 0
    return n, current, norm


def difference_coefficients(polynomial, h: F):
    n = len(polynomial) - 1
    return [
        sum(
            (polynomial[k] * h ** (n - k) * math.comb(k, j) * (-1) ** (k - j)
             for k in range(j, n + 1)),
            F(0),
        )
        for j in range(n + 1)
    ]


def iv_fraction(q: F):
    return mp.iv.mpf(q.numerator) / mp.iv.mpf(q.denominator)


def interval_test(v0, v1, c, h, coefficients, digits):
    mp.iv.dps = digits
    iv0, iv1, ivc = map(iv_fraction, (v0, v1, c))
    nu = -2 / ivc
    radius = mp.iv.sqrt(iv1**2 - 2 * ivc * iv0)
    probability = (1 - iv1 / radius) / 2
    n = len(coefficients) - 1
    transforms = [mp.iv.mpf(1)]
    for k in range(1, 2 * n + 1):
        rt = radius * iv_fraction(k * h)
        log_m = nu * (mp.iv.log(1 - probability + probability * mp.iv.exp(rt))
                      - probability * rt)
        transforms.append(mp.iv.exp(log_m))
    plus, minus = mp.iv.mpf(0), mp.iv.mpf(0)
    for i, zi in enumerate(coefficients):
        for j, zj in enumerate(coefficients):
            product = zi * zj
            if product > 0:
                plus += iv_fraction(product) * transforms[i + j]
            elif product < 0:
                minus += iv_fraction(-product) * transforms[i + j]
    quadratic = plus - minus
    if quadratic.b < 0:
        gap = mp.iv.log(minus / plus)
        assert gap.a > 0
        return "negative", quadratic, gap
    if quadratic.a > 0:
        return "positive", quadratic, None
    return "unresolved", quadratic, None


def construct(v0, v1, c, delta, max_halvings):
    if delta <= 0:
        raise ValueError("delta must be positive.")
    n, polynomial, norm = witness_polynomial(v0, v1, c)
    h = delta / (2 * n)
    for refinements in range(max_halvings + 1):
        coefficients = difference_coefficients(polynomial, h)
        scale = max(0.0, -math.log10(float(h)))
        base_digits = max(80, math.ceil(2 * n * scale) + 80)
        for precision_multiplier in (1, 2, 4):
            digits = base_digits * precision_multiplier
            status, quadratic, gap = interval_test(v0, v1, c, h, coefficients, digits)
            if status == "negative":
                return {
                    "v0": str(v0), "v1": str(v1), "c": str(c),
                    "delta": str(delta), "degree": n, "h": str(h),
                    "polynomial_coefficients_ascending": list(map(str, polynomial)),
                    "formal_squared_norm": str(norm),
                    "witness_vector": list(map(str, coefficients)),
                    "nodes": [str(j * h) for j in range(n + 1)],
                    "halvings": refinements, "interval_decimal_precision": digits,
                    "quadratic_form_interval": mp.iv.nstr(quadratic, 30),
                    "log_gap_interval": mp.iv.nstr(gap, 30),
                    "verification": "strict negative upper interval endpoint",
                    "note": "Displayed intervals are rounded for presentation; comparisons use full interval precision.",
                }
            if status == "positive":
                break
        h /= 2
    raise RuntimeError("No witness certified within explicit refinement/precision limits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v0", default="1")
    parser.add_argument("--v1", default="0")
    parser.add_argument("--c", default="-3/2")
    parser.add_argument("--delta", default="1")
    parser.add_argument("--max-halvings", type=int, default=30)
    args = parser.parse_args()
    if args.max_halvings < 0:
        parser.error("--max-halvings must be nonnegative")
    result = construct(F(args.v0), F(args.v1), F(args.c), F(args.delta), args.max_halvings)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
