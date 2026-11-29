#!/usr/bin/env python3
"""Certify a minimal-size Laplace witness for a forbidden quadratic profile.

For rational v0>0, v1, c<0, delta>0, with nu=-2/c nonintegral,
Jain's matrix-power theorem guarantees that every distinct grid of
N=floor(nu)+3 nodes has a negative direction. This script uses a fixed
uniform grid, obtains one such direction by a Schur-complement linear solve,
rationalizes it, and verifies its sign using mpmath interval arithmetic.

No floating-point Schur complement is accepted as a certificate by itself.
For the simple example printed in the paper, capo2_rational_witness.py
gives an additional certificate using only exact integer/rational arithmetic.

Examples:
  python3 capo2_construct_witness.py
  python3 capo2_construct_witness.py --c=-4/5 --v1=1/3 --delta=1/2

Dependencies: Python 3 and mpmath. Precision and matrix-size limits are
explicit. A limit failure does not imply that the comparator is realizable.
"""

from __future__ import annotations

import argparse
from fractions import Fraction as F
import json
import math
import sys

import mpmath as mp


def mp_fraction(q):
    return mp.mpf(q.numerator) / mp.mpf(q.denominator)


def iv_fraction(q):
    return mp.iv.mpf(q.numerator) / mp.iv.mpf(q.denominator)


def interval_test(v0, v1, c, h, coefficients, digits):
    mp.iv.dps = digits
    iv0, iv1, ivc = map(iv_fraction, (v0, v1, c))
    nu = -2 / ivc
    radius = mp.iv.sqrt(iv1**2 - 2 * ivc * iv0)
    # Stable evaluation of the smaller of p and 1-p.
    if v1 >= 0:
        probability = (2*iv0/nu)/(radius*(radius+iv1))
        complement = 1-probability
    else:
        complement = (2*iv0/nu)/(radius*(radius-iv1))
        probability = 1-complement
    if probability.a <= 0 or complement.a <= 0:
        return None
    n = len(coefficients) - 1
    transforms = [mp.iv.mpf(1)]
    for k in range(1, 2 * n + 1):
        rt = radius * iv_fraction(k * h)
        log_m = nu * (mp.iv.log(complement + probability * mp.iv.exp(rt))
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
        simple_gap = mp.iv.log(minus / plus)
        assert simple_gap.a > 0
        grouped = [F(0) for _ in range(2*n+1)]
        for i, zi in enumerate(coefficients):
            for j, zj in enumerate(coefficients):
                grouped[i+j] += zi*zj
        suffixes, suffix = [], mp.iv.mpf(0)
        for k in range(2*n, 0, -1):
            suffix += iv_fraction(grouped[k])*transforms[k]
            suffixes.append(suffix)

        def positive_max_interval(values):
            lower = max([mp.iv.mpf(0)] + [value.a for value in values])
            upper = max([mp.iv.mpf(0)] + [value.b for value in values])
            return mp.iv.mpf([lower, upper])

        bplus = positive_max_interval(suffixes)
        bminus = positive_max_interval([-value for value in suffixes])
        lower_gap = (mp.iv.log(1-quadratic/bplus)
                     if bplus.a > 0 else None)
        upper_gap = (-mp.iv.log(1+quadratic/bminus)
                     if (bminus+quadratic).a > 0 else None)
        return quadratic, simple_gap, lower_gap, upper_gap
    return None


def construct(v0, v1, c, delta, max_digits=2560):
    if v0 <= 0 or c >= 0 or delta <= 0:
        raise ValueError("Require v0>0, c<0, and delta>0.")
    nu = -F(2) / c
    if nu.denominator == 1:
        raise ValueError("c=-2/n with integer n is realizable, not forbidden.")
    size = nu.numerator // nu.denominator + 3
    if size > 80:
        raise ValueError(f"Minimal size {size} exceeds this script's limit 80.")
    h = delta / (2 * (size - 1))
    # A safe upper bound on log10(1/h), without converting tiny h to float.
    log_scale = max(0.0, (h.denominator.bit_length() - h.numerator.bit_length() + 1)
                    * math.log10(2))
    digits = max(80, math.ceil(2 * size * log_scale) + 60)

    while digits <= max_digits:
        mp.mp.dps = digits
        m0, m1, mc = map(mp_fraction, (v0, v1, c))
        exponent = -2 / mc
        radius = mp.sqrt(m1**2 - 2 * mc * m0)
        if v1 >= 0:
            probability = (2*m0/exponent)/(radius*(radius+m1))
            complement = 1-probability
        else:
            complement = (2*m0/exponent)/(radius*(radius-m1))
            probability = 1-complement
        if not 0 < probability < 1 or not 0 < complement < 1:
            digits *= 2
            continue

        def transform(t):
            rt = radius * t
            return mp.exp(exponent * (mp.log1p(probability * mp.expm1(rt))
                                      - probability * rt))

        kernel = mp.matrix(size)
        for i in range(size):
            for j in range(size):
                kernel[i, j] = transform(mp_fraction((i + j) * h))
        scales = [mp.sqrt(kernel[i, i]) for i in range(size)]
        normalized = mp.matrix(size)
        for i in range(size):
            for j in range(size):
                normalized[i, j] = kernel[i, j] / (scales[i] * scales[j])
        principal = mp.matrix([[normalized[i, j] for j in range(size - 1)]
                               for i in range(size - 1)])
        column = mp.matrix([normalized[i, size - 1] for i in range(size - 1)])
        try:
            solution = mp.lu_solve(principal, column)
        except ZeroDivisionError:
            digits *= 2
            continue
        schur = normalized[size - 1, size - 1] - (column.T * solution)[0]
        normalized_vector = [-solution[i] for i in range(size - 1)] + [mp.mpf(1)]
        vector = [normalized_vector[i] / scales[i] for i in range(size)]
        vector_scale = max(abs(x) for x in vector)
        denominator = 10 ** (digits // 2)
        rational_vector = [
            F(int(mp.nint(x / vector_scale * denominator)), denominator)
            for x in vector
        ]
        result = interval_test(v0, v1, c, h, rational_vector, digits + 20)
        if result is not None:
            quadratic, simple_gap, lower_gap, upper_gap = result
            return {
                "v0": str(v0), "v1": str(v1), "c": str(c),
                "delta": str(delta), "nu_exact": str(nu), "minimal_matrix_size": size,
                "h": str(h), "nodes": [str(j * h) for j in range(size)],
                "witness_vector": list(map(str, rational_vector)),
                "working_decimal_precision": digits,
                "approximate_normalized_schur_complement": mp.nstr(schur, 30),
                "quadratic_form_interval": mp.iv.nstr(quadratic, 30),
                "sign_split_log_gap_interval": mp.iv.nstr(simple_gap, 30),
                "lower_envelope_gap_interval": (mp.iv.nstr(lower_gap, 30)
                                                if lower_gap is not None else None),
                "upper_envelope_gap_interval": (mp.iv.nstr(upper_gap, 30)
                                                if upper_gap is not None else None),
                "verification": "strict negative upper interval endpoint for rational witness",
                "note": ("Displayed numbers are rounded; verification uses full interval precision. "
                         "A null strengthened bound is unresolved or incompatible with that "
                         "envelope direction; the sign-split certificate remains valid."),
            }
        digits *= 2
    raise RuntimeError("No certificate verified within the explicit precision limit.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v0", default="1")
    parser.add_argument("--v1", default="0")
    parser.add_argument("--c", default="-3/2")
    parser.add_argument("--delta", default="1")
    parser.add_argument("--max-digits", type=int, default=2560)
    # argparse otherwise mistakes a separated value such as '-2/3' for an option.
    argv, normalized, index = sys.argv[1:], [], 0
    fraction_options = {"--v0", "--v1", "--c", "--delta"}
    while index < len(argv):
        if argv[index] in fraction_options and index + 1 < len(argv):
            try:
                F(argv[index + 1])
            except (ValueError, ZeroDivisionError):
                pass
            else:
                normalized.append(argv[index] + "=" + argv[index + 1])
                index += 2
                continue
        normalized.append(argv[index])
        index += 1
    args = parser.parse_args(normalized)
    if args.max_digits < 80:
        parser.error("--max-digits must be at least 80")
    try:
        result = construct(F(args.v0), F(args.v1), F(args.c), F(args.delta), args.max_digits)
    except (ValueError, ZeroDivisionError) as error:
        print(json.dumps({"status": "invalid_or_realizable_input", "reason": str(error)}))
        raise SystemExit(2)
    except RuntimeError as error:
        print(json.dumps({"status": "unresolved", "reason": str(error)}))
        raise SystemExit(3)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
