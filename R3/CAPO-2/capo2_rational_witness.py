#!/usr/bin/env python3
"""Exact rational certificate for a nonrealizable Riccati KL comparator.

Only Python's standard library is used. All inequalities establishing the
strict negativity of the quadratic form and the KL gap use exact rational arithmetic.
Decimal values printed at the end are display approximations, not premises.

Parameters: v0=1, v1=0, c=-3/2, delta=1.
M_c(t)=cosh(sqrt(3)*t/2)^(4/3).
K_ij=M_c((i+j)/6), 0<=i,j<=3.
z=(-23/24, 71/24, -3, 1).

For every natural exponential family whose variance function V satisfies
-3/2 <= V'' <= 0 along the unit natural-parameter step, with initial
variance 1 and initial derivative 0,
the main comparison theorem and this certificate imply
    D(1)-D_c(1) > 597/10**9 = 5.97e-7.
This is a rigorous positive gap, not an optimized gap constant.
"""

from decimal import Decimal, localcontext
from fractions import Fraction as F
import json


def cube_floor(n):
    """Return the exact integer floor of the cube root of n>=0."""
    if n < 0:
        raise ValueError("nonnegative integer required")
    lo, hi = 0, 1 << ((n.bit_length() + 2) // 3)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if mid**3 <= n:
            lo = mid
        else:
            hi = mid
    return lo if hi**3 > n else hi


def cube_root_bounds(x, digits=60):
    """Enclose a positive rational cube root on a fixed decimal grid."""
    scale = 10**digits
    integer = (x.numerator * scale**3) // x.denominator
    root = cube_floor(integer)
    lower, upper = F(root, scale), F(root + 1, scale)
    assert lower**3 <= x < upper**3
    return lower, upper


def kernel_bounds(n, terms=50):
    # cosh(sqrt(3)*n/12) = sum_{k>=0} (n*n/48)^k/(2k)!.
    a = F(n*n, 48)
    term = F(1)
    partial = term
    for k in range(1, terms+1):
        term *= a / ((2*k-1)*(2*k))
        partial += term
    next_term = term*a / ((2*terms+1)*(2*terms+2))
    max_tail_ratio = a / ((2*terms+3)*(2*terms+4))
    assert 0 <= max_tail_ratio < 1
    tail_upper = next_term / (1-max_tail_ratio)
    lower_cosh, upper_cosh = partial, partial+tail_upper
    lower = cube_root_bounds(lower_cosh**4)[0]
    upper = cube_root_bounds(upper_cosh**4)[1]
    return lower, upper


def decimal_string(value, digits=45):
    with localcontext() as context:
        context.prec = digits
        return str(Decimal(value.numerator)/Decimal(value.denominator))


def main():
    z = [F(-23,24), F(71,24), F(-3), F(1)]
    kernels = [kernel_bounds(n) for n in range(7)]
    plus_lo = plus_hi = minus_lo = minus_hi = F(0)
    for i in range(4):
        for j in range(4):
            coefficient = z[i]*z[j]
            lower, upper = kernels[i+j]
            if coefficient > 0:
                plus_lo += coefficient*lower
                plus_hi += coefficient*upper
            else:
                minus_lo += -coefficient*lower
                minus_hi += -coefficient*upper
    q_lo, q_hi = plus_lo-minus_hi, plus_hi-minus_lo
    assert q_hi < 0
    # Aggregate by the ordered kernel times 0,1/6,...,1.
    grouped_coefficients = [F(0) for _ in range(7)]
    for i in range(4):
        for j in range(4):
            grouped_coefficients[i+j] += z[i]*z[j]
    weight_intervals = []
    for coefficient, (lower, upper) in zip(grouped_coefficients, kernels):
        weight_intervals.append((coefficient*lower, coefficient*upper)
                                if coefficient >= 0 else
                                (coefficient*upper, coefficient*lower))
    # Bplus=max(0,max_{k>=1}sum_{j>=k}w_j).
    # Its rational upper enclosure and -q_hi give a rigorous lower bound
    # for (-Q)/(Bplus-Q), itself <= log(1-Q/Bplus).
    suffix_hi = F(0)
    bplus_hi = F(0)
    for index in range(6, 0, -1):
        suffix_hi += weight_intervals[index][1]
        bplus_hi = max(bplus_hi, suffix_hi)
    assert bplus_hi > 0
    rational_gap = -q_hi/(bplus_hi-q_hi)
    advertised = F(597,10**9)
    assert rational_gap > advertised
    result = {
        "arithmetic": "exact integer and rational; 50 Taylor terms and 60-digit root grids",
        "parameters": {"v0":1,"v1":0,"a":"-3/2","b":0,"delta":1},
        "witness_vector": [str(x) for x in z],
        "witness_quadratic_interval_decimal": [decimal_string(q_lo),decimal_string(q_hi)],
        "positive_suffix_max_upper_bound_decimal": decimal_string(bplus_hi),
        "proved_gap_strictly_greater_than": str(advertised),
        "rational_gap_lower_bound_decimal": decimal_string(rational_gap),
        "rational_gap_lower_bound_exact": str(rational_gap),
        "note": "Displayed decimals are approximations; certificate comparisons are exact."
    }
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
