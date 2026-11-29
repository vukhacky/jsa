#!/usr/bin/env python3
"""Exact rational certificate for the power-exponent critical point.

Uses only Python's standard library. Decimal arithmetic is used solely
to format output; every enclosure and assertion uses Fraction and isqrt.
The analytic uniqueness theorem identifies this critical point with the
global minimizer. This script certifies its location and objective value.
"""

from decimal import Decimal, localcontext
from fractions import Fraction as F
from math import comb, isqrt
from pathlib import Path
import json


def ensure(condition, message):
    if not condition:
        raise ArithmeticError(message)


def sqrt_bounds(x, bits=256):
    if x < 0:
        raise ValueError("Square root of a negative rational")
    scale = 1 << bits
    floor_scaled = isqrt(x.numerator * scale * scale // x.denominator)
    lo = F(floor_scaled, scale)
    hi = F(floor_scaled + 1, scale)
    if lo * lo == x:
        hi = lo
    ensure(lo * lo <= x <= hi * hi, "Invalid square-root enclosure")
    return lo, hi


def h_at_one_bounds(n=80):
    # H(1) = (4/sqrt(3)) int_0^1
    #       [1+(2y^4-1)/3]^(-1/2) dy.
    # The omitted integrand series is bounded in absolute value by
    # sum_{k=n+1}^infty 3^(-k) = 1/(2*3^n).
    total = F(0)
    for k in range(n + 1):
        integral = sum(
            (F(comb(k, j) * ((-2) ** j), 4 * j + 1)
             for j in range(k + 1)), F(0))
        total += F(comb(2 * k, k), 12 ** k) * integral
    rem = F(1, 2 * 3 ** n)
    root_lo, root_hi = sqrt_bounds(F(3))
    ensure(total > rem, "The H(1) lower enclosure must be positive")
    return 4 * (total - rem) / root_hi, 4 * (total + rem) / root_lo


H1_LO, H1_HI = h_at_one_bounds()


def h_from_height_bounds(h, n=20):
    # H(sqrt(1-h^2)) = H(1) - 2 sqrt(h) sum_{k>=0}
    #                         binom(2k,k) h^(2k)/(4^k(4k+1)).
    ensure(0 < h < 1, "Height must be in (0,1)")
    series = sum(
        (F(comb(2 * k, k), 4 ** k * (4 * k + 1)) * h ** (2 * k)
         for k in range(n + 1)), F(0))
    rem = h ** (2 * n + 2) / ((4 * n + 5) * (1 - h * h))
    root_lo, root_hi = sqrt_bounds(h)
    lo = H1_LO - 2 * root_hi * (series + rem)
    hi = H1_HI - 2 * root_lo * series
    ensure(0 < lo <= hi, "Invalid incomplete-integral enclosure")
    return lo, hi


def critical_bounds(h):
    # The derivative of the admissible exponent has the sign of
    # T(h)=H^3-(1-h)^2 H-2(1-h)sqrt((1-h^2)/h).
    lo, hi = h_from_height_bounds(h)
    root_lo, root_hi = sqrt_bounds((1 - h * h) / h)
    ensure(3 * lo * lo > (1 - h) ** 2,
           "Critical polynomial must increase on its H enclosure")
    return (lo ** 3 - (1 - h) ** 2 * lo - 2 * (1 - h) * root_hi,
            hi ** 3 - (1 - h) ** 2 * hi - 2 * (1 - h) * root_lo)


def exponent_on_interval(left, right):
    # H decreases with the height. Bound each positive term in
    # eta(h)=(1+h)/(1-h)-2(1+h)/H(h)^2.
    h_lo = h_from_height_bounds(right)[0]
    h_hi = h_from_height_bounds(left)[1]
    first_lo = (1 + left) / (1 - left)
    first_hi = (1 + right) / (1 - right)
    second_lo = 2 * (1 + left) / h_hi ** 2
    second_hi = 2 * (1 + right) / h_lo ** 2
    return first_lo - second_hi, first_hi - second_lo


def decimal(x, digits=60):
    with localcontext() as ctx:
        ctx.prec = digits
        return str(Decimal(x.numerator) / Decimal(x.denominator))


def encode(interval):
    lo, hi = interval
    return {"lower": str(lo), "upper": str(hi),
            "decimal_lower": decimal(lo), "decimal_upper": decimal(hi)}


def main():
    left = F("0.05471049905042551754")
    right = F("0.05471049905042551755")
    eta_left = F("0.66115674259126717")
    eta_right = F("0.66115674259126718")
    tl = critical_bounds(left)
    tr = critical_bounds(right)
    eta = exponent_on_interval(left, right)
    ensure(tl[1] < 0 < tr[0], "Critical point is not bracketed")
    ensure(eta_left < eta[0] <= eta[1] < eta_right,
           "Exponent enclosure does not fit the claimed bracket")
    result = {
        "status": "PASS",
        "arithmetic": "Exact rational arithmetic and integer square roots",
        "H1": encode((H1_LO, H1_HI)),
        "critical_point_bracket": encode((left, right)),
        "critical_function_at_left": encode(tl),
        "critical_function_at_right": encode(tr),
        "exponent_on_entire_bracket": encode(eta),
        "certified_exponent_bracket": encode((eta_left, eta_right)),
        "interpretation": "Combined with the analytic uniqueness theorem, "
                          "these enclosures certify the global minimizing "
                          "height and optimal power exponent."
    }
    output = Path(__file__).with_name("power_exponent_certificate.json")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "critical_point_lower": decimal(left),
        "critical_point_upper": decimal(right),
        "exponent_lower": decimal(eta[0]),
        "exponent_upper": decimal(eta[1]),
        "certificate": str(output)
    }, indent=2))


if __name__ == "__main__":
    main()
