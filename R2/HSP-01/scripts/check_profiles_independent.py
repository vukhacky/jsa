"""Compare selected manuscript table entries with 52-digit direct quadrature.

Run python check_profiles_independent.py [--tables directory]. The default
input directory is the one containing this script. The JSON report is sent to
standard output. Bisection uses the mixed coefficient's stationarity equation.
"""
import argparse
import csv
import json
from pathlib import Path

import mpmath as mp


def profile(z):
    """Return the directional height, Gaussian profile and its slope."""
    if z == 0:
        return mp.mpf("0.5"), (mp.pi / 2) ** 2, mp.mpf(0)
    m = -mp.expm1(-z)
    intervals = [0, mp.pi / 3, mp.pi / 2]

    def radicand(u):
        return 1 - m * mp.sin(u) ** 2

    k = mp.quad(lambda u: 1 / mp.sqrt(radicand(u)), intervals)
    e = mp.quad(lambda u: mp.sqrt(radicand(u)), intervals)
    return (k - e) / (m * k), k * e, m * k * k


def bisect(increasing_function, upper):
    lower = mp.mpf(0)
    if increasing_function(lower) == 0:
        return lower
    if not increasing_function(lower) < 0 < increasing_function(upper):
        raise ValueError("The chosen interval does not bracket a root.")
    for _ in range(72):
        midpoint = (lower + upper) / 2
        if increasing_function(midpoint) < 0:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2


def normalized_gaussian(theta):
    theta = max(theta, 1 - theta)
    if abs(theta - mp.mpf("0.5")) < mp.mpf("1e-14"):
        return mp.mpf(1)
    z = bisect(lambda z: profile(z)[0] - theta, mp.mpf(35))
    return profile(z)[1] / (mp.pi / 2) ** 2


def mixed(v):
    v = max(v, 1 - v)
    if abs(v - mp.mpf("0.5")) < mp.mpf("1e-14"):
        return (mp.pi / 2) ** 2 + 2

    def gradient(z):
        theta, _, slope = profile(z)
        return slope - v / theta**2 + (1 - v) / (1 - theta)**2

    z = bisect(gradient, mp.mpf(5))
    theta, coefficient, _ = profile(z)
    return coefficient + v / theta + (1 - v) / (1 - theta)


def compare(table, evaluate):
    with table.open(newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        rows = list(reader)
    if len(rows) != 201:
        raise ValueError(f"Expected 201 data rows in {table.name}.")
    examples = []
    for index in (0, 37, 100, 171, 200):
        parameter = mp.mpf(rows[index][0])
        recorded = mp.mpf(rows[index][1])
        computed = evaluate(parameter)
        error = abs(computed - recorded)
        if error >= mp.mpf("1e-9"):
            raise ArithmeticError(f"{table.name} at {parameter}: error {error}")
        examples.append({
            "abscissa": str(parameter),
            "computed": mp.nstr(computed, 24),
            "csv_absolute_error": mp.nstr(error, 9),
        })
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    mp.mp.dps = 52
    checks = {
        "gaussian": compare(args.tables / "gaussian.csv", normalized_gaussian),
        "mixed": compare(args.tables / "mixed.csv", mixed),
    }
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
