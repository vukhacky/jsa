"""Reproduce the matched-accuracy LP comparison with rational postchecks.

Input is generated from a type table. Timings start from that table, include
expansion (when used), LP solves and the same final feasibility/certificate
check for each method. No proprietary solver or external data is needed.
"""
from __future__ import annotations
import argparse
import csv
from fractions import Fraction as F
import json
import os
from pathlib import Path
import platform
import time
import warnings

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csc_matrix


def instance(seed, copies):
    rng = np.random.default_rng(seed)
    groups, types, resources = 4, 12, 3
    group = np.repeat(np.arange(groups), types)
    reserve = np.arange(groups) * types
    consumption = rng.integers(1, 10, size=(resources, len(group)))
    profit = rng.integers(1, 31, size=len(group)) + consumption.sum(axis=0)
    consumption[:, reserve] = 0
    profit[reserve] = 0
    capacity = np.full(len(group), copies)
    capacity[reserve] = 5 * copies
    quota = np.full(groups, 4 * copies)
    budget = np.array([48, 54, 51]) * copies
    return group, consumption, profit, capacity, quota, budget


def solve(group, consumption, profit, capacity, quota, budget):
    columns = np.arange(len(group))
    assignment = csc_matrix((np.ones(len(group)), (group, columns)),
                            shape=(len(quota), len(group)))
    bounds = np.column_stack((np.zeros(len(group)), capacity))
    # SciPy forwards the explicit HiGHS thread settings to the backend.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*",
                                category=OptimizeWarning)
        out = linprog(-profit, A_ub=csc_matrix(consumption), b_ub=budget,
                      A_eq=assignment, b_eq=quota, bounds=bounds, method="highs-ds",
                      options={"primal_feasibility_tolerance": 1.e-9,
                               "dual_feasibility_tolerance": 1.e-9,
                               "threads": 1, "parallel": False})
    if not out.success:
        raise RuntimeError(out.message)
    return out


def rational(value):
    return F(float(value)).limit_denominator(1000000)


def check(table, allocation, prices):
    group, resource, profit, cap, quota, budget = table
    z = [rational(t) for t in allocation]
    pi = [rational(t) for t in prices]
    assert all(v >= 0 for v in pi) and all(0 <= v <= int(c) for v, c in zip(z, cap))
    for g, q in enumerate(quota):
        assert sum(z[j] for j in np.flatnonzero(group == g)) == int(q)
    for row, b in zip(resource, budget):
        assert sum(int(a)*x for a, x in zip(row, z)) <= int(b)
    lower = sum(int(p)*x for p, x in zip(profit, z))
    score = [int(profit[j])-sum(int(resource[h, j])*pi[h] for h in range(len(pi)))
             for j in range(len(z))]
    upper = sum(int(b)*t for b, t in zip(budget, pi))
    for g, q in enumerate(quota):
        remaining = int(q)
        for j in sorted(np.flatnonzero(group == g), key=score.__getitem__, reverse=True):
            chosen = min(int(cap[j]), remaining)
            upper += chosen*score[j]
            remaining -= chosen
            if remaining == 0:
                break
        assert remaining == 0
    assert lower <= upper
    return lower, upper


def benchmark(table, method):
    group, resource, profit, cap, quota, budget = table
    start = time.perf_counter()
    active_counts = []
    if method == "expanded":
        t = np.repeat(np.arange(len(group)), cap)
        out = solve(group[t], resource[:,t], profit[t], np.ones(len(t)), quota, budget)
        allocation = np.bincount(t, weights=out.x, minlength=len(group))
        lower, upper = check(table, allocation, -out.ineqlin.marginals)
        active_counts.append(len(t))
    elif method == "aggregated":
        out = solve(*table)
        lower, upper = check(table, out.x, -out.ineqlin.marginals)
        active_counts.append(len(group))
    else:
        active = profit == 0
        while True:
            active_counts.append(int(active.sum()))
            out = solve(group[active], resource[:,active], profit[active], cap[active], quota, budget)
            prices = -out.ineqlin.marginals
            allocation = np.zeros(len(group))
            allocation[active] = out.x
            lower, upper = check(table, allocation, prices)
            if upper == lower:
                break
            score = profit - resource.T @ prices + out.eqlin.marginals[group]
            new = []
            for g in range(len(quota)):
                candidates = np.flatnonzero((group==g) & ~active)
                if candidates.size:
                    j = int(candidates[np.argmax(score[candidates])])
                    if score[j] > 1e-8:
                        new.append(j)
            if not new:
                raise AssertionError("A positive certified gap with no improving type")
            active[new] = True
        assert len(active_counts) <= 1 + len(group) - len(quota)
    assert lower == upper, (method, lower, upper)
    return dict(method=method, objective=str(lower), relative_gap=0,
                last_variables=active_counts[-1], solves=len(active_counts),
                seconds=time.perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--copies", type=int, nargs="+", default=[8, 64, 256])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    methods = np.array(["expanded", "aggregated", "restricted"])
    benchmark(instance(7000, 2), "aggregated")  # warm up the HiGHS interface
    rows = []
    for m in args.copies:
        for seed in range(args.seeds):
            table = instance(seed, m)
            for repeat in range(args.repeats):
                order = np.random.default_rng([m, seed, repeat]).permutation(methods)
                batch = []
                for method in order:
                    batch.append(benchmark(table, str(method)))
                assert len({x["objective"] for x in batch}) == 1
                rows.extend(dict(copies=m, items=int(table[3].sum()), seed=seed,
                                 repeat=repeat, **x) for x in batch)
    with (args.out/"coupled_quotas.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    environment = {"python":platform.python_version(), "numpy":np.__version__,
                   "scipy":scipy_version, "platform":platform.platform(),
                   "processor":platform.processor(), "highs_threads":1, "highs_parallel":False,
                   "blas_threads":os.environ.get("OPENBLAS_NUM_THREADS"),
                   "omp_threads":os.environ.get("OMP_NUM_THREADS"),
                   "seeds":args.seeds,"copies":args.copies,"repeats":args.repeats}
    (args.out/"environment.json").write_text(json.dumps(environment, indent=2)+"\n")
    for m in args.copies:
        for method in methods:
            subset=[x for x in rows if x["copies"]==m and x["method"]==method]
            print(m, method, "median_ms", round(1000*np.median([x["seconds"] for x in subset]),2),
                  "median_final_variables", np.median([x["last_variables"] for x in subset]),
                  "median_solves", np.median([x["solves"] for x in subset]))

if __name__ == "__main__":
    main()
