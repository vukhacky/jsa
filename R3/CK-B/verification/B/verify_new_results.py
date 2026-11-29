#!/usr/bin/env python3
"""Independent diagnostics for the new analytic results in Paper B.

These calculations are not interval certificates and do not replace the
written proofs. In particular, the asymmetric binary experiment below is
not claimed to be a noisy Boolean inner function.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.stats import binom

mp.mp.dps = 90


def phi(x):
    x = mp.mpf(x)
    if abs(x) == 1:
        return mp.log(2)
    return ((1 + x) * mp.log1p(x) + (1 - x) * mp.log1p(-x)) / 2


def psi(x):
    x = mp.mpf(x)
    if x == -1:
        return mp.mpf(1)
    return (1 + x) * mp.log1p(x) - x


def entropy(x):
    x = mp.mpf(x)
    return -x * mp.log(x) - (1 - x) * mp.log1p(-x)


def layer_rates(rho, a):
    rho, a = mp.mpf(rho), mp.mpf(a)
    eps = (1 - rho) / 2
    v = eps + rho * a
    x = 1 - 2 * a
    lam = mp.asinh(2 * rho**2 * x / (1 - rho**2))
    cumulant = ((1 - v) * mp.log(1 - eps + eps * mp.exp(lam))
                + v * mp.log(eps + (1 - eps) * mp.exp(lam)))
    middle = lam / 2 - cumulant
    active = entropy(v) - entropy(a)
    # Check the active optimizer independently.
    lam_active = mp.log(a / (1 - a))
    cumulant_active = (
        (1 - v) * mp.log(1 - eps + eps * mp.exp(lam_active))
        + v * mp.log(eps + (1 - eps) * mp.exp(lam_active)))
    identity_error = abs(a * lam_active - cumulant_active - active)
    assert identity_error < mp.mpf("1e-75")
    return v, active, middle


rate_rows = []
for rho in map(mp.mpf, ["0.55", "0.70", "0.72", "0.80", "0.95"]):
    for alpha in map(mp.mpf, ["0.01", "0.001", "0.0001"]):
        v, active, middle = layer_rates(rho, mp.mpf(".5") - alpha)
        normalized = (middle - active) / alpha**2
        expected = 2 * (2 * rho**2 - 1) / (1 - rho**2)
        rate_rows.append({
            "rho": str(rho), "alpha": str(alpha),
            "gap_over_alpha_squared": str(normalized),
            "predicted_limit": str(expected),
            "difference": str(normalized - expected)})

barrier_rows = []
for rho in [mp.mpf(".30"), mp.mpf(".60"), mp.mpf(".70"), 1/mp.sqrt(2)]:
    for a in map(mp.mpf, [".05", ".15", ".30", ".45", ".49"]):
        _, active, middle = layer_rates(rho, a)
        assert middle < active
        barrier_rows.append({"rho": str(rho), "a": str(a),
                             "rate_gap": str(middle - active)})

# Finite, lattice-rounded layer probabilities. Direct convolution only
# adds nonnegative numbers, avoiding subtractive tail cancellation.
lattice_rows = []
rho, a = .8, .4
eps = (1-rho)/2
for n in [101, 301, 1001, 2001]:
    k = math.floor(a*n)
    r = round(n*(eps+rho*k/n))
    pmf0 = binom.pmf(np.arange(n-r+1), n-r, eps)
    pmf1 = binom.pmf(np.arange(r+1), r, 1-eps)
    pmf = np.convolve(pmf0, pmf1)
    b = float(pmf[k])
    defect_upper = 2*float(pmf[(n+1)//2:].sum())
    assert b > 0 and defect_upper > 0
    lattice_rows.append({"n": n, "k": k, "r": r,
                         "active_posterior": b,
                         "majority_defect_upper": defect_upper,
                         "defect_to_activation_ratio": defect_upper/b})
assert all(lattice_rows[i+1]["defect_to_activation_ratio"] <
           lattice_rows[i]["defect_to_activation_ratio"]
           for i in range(len(lattice_rows)-1))

# A two-output asymmetric binary experiment: U=-1 with probability1/3
# and U=1/2 with probability2/3. It is NOT presented as T_rho g.
rho = mp.mpf(4)/5
law = [(mp.mpf(-1), mp.mpf(1)/3),
       (mp.mpf(1)/2, mp.mpf(2)/3)]


def profile(t):
    t = mp.mpf(t)
    return phi(rho*t)-sum(p*psi(t*u) for u,p in law)


assert 2**10*3**39 > 5**30
assert 2592 < 3125
symmetric_gap = phi(rho)-sum(p*phi(u) for u,p in law)
assert symmetric_gap > 0 and profile(1) < 0
assert abs(profile(1)-mp.log(mp.mpf(2592)/3125)/5) < mp.mpf("1e-80")

rare_rows = []
for n in [5, 10, 20, 40, 80]:
    gain_over_p = mp.mpf(0)
    response_over_p = mp.mpf(0)
    for j in range(n+1):
        tilted_weight = mp.binomial(n,j)*((1+rho)/2)**(n-j)*((1-rho)/2)**j
        b = ((1+rho)/2)**(n-j)*((1-rho)/2)**j
        gain_over_p += tilted_weight*(profile(1)/2
                                      +(1-b/2)*profile(-b/(2-b))/b)
        response_over_p += tilted_weight*(mp.mpf(".5")+b/(2*(2-b)))
    rare_rows.append({"n": n, "gain_over_p": str(gain_over_p),
                      "response_over_p": str(response_over_p),
                      "normalized_gain": str(gain_over_p/response_over_p),
                      "target_profile": str(profile(1))})

def interpolation_coefficients(r, t):
    A = t*mp.atanh(r*t)/mp.atanh(r)
    B = (mp.atanh(r*t)-r*t)/(mp.atanh(r)-r)
    chi = lambda u: phi(u)-psi(u)
    c = (B*chi(r)-chi(r*t))/r
    d = phi(r*t)-A*phi(r)
    return (A+B)/2, (A-B)/2, c, d


# Numerical checks of the analytic Hermite majorant, including all four
# contact conditions. These checks are diagnostics, not an interval proof.
interpolation_rows = []
for r in map(mp.mpf, [".000001", ".01", ".2", ".5", ".8", ".99", ".999999"]):
    for t in map(mp.mpf, ["-.9999", "-.8", "-.1", ".000001", ".1", ".8", ".9999"]):
        a0, b0, c0, d0 = interpolation_coefficients(r,t)
        S = lambda u: a0*psi(u)+b0*psi(-u)+c0*u+d0-psi(t*u)
        Sp = lambda u: a0*mp.log1p(u)-b0*mp.log1p(-u)+c0-t*mp.log1p(t*u)
        contact_error = max(abs(S(r)),abs(S(-r)),abs(Sp(r)),abs(Sp(-r)))
        points = [mp.mpf(j)/100 for j in range(-100,101)]
        minimum = min(S(u) for u in points)
        assert min(a0,b0) > 0
        assert contact_error < mp.mpf("1e-65")
        assert minimum > -mp.mpf("1e-65")
        K = lambda u: phi(r*u)-sum(p*psi(u*v) for v,p in law)
        identity_error = abs(K(t)-a0*K(1)-b0*K(-1)-sum(p*S(v) for v,p in law))
        assert identity_error < mp.mpf("1e-65")
        interpolation_rows.append({
            "rho": str(r), "t": str(t),
            "contact_error": str(contact_error),
            "grid_minimum": str(minimum),
            "deficit_identity_error": str(identity_error)})

# The explicit O(log(1/delta)) witness on the abstract experiment.
delta = -profile(1)
n_witness = int(mp.ceil(mp.log(2/delta)/mp.log(2/(1+rho))))
gain_over_p = mp.mpf(0)
for j in range(n_witness+1):
    b = ((1+rho)/2)**(n_witness-j)*((1-rho)/2)**j
    tilted_weight = mp.binomial(n_witness,j)*b
    gain_over_p += tilted_weight*(profile(1)/2
                                  +(1-b/2)*profile(-b/(2-b))/b)
assert gain_over_p <= -delta/3
witness = {"outside_bits": n_witness, "delta": str(delta),
           "gain_over_activation": str(gain_over_p),
           "proved_upper_bound": str(-delta/3),
           "not_claimed_boolean_inner": True}

report = {
    "status": "PASS_DIAGNOSTICS_NOT_A_PROOF_CERTIFICATE",
    "rate_expansion": rate_rows,
    "layer_mechanism_barrier": barrier_rows,
    "finite_lattice_layer_checks": lattice_rows,
    "abstract_binary_experiment": {
        "not_claimed_boolean_realizable": True,
        "symmetric_gap": str(symmetric_gap),
        "one_sided_deficit_at_one": str(profile(1)),
        "rare_witnesses": rare_rows},
    "two_endpoint_interpolation": interpolation_rows,
    "explicit_finite_witness": witness,
}
out = Path(__file__).with_name("new_result_diagnostics.json")
out.write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps({
    "status": report["status"], "output": str(out),
    "rate_cases": len(rate_rows), "barrier_cases": len(barrier_rows),
    "lattice_cases": len(lattice_rows),
    "last_lattice_ratio": lattice_rows[-1]["defect_to_activation_ratio"],
    "abstract_profile_K1": str(profile(1)),
    "interpolation_cases": len(interpolation_rows),
    "explicit_witness_bits": n_witness}, indent=2))
