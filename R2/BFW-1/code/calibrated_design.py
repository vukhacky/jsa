"""Pilot-fitted cone sketch and finite-dimensional checks for odd majority."""
from __future__ import annotations
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from refinement_checks import conditional_features, sample_importance_rows


def fit_sketch(n, matched_products, interval, rows, rng):
    """Return fitted correlation, unscaled feature rows, and log scaling factor.

    To use the sketch on a direction h, multiply (features @ h) by
    exp(log_scale). Separating the scale avoids overflowing a large Fisher mass.
    Calibration input consists of independent paired products X_i * Y_i.
    """
    a, b = interval
    if not 0 < a < b < 1:
        raise ValueError("Require 0 < a < b < 1")
    bits = np.asarray(matched_products)
    if bits.ndim != 1 or not bits.size or not np.isin(bits, [-1, 1]).all():
        raise ValueError("Matched products must be a nonempty one-dimensional array of signs")
    if not isinstance(rows, (int, np.integer)) or rows < 1:
        raise ValueError("Require a positive integer row count")
    rho = float(np.clip(np.mean(bits), a, b))
    table, positive, negative = conditional_features(n, rho)
    features, _ = sample_importance_rows(table, positive, negative, rows, rng)
    return rho, features, (table.log_fisher() - math.log(4) - math.log(rows)) / 2


def direct_tables(x, rho):
    """Enumerate the cube independently of the shell formulas in the design."""
    f = np.sign(x.sum(axis=1))
    kernel = np.prod((1 + rho*x[:, None, :]*x[None, :, :])/2, axis=2)
    posterior = kernel @ np.column_stack([f, f[:, None]*x])
    u = posterior[:, 0]
    weights = u*u / (1-u*u)
    rows = posterior/u[:, None]
    gram = (rows.T*weights) @ rows / len(x)
    return np.log(weights), rows[:, 1:], gram


def check(seed=20261128):
    a, b = .25, .85
    rng = np.random.default_rng(seed)
    count = 0
    maxima = dict(weight_fraction=0., feature_fraction=0., gram_lower_excess=0.,
                  gram_upper_excess=0., radial_lower_shortfall=0.)
    for n in (3, 5, 7):
        x = np.array(list(itertools.product([-1., 1.], repeat=n)))
        coordinates = rng.normal(size=(128, n))
        coordinates /= np.abs(coordinates).sum(axis=1)[:, None]
        directions = np.column_stack([-np.ones(len(coordinates)), coordinates])
        lf=2/a + (4*n-2)/(1-b)
        lw=1+(1/a+b)*(2*b/(1-b*b)+2*(n-1)/(1-b)+1/a)
        shift = .001
        for rho in (.3, .45, .65, .8):
            for sign in (-1, 1):
                fitted = rho+sign*shift
                logf, w, gram = direct_tables(x, rho)
                logf2, w2, gram2 = direct_tables(x, fitted)
                maxima['weight_fraction'] = max(maxima['weight_fraction'], np.max(abs(logf2-logf))/(lf*shift))
                maxima['feature_fraction'] = max(maxima['feature_fraction'], np.max(abs(w2-w))/(lw*shift))
                pop = np.einsum('ki,ij,kj->k',directions,gram,directions)
                estimated = np.einsum('ki,ij,kj->k',directions,gram2,directions)
                factors = estimated/pop
                lower=math.exp(-lf*shift)*max(0.,1-lw*shift)**2
                upper=math.exp(lf*shift)*(1+lw*shift)**2
                maxima['gram_lower_excess']=max(maxima['gram_lower_excess'],lower-factors.min())
                maxima['gram_upper_excess']=max(maxima['gram_upper_excess'],factors.max()-upper)
                slope=(logf2[-1]-logf[-1])/(sign*shift)
                maxima['radial_lower_shortfall']=max(maxima['radial_lower_shortfall'],n*a-slope)
                count+=len(directions)
    assert maxima['weight_fraction']<=1+1e-9 and maxima['feature_fraction']<=1+1e-9
    assert max(v for k,v in maxima.items() if k.endswith(('excess','shortfall'))) <= 1e-9
    bits=rng.choice([-1,1],size=1000,p=[.2,.8])
    rho, feature_rows, log_scale = fit_sketch(11,bits,(a,b),128,rng)
    assert rho == np.clip(np.mean(bits),a,b) and feature_rows.shape == (128,12) and np.isfinite(log_scale)
    return dict(seed=seed,direction_parameter_cases=count,ratios_and_violations={k:float(v) for k,v in maxima.items()},
                smoke_test=dict(fitted_rho=rho,dimension=11,calibration_bits=1000,sketch_rows=128,log_scale=log_scale),
                scope="Floating-point diagnostic on specified directions and inputs.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=json.dumps(check(),indent=2)+"\n"
    if args.output:
        args.output.write_text(result)
    print(result,end="")
