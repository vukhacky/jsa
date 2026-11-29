"""Stable, finite-sum Fisher spectrum for noisy majority (odd n).

The source model is f_theta = Maj_n * (theta_0 + sum theta_i x_i),
with base theta=(1,0,...,0). Conditional binomial tails are evaluated in
log-space; no subtraction of two nearly equal tail probabilities is used.
Numerical outputs are diagnostics, not interval-arithmetic certificates.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from scipy.special import gammaln, logsumexp

@dataclass
class Spectrum:
    n: int
    rho: float
    log_J: float
    transverse_over_J: float
    synchronous_over_nJ: float
    fisher_mean_s2: float
    target_transverse_over_J: float
    target_synchronous_over_nJ: float
    asymptotic_delta_over_log_n: float
    target_exponential_rate: float

def log_binom_tables(n: int, p: float):
    out = []
    lp, lq = math.log(p), math.log1p(-p)
    for r in range(n + 1):
        k = np.arange(r + 1, dtype=float)
        out.append(gammaln(r + 1) - gammaln(k + 1)
                   - gammaln(r - k + 1) + k*lp + (r-k)*lq)
    return out

def log_convolution_mass(a, b, index: int) -> float:
    lo, hi = max(0, index - (len(b)-1)), min(len(a)-1, index)
    if lo > hi:
        return -math.inf
    ii = np.arange(lo, hi+1, dtype=int)
    return float(logsumexp(a[ii] + b[index-ii]))

def spectrum(n: int, rho: float) -> Spectrum:
    if n < 3 or n % 2 != 1 or not 0 < rho < 1:
        raise ValueError('Require odd n >= 3 and 0 < rho < 1.')
    p = (1+rho)/2
    plus = log_binom_tables(n, p)
    minus = [x[::-1].copy() for x in plus]
    minus_cdf = [np.logaddexp.accumulate(x) for x in minus]
    half = (n-1)//2
    js, ats, bs, ss = [], [], [], []
    for k in range((n+1)//2, n+1):
        l = n-k
        aa = np.arange(min(k, half)+1, dtype=int)
        remain = half-aa
        logcdf = np.zeros_like(aa, dtype=float)
        mask = remain < l
        logcdf[mask] = minus_cdf[l][remain[mask]]
        logq = float(logsumexp(plus[k][aa] + logcdf))
        if logq >= math.log(0.5):
            raise ArithmeticError('Positive-magnetization posterior tail is not < 1/2.')
        q = math.exp(logq)
        u = -math.expm1(math.log(2) + logq)
        logden = math.log(4) + logq + math.log1p(-q)
        pp = math.exp(log_convolution_mass(plus[k-1], minus[l], half))
        pm = (math.exp(log_convolution_mass(plus[k], minus[l-1], half))
              if l else 0.0)
        dv = 2*rho*u + (1-rho*rho)*(pp-pm)
        vsum = rho*(2*k-n)*u + (1-rho*rho)*(k*pp+l*pm)
        log_weight = (gammaln(n+1)-gammaln(k+1)-gammaln(l+1)
                      -n*math.log(2)+math.log(2))
        j = log_weight+2*math.log(u)-logden
        js.append(j)
        ats.append(log_weight + math.log(k*l/(n*(n-1)))
                   +2*math.log(abs(dv))-logden if l else -math.inf)
        bs.append(log_weight+2*math.log(vsum)-math.log(n)-logden)
        ss.append(j+2*math.log((2*k-n)/n))
    lj, la, lb = map(float, map(logsumexp, [js, ats, bs]))
    r2 = rho*rho
    saddle2 = max(0., 2*r2-1)
    atarget = r2*(1-saddle2)
    gamma = -math.log(2*rho*math.sqrt(1-r2)) if r2 > .5 else 0.
    return Spectrum(n, rho, lj, math.exp(la-lj), math.exp(lb-lj)/n,
                    math.exp(float(logsumexp(ss))-lj), atarget,
                    r2*saddle2, 2*atarget, gamma)

def brute_force(n: int, rho: float):
    from itertools import product
    xx=np.array(list(product((-1.,1.),repeat=n)))
    f=np.sign(xx.sum(axis=1))
    ker=np.prod((1+rho*xx[:,None,:]*xx[None,:,:])/2,axis=2)
    features=np.column_stack([f, f[:,None]*xx])
    vals=ker@features
    u=vals[:,0]
    G=(vals.T/(1-u*u))@vals/(2**n)
    return G[0,0], G[1,1]-G[1,2], np.sum(G[1:,1:])/n

def self_test():
    for n in (3,5,7):
        for rho in (.25,.7,.9):
            sp=spectrum(n,rho)
            J,A,B=brute_force(n,rho)
            np.testing.assert_allclose(
                [math.exp(sp.log_J),sp.transverse_over_J,
                 sp.synchronous_over_nJ], [J,A/J,B/(n*J)],
                rtol=5e-10,atol=5e-12)
    print('PASS: compressed sums agree with direct hypercube enumeration.')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--n', nargs='+', type=int, default=[101,401,1601])
    parser.add_argument('--rho', nargs='+', type=float,
                        default=[.4,.6,2**(-.5),.8,.9])
    parser.add_argument('--output', type=Path, default=Path('spectrum.csv'))
    args=parser.parse_args()
    self_test()
    rows=[]
    for rho in args.rho:
        for n in args.n:
            sp=spectrum(n,rho)
            rows.append(asdict(sp))
            print(f'n={n:4d}, rho={rho:.8f}: A/J={sp.transverse_over_J:.8f}'
                  f' -> {sp.target_transverse_over_J:.8f};'
                  f' B/(nJ)={sp.synchronous_over_nJ:.8f};'
                  f' log J/n={sp.log_J/n:.8f}', flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w', newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

if __name__ == '__main__':
    main()
