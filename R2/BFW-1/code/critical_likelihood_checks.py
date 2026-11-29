"""Exact finite-sum checks of the fractional Gaussian likelihood lemma.

The characteristic and Laplace exponents are computed by a change of measure,
not by simulating an exponentially large labeled sample.
"""
from pathlib import Path
import csv, math
import numpy as np
from scipy.special import ndtr
from label_noise_geometry import posterior_table
from refinement_checks import saddle_constants

def kernels(logabs,sign):
    # t=1. For very small x use series; for very large x the oscillatory
    # O(x^-2) term is negligible compared to -i/x.
    L=np.asarray(logabs);sg=np.asarray(sign)
    cf=np.empty(L.shape,dtype=complex);lap=np.empty(L.shape)
    lo=L < -10;hi=L > 25;mid=~(lo|hi)
    x=sg[lo]*np.exp(L[lo])
    cf[lo]=-.5-1j*x/6+x*x/24
    lap[lo]=1-.5*x*x
    cf[hi]=-1j*sg[hi]*np.exp(-L[hi]);lap[hi]=np.exp(-2*L[hi])
    x=sg[mid]*np.exp(L[mid])
    cf[mid]=(np.expm1(1j*x)-1j*x)/(x*x)
    lap[mid]=-np.expm1(-x*x)/(x*x)
    return cf,lap

def main():
    rows=[]
    for rho in (.8,.9):
        co=saddle_constants(rho)
        for n in (101,401,1601):
            tab=posterior_table(n,rho); li=tab.log_fisher()
            la_pos=tab.log_r-tab.log_q;la_neg=tab.log_r-tab.log_one_minus_q
            masses=np.exp(np.r_[tab.log_pi+tab.log_q+2*la_pos-li,
                                tab.log_pi+tab.log_one_minus_q+2*la_neg-li])
            assert abs(masses.sum()-1)<1e-10
            for c in (-1.,0.,1.):
                lm=n*co['beta_LAN']+c*math.sqrt(n);ls=.5*(lm+li)
                lx=np.r_[la_pos-ls,la_neg-ls]
                signs=np.r_[np.ones(len(la_pos)),-np.ones(len(la_neg))]
                cf,lap=kernels(lx,signs)
                ex=(masses*cf).sum();el=float(masses@lap)
                p=float(ndtr(c/(2*co['tau'])))
                # Union upper bound mP(|A|>s/10) in tilted coordinates.
                mask=lx>math.log(.1)
                bound=float(np.sum(masses[mask]*np.exp(-2*lx[mask])))
                rows.append(dict(rho=rho,n=n,c=c,information_fraction=p,
                    characteristic_exponent_real=float(ex.real),
                    target_characteristic_real=-p/2,
                    characteristic_exponent_imag=float(ex.imag),
                    square_sum_Laplace_exponent=el,target_Laplace_exponent=p,
                    maximum_increment_union_bound=bound))
            print('likelihood checks',rho,n,flush=True)
    out=Path(__file__).resolve().parents[1]/'data'/'critical_likelihood_checks.csv'
    with out.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
