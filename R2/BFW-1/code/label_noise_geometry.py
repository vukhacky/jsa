"""Finite-resolution Fisher geometry for noisy majority.

Research diagnostics: exact finite sums evaluated in floating-point log space.
No Monte Carlo value or finite-n computation is used as a proof.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import argparse, csv, math
import numpy as np
from scipy.special import gammaln, logsumexp, xlogy, betaln
from scipy.optimize import brentq, minimize_scalar

LOG2=math.log(2.)

def rate_I(s):
    s=np.asarray(s,dtype=float)
    if np.any(np.abs(s)>1): raise ValueError('magnetization outside [-1,1]')
    return .5*(xlogy(1+s,1+s)+xlogy(1-s,1-s))

def rate_K(s,rho):
    if not 0<rho<1: raise ValueError('Require 0<rho<1')
    s=np.asarray(s,dtype=float)
    if np.any((s<0)|(s>1)): raise ValueError('Require 0<=s<=1')
    c=1-rho*rho
    w=2*s*rho/(c+np.sqrt(c*c+4*s*s*rho*rho))
    return .5*np.log1p(-w*w)-.5*((1+s)*np.log1p(-rho*w)+(1-s)*np.log1p(rho*w))

def phase_constants(rho):
    r2=rho*rho
    supercritical=r2>.5+1e-14
    s=math.sqrt(2*r2-1) if supercritical else 0.
    gamma=-math.log(2*rho*math.sqrt(1-r2)) if supercritical else 0.
    i=float(rate_I(s)); k=float(rate_K(s,rho))
    return dict(rho=rho,s_star=s,Gamma=gamma,I_star=i,K_star=k,
                beta_LAN=i+k,K_max=-.5*math.log1p(-r2))

def detection_exponent(a,rho):
    if a<=0: raise ValueError('Require a>0')
    co=phase_constants(rho)
    if rho*rho<=.5+1e-14: return 2*a,0.
    if a>=co['K_star']: return 2*a-co['Gamma'],co['s_star']
    s=brentq(lambda t: float(rate_K(t,rho))-a,0.,co['s_star'],xtol=5e-15)
    return a+float(rate_I(s)),s

def active_exponent(a,rho):
    return 2*a-min(a,phase_constants(rho)['K_max'])

@dataclass
class PosteriorTable:
    n: int
    rho: float
    k: np.ndarray
    s: np.ndarray
    log_pi: np.ndarray
    log_q: np.ndarray
    log_r: np.ndarray

    @property
    def log_one_minus_q(self):
        return np.log1p(-np.exp(self.log_q))

    def log_fisher(self,log_epsilon=-math.inf):
        # Fisher information for epsilon, not for the amplitude 1-2 epsilon.
        lqeps=np.logaddexp(self.log_q,log_epsilon+self.log_r)
        lone=np.log1p(-np.exp(lqeps))
        return float(logsumexp(self.log_pi+2*self.log_r-lqeps-lone))

    def log_hellinger2(self,log_epsilon):
        if log_epsilon>math.log(.25): raise ValueError('epsilon must be <=1/4')
        ld=log_epsilon+self.log_r
        lqe=np.logaddexp(self.log_q,ld)
        l1qe=np.log1p(-np.exp(lqe))
        l1q=self.log_one_minus_q
        lterm1=2*ld-2*np.logaddexp(.5*self.log_q,.5*lqe)
        lterm2=2*ld-2*np.logaddexp(.5*l1q,.5*l1qe)
        return float(logsumexp(self.log_pi+np.logaddexp(lterm1,lterm2)))

    def lindeberg_ratio(self,log_m,threshold=1.):
        lf=self.log_fisher()
        cut=math.log(threshold)+.5*(log_m+lf)
        lp=self.log_r-self.log_q
        ln=self.log_r-self.log_one_minus_q
        terms=[]
        if np.any(lp>cut):
            mask=lp>cut
            terms.extend((self.log_pi+self.log_q+2*lp)[mask].tolist())
        if np.any(ln>cut):
            mask=ln>cut
            terms.extend((self.log_pi+self.log_one_minus_q+2*ln)[mask].tolist())
        return math.exp(float(logsumexp(terms))-lf) if terms else 0.

def posterior_table(n,rho):
    if n<3 or n%2!=1 or not 0<rho<1:
        raise ValueError('Require odd n>=3 and 0<rho<1')
    p=(1+rho)/2
    lp,lm=math.log(p),math.log1p(-p)
    plus=[]
    for N in range(n+1):
        kk=np.arange(N+1,dtype=float)
        plus.append(gammaln(N+1)-gammaln(kk+1)-gammaln(N-kk+1)+kk*lp+(N-kk)*lm)
    minus_cdf=[np.logaddexp.accumulate(row[::-1]) for row in plus]
    half=(n-1)//2
    karr=np.arange((n+1)//2,n+1)
    logqs=[]
    for k in karr:
        l=n-k
        aa=np.arange(min(k,half)+1,dtype=int)
        rem=half-aa
        logcdf=np.zeros_like(aa,dtype=float)
        mask=rem<l
        logcdf[mask]=minus_cdf[l][rem[mask]]
        logq=float(logsumexp(plus[k][aa]+logcdf))
        if not logq < -LOG2: raise ArithmeticError('tail not < 1/2')
        logqs.append(logq)
    logq=np.array(logqs)
    logr=np.log(-np.expm1(LOG2+logq))
    logpi=(gammaln(n+1)-gammaln(karr+1)-gammaln(n-karr+1)-n*LOG2+LOG2)
    return PosteriorTable(n,rho,karr,(2*karr-n)/n,logpi,logq,logr)

def self_test():
    from itertools import product
    rng=np.random.default_rng(298417)
    # Finite sums independently compared to full hypercube enumeration.
    for n in (3,5,7):
        xx=np.array(list(product((-1.,1.),repeat=n)))
        f=np.sign(xx.sum(1))
        for rho in (.2,.6,.9):
            tab=posterior_table(n,rho)
            ker=np.prod((1+rho*xx[:,None,:]*xx[None,:,:])/2,axis=2)
            u=ker@f
            np.testing.assert_allclose(math.exp(tab.log_fisher()),
                                       np.mean(4*u*u/(1-u*u)),rtol=2e-10)
            for eps in (.001,.03,.2):
                p0=np.column_stack(((1+u)/2,(1-u)/2))
                p1=np.column_stack(((1+(1-2*eps)*u)/2,(1-(1-2*eps)*u)/2))
                direct=float(np.mean(np.sum((np.sqrt(p0)-np.sqrt(p1))**2,axis=1)))
                val=math.exp(tab.log_hellinger2(math.log(eps)))
                np.testing.assert_allclose(val,direct,rtol=2e-9,atol=1e-15)
                ratio=val/(eps*eps*math.exp(tab.log_fisher(math.log(eps))))
                assert .25-1e-10<=ratio<=1+1e-10,(n,rho,eps,ratio)
    # Check uniform moving-base Fisher comparison at arbitrary Bernoulli tails.
    q=np.exp(rng.uniform(math.log(1e-12),math.log(.5),30000))
    eps=np.exp(rng.uniform(math.log(1e-12),math.log(.25),30000))
    r=1-2*q; d=eps*r; qe=q+d
    hh=d*d/(np.sqrt(q)+np.sqrt(qe))**2+d*d/(np.sqrt(1-q)+np.sqrt(1-qe))**2
    ir=r*r/(qe*(1-qe))
    ratio=hh/(eps*eps*ir)
    assert ratio.min()>=.25-1e-12 and ratio.max()<=1+1e-12
    # Compare analytic phase diagram with direct scalar numerical maximization.
    worst=0.
    for rho in (.3,.6,2**-.5,.72,.8,.9,.97):
        for a in np.linspace(.008,1.2,35):
            d,s=detection_exponent(a,rho)
            ss=np.linspace(0,1,20001)
            val=np.minimum(a,rate_K(ss,rho))-rate_I(ss)
            approx=2*a-float(val.max())
            worst=max(worst,abs(d-approx))
            assert abs(d-approx)<2e-5,(rho,a,d,approx)
    return {'direct_cube_hellinger_cases':27,'direct_cube_fisher_cases':9,'random_binary_cases':30000,
            'phase_grid_cases':245,'maximum_phase_grid_error':worst,
            'minimum_moving_Fisher_ratio':float(ratio.min()),
            'maximum_moving_Fisher_ratio':float(ratio.max())}

def run(outdir, ns=(101,401,1601)):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    import json, platform, scipy
    report=self_test()
    report.update(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
    (outdir/'checks.json').write_text(json.dumps(report,indent=2))
    rows=[]; lind=[]
    configs={.6:[.05,.2,.5],.8:[.04,.12,.3],.9:[.1,.2,.3,.5,.7,.9]}
    for rho, alphas in configs.items():
        co=phase_constants(rho)
        for n in ns:
            tab=posterior_table(n,rho)
            logf=tab.log_fisher()
            for a in alphas:
                le=-a*n;lh=tab.log_hellinger2(le);d,s=detection_exponent(a,rho)
                rows.append(dict(n=n,rho=rho,a=a,observed_Hellinger_exponent=-lh/n,
                                 predicted_exponent=d,Fisher_prediction=2*a-co['Gamma'],
                                 moving_base_Fisher_exponent=tab.log_fisher(le)/n,
                                 moving_base_prediction=2*a-d,
                                 log_ratio_to_frozen_quadratic=lh-2*le-logf+math.log(4),
                                 tilted_magnetization=s))
            if rho*rho>.5:
                for beta in (.4*co['beta_LAN'],.8*co['beta_LAN'],1.2*co['beta_LAN'],1.6*co['beta_LAN']):
                    lind.append(dict(n=n,rho=rho,beta=beta,beta_LAN=co['beta_LAN'],
                                     lindeberg_ratio=tab.lindeberg_ratio(beta*n)))
            print('computed',n,rho,flush=True)
    for name,data in [('hellinger_rates.csv',rows),('lindeberg.csv',lind)]:
        with (outdir/name).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(data[0]));wr.writeheader();wr.writerows(data)
    with (outdir/'phase_constants.csv').open('w',newline='') as f:
        cs=[phase_constants(r) for r in (.6,2**-.5,.75,.8,.9,.95)]
        wr=csv.DictWriter(f,fieldnames=list(cs[0]));wr.writeheader();wr.writerows(cs)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='data')
    ap.add_argument('--n',nargs='+',type=int,default=[101,401,1601])
    args=ap.parse_args();run(args.out,args.n)
