"""Reproducible floating-point diagnostics for the two revised manuscripts.

These checks are not proofs or rigorous interval certificates. In particular,
Monte Carlo projection values do not certify asymptotic statistical dimension.
"""
from __future__ import annotations
import argparse, csv, itertools, json, math, platform
from pathlib import Path
import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import brentq
from scipy.stats import binom

SEED = 20261110

def cube(n: int) -> np.ndarray:
    return np.asarray(list(itertools.product((-1., 1.), repeat=n)))

def fourier_matrix(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = x.shape[1]
    degrees=[]; cols=[]
    for mask in range(1 << n):
        inds=[i for i in range(n) if mask >> i & 1]
        cols.append(np.prod(x[:,inds],axis=1) if inds else np.ones(len(x)))
        degrees.append(len(inds))
    return np.column_stack(cols), np.asarray(degrees)

def kernel(x: np.ndarray, rho: float) -> np.ndarray:
    return np.prod((1 + rho*x[:,None,:]*x[None,:,:])/2,axis=2)

def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows: return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(out: Path) -> dict:
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    checks={"seed":SEED,"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy_version}
    # General finite-scale (not just endpoint-zero) Hellinger comparison.
    count=40000
    q=np.exp(rng.uniform(np.log(1e-12),np.log(.5),count))
    a=rng.uniform(0,.49,count)
    b=a+rng.uniform(1e-8,1.,count)*(.5-a)
    r=1-2*q;p=q+a*r;t=q+b*r;d=(b-a)*r
    hh=d*d*((np.sqrt(p)+np.sqrt(t))**-2+(np.sqrt(1-p)+np.sqrt(1-t))**-2)
    ref=d*d/(t*(1-t))
    rat=hh/ref
    assert rat.min()>=.25-1e-12 and rat.max()<=1+1e-12
    checks.update(finite_scale_cases=count,finite_scale_ratio_min=float(rat.min()),finite_scale_ratio_max=float(rat.max()))
    # General nuisance-information sandwich, including biased/nonmonotone sources.
    divrows=[]; hrrows=[]; ratio_cases=0
    for n in (3,5,7):
        x=cube(n); fw,deg=fourier_matrix(x)
        fs=[np.sign(x.sum(1)),np.prod(x[:,:2],axis=1),np.where(x.sum(1)>=n-2,1.,-1.)]
        fs.extend(rng.choice((-1.,1.),size=len(x)) for _ in range(4))
        for fi,f in enumerate(fs):
            co=fw.T@f/len(x)
            for rho in (.15,.4,.7,.9):
                vpow=rho**deg
                u=fw@(co*vpow)
                du=fw@(co*deg*rho**np.maximum(deg-1,0))
                for eps in (0.,.1,.24):
                    amp=1-2*eps; wt=1/(1-(amp*u)**2)
                    cc=np.mean(wt*u*du)/np.mean(wt*du*du)
                    eff=4*np.mean(wt*(u-cc*du)**2)
                    mass=(co*vpow)**2; masssum=mass.sum(); prob=mass/masssum
                    mean=np.dot(prob,deg); sec=np.dot(prob,deg**2)
                    V=masssum*np.dot(prob,(deg-mean)**2)/sec
                    bnd=float(np.max(np.abs(amp*u)))
                    lower=4*V;upper=lower/(1-bnd*bnd)
                    tol=1e-11*max(1,upper)
                    assert eff>=lower-tol and eff<=upper+tol,(n,fi,rho,eps,eff,lower,upper)
                    divrows.append(dict(n=n,source=fi,rho=rho,epsilon=eps,efficient_information=eff,lower=lower,upper=upper))
        f=np.sign(x.sum(1)); co=fw.T@f/len(x); W3=float(np.sum(co[deg==3]**2));W1=float(np.sum(co[deg==1]**2))
        for rho in (.08,.04,.02,.01):
            u=fw@(co*rho**deg);du=fw@(co*deg*rho**np.maximum(deg-1,0));wt=1/(1-.8**2*u*u)
            cc=np.mean(wt*u*du)/np.mean(wt*du*du)
            eff=4*np.mean(wt*(u-cc*du)**2);known=4*np.mean(wt*u*u)
            hrrows.append(dict(n=n,rho=rho,efficient_ratio=eff/(16*W3*rho**6),known_ratio=known/(4*W1*rho**2)))
        # Weighted proposal diagnostics; target Gram is exact finite cube average.
        for rho in (.4,.7,.9):
            K=kernel(x,rho);u=K@f;v=np.column_stack((u,K@(f[:,None]*x)))
            F=u*u/(1-u*u);J=F.mean();nu=F/(len(x)*J);R=v/u[:,None]
            ratio_cases+=len(x)*n
            assert np.max(np.abs(R[:,1:]))<=1/rho+1e-10
    checks['nuisance_sandwich_cases']=len(divrows)
    checks['majority_ratio_coordinate_cases']=ratio_cases
    write_csv(out/'spectral_diversity.csv',divrows);write_csv(out/'high_noise_efficiency.csv',hrrows)
    # Approximate proposal dnu/dQ <= K0, exact importance weights retained.
    sketchrows=[]
    for n in (5,7):
        x=cube(n);f=np.sign(x.sum(1))
        for rho in (.6,.9):
            K=kernel(x,rho);u=K@f;v=np.column_stack((u,K@(f[:,None]*x)))
            F=u*u/(1-u*u);J=F.mean();nu=F/(len(x)*J);R=v/u[:,None];Sigma=(R.T*nu)@R
            mixture=.25;proposal=(1-mixture)*nu+mixture/len(x);weights=nu/proposal;K0=1/(1-mixture)
            assert weights.max()<=K0+1e-12
            # Include a radial direction, signed coordinate directions and random feasible directions.
            hh=[];h=np.zeros(n+1);h[0]=-1;hh.append(h)
            for i in range(n):
                for sign in (-1,1):
                    h=np.zeros(n+1);h[0]=-1;h[i+1]=sign;hh.append(h)
            for _ in range(150):
                z=rng.normal(size=n);h=np.r_[-np.abs(z).sum()-rng.uniform(0,1),z];hh.append(h)
            H=np.asarray(hh);truth=np.einsum('ij,jk,ik->i',H,Sigma,H)
            for m in (64,256,1024):
                for rep in range(4):
                    idx=rng.choice(len(x),size=m,p=proposal)
                    rows=R[idx]*np.sqrt(weights[idx,None]);emp=rows.T@rows/m
                    cert=4*np.max(np.abs(emp-Sigma))
                    rats=np.einsum('ij,jk,ik->i',H,emp,H)/truth
                    assert np.max(np.abs(rats-1))<=cert+1e-10
                    sketchrows.append(dict(n=n,rho=rho,m=m,replicate=rep,K0=K0,entrywise_cone_certificate=cert,tested_min=float(rats.min()),tested_max=float(rats.max())))
    write_csv(out/'approximate_proposal.csv',sketchrows);checks['approximate_proposal_trials']=len(sketchrows)
    # Exact binomial check of finite-sample power certificate.
    pcases=[]
    for q0 in (.001,.01,.05):
        for e in (0.,.002):
            qb=q0+e
            for signal in (.02,.08,.2):
                p=q0+signal;d=signal-e
                for N in (500,2000,10000):
                    xx=3.;thr=math.sqrt(2*N*qb*xx)+2*xx/3
                    if d>0 and N*d>=2*thr:
                        fail=float(binom.cdf(math.floor(N*qb+thr),N,p))
                        bound=math.exp(-N*d*d/(8*p))
                        assert fail<=bound*(1+1e-10)+1e-300
                        pcases.append(dict(q=q0,calibration_error=e,signal=signal,N=N,actual_miss=fail,bound=bound))
    write_csv(out/'power_certificate.csv',pcases);checks['exact_power_certificate_cases']=len(pcases)
    # Scalar polar minimization for b=a, a diagnostic of the second-order cone law.
    cr=[]
    for n in (101,1001,10001):
        reps=100
        for a0 in (.2,.5,1.):
            vals=[]
            for _ in range(reps):
                g0=rng.normal();ag=np.abs(rng.normal(size=n));roota=math.sqrt(a0)
                def derivative(s): return s-g0-np.maximum(ag-s/roota,0).sum()/roota
                if derivative(0)>=0: t0=0.
                else: t0=brentq(derivative,0,max(0.,g0)+roota*ag.max()+1,xtol=1e-11)
                vals.append((g0-t0)**2+np.square(np.maximum(ag-t0/roota,0)).sum())
            arr=np.asarray(vals);center=a0*(2*math.log(n)-3*math.log(math.log(n)))
            cr.append(dict(n=n,a=a0,b=a0,replicates=reps,MC_delta=float(arr.mean()),MC_standard_error=float(arr.std(ddof=1)/math.sqrt(reps)),second_order_center=center,residual=float(arr.mean()-center)))
    write_csv(out/'cone_second_order_diagnostics.csv',cr);checks['cone_projection_optimizations']=900
    (out/'revision_checks.json').write_text(json.dumps(checks,indent=2))
    return checks

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'data')
    args=ap.parse_args();print(json.dumps(run(args.out),indent=2))
