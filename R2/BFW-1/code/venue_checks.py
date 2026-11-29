"""Reproducible diagnostics for the venue-oriented revisions.

Floating-point checks do not replace the analytical proofs. This script tests
finite-dimensional consequences of the new propositions; it does not simulate
an exponentially large sample. Run: python venue_checks.py --output DIR.
"""
from __future__ import annotations
import argparse, json, math, csv, platform
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import nnls
from scipy.stats import binom

SEED=20261110

def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows: return
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)

def qp_cone(G: np.ndarray, ell: np.ndarray) -> np.ndarray:
    """Solve the positive-definite quadratic problem via nonnegative generators."""
    d=G.shape[0]-1
    B=np.vstack([-np.ones(2*d),np.hstack([np.eye(d),-np.eye(d)])])
    L=np.linalg.cholesky(G)
    coeff,_=nnls(L.T@B,np.linalg.solve(L,ell),maxiter=10000)
    h=B@coeff
    if h[0]+np.abs(h[1:]).sum()>1e-8: raise AssertionError('infeasible result')
    return h

def run(out: Path) -> None:
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    result={'seed':SEED,'python':platform.python_version(),'numpy':np.__version__,
            'scipy':scipy.__version__,'interpretation':'floating-point diagnostics, not proof certificates'}
    # Quadratic-inference guarantee: one empirical form, many linear scores.
    rows=[]
    for d in (3,7,15):
        support=rng.choice([-1.,1.],size=(300,d))
        support=np.vstack([support,-support])
        R=np.column_stack([np.ones(len(support)),support])
        G=R.T@R/len(R)
        sample=R[rng.integers(len(R),size=6000)]
        H=sample.T@sample/len(sample)
        eta=4*np.max(np.abs(H-G))
        assert eta<1
        for k in range(20):
            ell=rng.normal(size=d+1);ell[0]-=2
            a=qp_cone(G,ell);b=qp_cone(H,ell)
            va=float(.5*a@G@a);vb=float(.5*b@H@b)
            err=float((b-a)@G@(b-a));bound=eta*(1+(1-eta)**-2)*float(a@G@a)
            tol=1e-7*(1+bound+va+vb)
            assert vb>=va/(1+eta)-tol and vb<=va/(1-eta)+tol
            assert err<=bound+tol
            rows.append(dict(d=d,score_id=k,eta=eta,true_gain=va,sketch_gain=vb,
                             squared_error=err,error_bound=bound))
    save_csv(out/'quadratic_decisions.csv',rows)
    result['quadratic_decisions']=len(rows)
    # Feature perturbations: exact population inequalities plus a deterministic
    # maximum-entry certificate for the realized sampling error.
    rows=[]
    for d in (3,7,15,31):
        for rep in range(10):
            W=rng.uniform(-1,1,size=(1000,d));W=np.vstack([W,-W])
            R=np.column_stack([np.ones(len(W)),W]);G=R.T@R/len(R)
            E=rng.normal(scale=.05,size=W.shape)
            Rt=np.column_stack([np.ones(len(W)),np.clip(W+E,-1.2,1.2)])
            eps=float(np.sqrt(np.mean((Rt[:,1:]-W)**2,axis=0)).max())
            St=Rt.T@Rt/len(R)
            Q=rng.uniform(.5,1.5,len(R));Q/=Q.sum()
            w=1/(len(R)*Q);K=float(w.max())
            ids=rng.choice(len(R),size=6000,p=Q)
            H=(Rt[ids].T*w[ids])@Rt[ids]/len(ids)
            eta=float(4*np.max(np.abs(H-St)))
            x=rng.normal(size=(1000,d));rad=np.abs(x).sum(axis=1)*rng.uniform(1,2,size=1000)
            h=np.column_stack([-rad,x]);den=np.einsum('bi,ij,bj->b',h,G,h)
            ratio=np.einsum('bi,ij,bj->b',h,H,h)/den
            low=(1-eps)**2-eta;high=(1+eps)**2+eta
            assert ratio.min()>=low-1e-10 and ratio.max()<=high+1e-10
            rows.append(dict(d=d,rep=rep,feature_L2_error=eps,proposal_ratio_bound=K,
                             gram_certificate=eta,tested_min=float(ratio.min()),tested_max=float(ratio.max()),
                             theorem_lower=low,theorem_upper=high))
    save_csv(out/'feature_stability.csv',rows);result['feature_cases']=len(rows)
    # Finite partition Hellinger/SNR relation and calibration-bias cancellation.
    for _ in range(10000):
        k=int(rng.integers(1,100));pi=rng.dirichlet(np.ones(k))
        q=np.exp(rng.uniform(np.log(1e-12),np.log(.49),k))
        eps=float(np.exp(rng.uniform(np.log(1e-12),np.log(.25))))
        d=eps*(1-2*q);p=q+d
        hh=d*d*((np.sqrt(q)+np.sqrt(p))**-2+(np.sqrt(1-q)+np.sqrt(1-p))**-2)
        signal=pi*d*d/p
        assert float(pi@hh)<=2*k*signal.max()*(1+1e-12)
    result['hellinger_cell_cases']=10000
    # Exact binomial tail checks for instances meeting the finite-sample power condition.
    rows=[]
    for q in (1e-6,1e-3,.02,.2):
        for eps in (.01,.05,.2):
            d=eps*(1-2*q);p=q+d;x=2.
            N=int(math.ceil(300*x*p/(d*d)))
            qbar=min(.5,q+d/4)
            threshold=N*qbar+math.sqrt(2*N*qbar*x)+2*x/3
            log_miss=float(binom.logcdf(math.floor(threshold),N,p))
            bound_log=-N*d*d/(32*p)
            assert log_miss<=bound_log+1e-8
            rows.append(dict(q=q,epsilon=eps,N=N,log_miss=log_miss,conservative_log_bound=bound_log))
    save_csv(out/'calibration_transfer_tails.csv',rows);result['binomial_tail_cases']=len(rows)
    (out/'venue_checks.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
