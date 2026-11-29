"""Independently check the paired-tilt inequality by direct selected-space QR.

Instances include a completely unobserved design, a fully observed pilot,
a full selected space, a nearly minimal selected space and intermediate
budgets. The three constrained estimates are calculated without V_G.
"""
import argparse
import json
from pathlib import Path
import numpy as np

def mnorm(design, y):
    return np.linalg.lstsq(design,y,rcond=None)[0]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=20693)
    parser.add_argument('--pairs',type=int,default=256)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'results'/'tilt_checks.json')
    cfg=parser.parse_args()
    n,p=6,19
    lam=np.r_[1.,1.,np.linspace(.005,.12,p-2)]
    rng=np.random.default_rng(cfg.seed)
    result=[]
    for r,q in [(0,10),(2,8),(4,12),(6,6),(3,19)]:
        margins=[];resids=[];symmetry=[]
        for unused in range(cfg.pairs):
            X=rng.normal(size=(n,p))*np.sqrt(lam)
            beta=np.r_[.2,-.5,np.zeros(p-2)]
            y=X@beta+rng.normal(size=n)
            base=mnorm(X,y)
            erow=np.linalg.qr(X[:r].T,mode='complete')[0] if r else np.eye(p)
            E=erow[:,:r];N=erow[:,r:]
            rotation=np.linalg.qr(rng.normal(size=(p-r,p-r)),mode='complete')[0]
            G=N@rotation[:,:q-r];H=N@rotation[:,q-r:]
            T=H@rng.normal(size=(p-q,r))*.2
            fit=[]
            for direction in (0.,1.,-1.):
                S=np.linalg.qr(np.column_stack((E+direction*T,G)),mode='reduced')[0]
                z=S@mnorm(X@S,y);fit.append(z)
                resids.append(float(np.max(abs(X@z-y))))
            zero,plus,minus=fit
            pair=.5*(np.inner(plus-base,plus-base)+np.inner(minus-base,minus-base))
            ref=np.inner(zero-base,zero-base)
            margins.append(float(pair-ref))
            symmetry.append(float(np.max(abs(.5*(plus+minus)-zero))))
            scale=max(1.,pair,ref)
            assert pair-ref >= -1e-10*scale
            assert symmetry[-1]<1e-8*max(1.,np.linalg.norm(zero))
        result.append(dict(r=r,q=q,pairs=cfg.pairs,smallest_squared_norm_excess=min(margins),
                           median_squared_norm_excess=float(np.median(margins)),
                           maximum_absolute_fit_residual=max(resids),maximum_paired_mean_discrepancy=max(symmetry)))
    cfg.out.parent.mkdir(parents=True,exist_ok=True)
    cfg.out.write_text(json.dumps(dict(seed=cfg.seed,n=n,p=p,total_pairs=cfg.pairs*len(result),
                                       numpy=np.__version__,budgets=result),indent=2)+'\n')
if __name__=='__main__':main()
