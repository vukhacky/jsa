"""Deterministic star calculation for the sharpness example.

Integrate by midpoint quadrature over the uniform quantile of the random
edge perturbation. This calculation independently obtains each acquisition
from the eigendecomposition of its 3-by-3 weighted graph Laplacian.
"""
from pathlib import Path
import csv
import numpy as np

def scores(a, b, beta=1.2, ridge=.01, stabilizer=.001):
    A=np.zeros((len(a),3,3))
    A[:,0,0]=a+b;A[:,1,1]=a;A[:,2,2]=b
    A[:,0,1]=A[:,1,0]=-a;A[:,0,2]=A[:,2,0]=-b
    values,vectors=np.linalg.eigh(A)
    K=(vectors*np.exp(-beta*values)[:,None,:])@vectors.transpose(0,2,1)
    novelty=K.diagonal(axis1=1,axis2=2)[:,1:]-K[:,1:,0]**2/(K[:,0,0,None]+ridge)
    return 1/(novelty+stabilizer)

def main():
    out=Path(__file__).resolve().parents[1]/'results'/'sharp_star_quadrature.csv'
    out.parent.mkdir(parents=True,exist_ok=True)
    n=65536;d0=.04;moment=2.
    with out.open('w',newline='') as fd:
        keys=['alpha','moment','gate_probability','u','observed_gap','oracle_margin_min_ratio',
              'oracle_margin_max_ratio','score_error_moment_root','score_error_essential_max_grid']
        writer=csv.DictWriter(fd,fieldnames=keys);writer.writeheader()
        for alpha in (.5,1.,2.):
            D=d0*((np.arange(n)+.5)/n)**(1/alpha)
            oracle=scores(1-D,1+D); near=scores(1+2*D,1+D)
            margin=oracle[:,1]-oracle[:,0]; H=2*abs(near-oracle).max(axis=1)
            assert np.all(margin>0) and np.all(near[:,1]<near[:,0])
            assert np.all(H+1e-12>=margin)
            for mass in (.5,.25,.125,.0625):
                u=d0*mass**(1/alpha);hit=D<=u
                assert hit.mean()==mass
                err=H*hit
                writer.writerow(dict(alpha=alpha,moment=moment,gate_probability=mass,
                                     u=u,observed_gap=hit.mean(),oracle_margin_min_ratio=min(margin/D),
                                     oracle_margin_max_ratio=max(margin/D),score_error_moment_root=np.mean(err**moment)**(1/moment),
                                     score_error_essential_max_grid=max(err)))
if __name__=='__main__':main()
