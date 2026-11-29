"""Fixed-design Monte Carlo check of the conditional Haar risk identity.

Each replicate draws the selected subspace directly and solves interpolation
in that subspace. Prediction losses are measured against the known teacher.
"""
from pathlib import Path
import argparse, json, platform, math
import numpy as np

def minimum_norm(design, response):
    return design.T @ np.linalg.solve(design @ design.T, response)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replicates',type=int,default=20000)
    parser.add_argument('--seed',type=int,default=14729)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'results'/'conditional_completion.json')
    args=parser.parse_args();rng=np.random.default_rng(args.seed)
    n,p,d,r,q=8,30,2,4,20
    P=p-d; a=1.0; delta=0.6
    lam=np.r_[np.ones(d), np.ones(P//2)*(1-delta)*a/P, np.ones(P//2)*(1+delta)*a/P]
    theta=np.zeros(p);theta[:d]=[.4,-.3]
    design=rng.normal(size=(n,p))*np.sqrt(lam)
    y=design@theta+rng.normal(size=n)
    fixed=minimum_norm(design,y)
    pilot=minimum_norm(design[:r],y[:r])
    E,unused=np.linalg.qr(design[:r].T,mode='complete')
    head,null=E[:,:r],E[:,r:]
    full_Q,unused=np.linalg.qr(design.T,mode='complete')
    J=np.dot(lam,(full_Q[:,n:]**2).sum(axis=1))
    loss=lambda t: np.dot(lam,(t-theta)**2)
    exact=loss(fixed)+(p-q)*J*np.dot(fixed-pilot,fixed-pilot)/((p-n)*(q-n-1))
    risks=np.empty(args.replicates)
    max_resid=0.
    for i in range(args.replicates):
        completion,unused=np.linalg.qr(rng.normal(size=(p-r,q-r)),mode='reduced')
        basis=np.column_stack((head,null@completion))
        fitted=basis@minimum_norm(design@basis,y)
        risks[i]=loss(fitted)
        max_resid=max(max_resid,np.max(np.abs(design@fitted-y)))
    mean=risks.mean();se=risks.std(ddof=1)/math.sqrt(len(risks))
    assert abs(mean-exact)<6*se
    assert max_resid<1e-9
    metric=np.diag(np.linspace(.6,2.2,p))
    Q,unused=np.linalg.qr(rng.normal(size=(p,p)))
    Mhalf=Q@metric@Q.T
    transported_design=design@Mhalf
    transported_theta=np.linalg.solve(Mhalf,theta)
    v=rng.normal(size=p); transported_v=np.linalg.solve(Mhalf,v)
    transported_cov=Mhalf@np.diag(lam)@Mhalf
    equiv_prediction=np.max(abs(design@v-transported_design@transported_v))
    diff=transported_v-transported_theta
    equiv_risk=abs(loss(v)-diff@transported_cov@diff)
    assert max(equiv_prediction,equiv_risk)<1e-10
    out=dict(seed=args.seed,replicates=args.replicates,n=n,p=p,d=d,r=r,q=q,delta=delta,
              full_risk=float(loss(fixed)),predicted_conditional_risk=float(exact),empirical_mean=float(mean),
              standard_error=float(se),standardized_difference=float((mean-exact)/se),
              max_interpolation_residual=float(max_resid),
              public_metric_max_prediction_error=float(equiv_prediction),public_metric_loss_error=float(equiv_risk),
              python=platform.python_version(),numpy=np.__version__)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
