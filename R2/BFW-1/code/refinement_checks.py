"""Reproducible diagnostics for the Fisher-noise refinement.

The results are floating-point checks, not proofs or interval certificates.
No simulation purports to sample an exponentially large data set.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv, json, math
import numpy as np
from scipy.special import gammaln, logsumexp, ndtr
from label_noise_geometry import posterior_table, phase_constants, rate_K

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
DATA.mkdir(exist_ok=True)

def conditional_features(n: int, rho: float):
    """Return positive-shell posterior and v_i/u for both coordinate signs."""
    tab=posterior_table(n,rho)
    p=(1+rho)/2
    plus=[]
    for N in range(n+1):
        j=np.arange(N+1)
        plus.append(gammaln(N+1)-gammaln(j+1)-gammaln(N-j+1)+j*math.log(p)+(N-j)*math.log1p(-p))
    minus=[x[::-1] for x in plus]
    def atom(a,b,index):
        j=np.arange(max(0,index-len(b)+1),min(len(a)-1,index)+1)
        return math.exp(float(logsumexp(a[j]+b[index-j]))) if len(j) else 0.
    pp=[];pm=[]
    r=np.exp(tab.log_r)
    for k in tab.k:
        ell=n-int(k);h=(n-1)//2
        pp.append(atom(plus[k-1],minus[ell],h))
        pm.append(atom(plus[k],minus[ell-1],h) if ell else 0.)
    wp=rho+(1-rho*rho)*np.asarray(pp)/r
    wm=-rho+(1-rho*rho)*np.asarray(pm)/r
    # wm is not a feature on the unanimous shell; absent coordinates are omitted.
    return tab,wp,wm

def check_ratio_and_moments():
    from itertools import product
    ratio_cases=0;worst=0.;moment_cases=0;err=0.
    for n in (3,5,7,11,21,51):
        for rho in (.1,.25,.4,.7,.9,.98):
            tab,wp,wm=conditional_features(n,rho)
            val=max(float(np.max(np.abs(wp))),float(np.max(np.abs(wm[tab.k<n]))))
            worst=max(worst,rho*val)
            assert rho*val<=1+2e-9,(n,rho,val)
            # Equality occurs on positive coordinates of the minimum positive shell.
            np.testing.assert_allclose(wp[0],1/rho,rtol=2e-9,atol=1e-10)
            ratio_cases+=1
    for n in (3,5,7,9):
        X=np.array(list(product((-1.,1.),repeat=n)))
        F=np.sign(X.sum(axis=1));S=X.sum(axis=1)
        U1=S/math.sqrt(n)
        U3=(S**3-(3*n-2)*S)/(6*math.sqrt(math.comb(n,3)))
        alpha=math.exp(gammaln(n)-2*gammaln((n+1)/2)-(n-1)*math.log(2))
        A1=math.sqrt(n)*alpha; A3=-math.sqrt(math.comb(n,3))*alpha/(n-2)
        np.testing.assert_allclose([np.mean(F*U1),np.mean(F*U3)],[A1,A3],rtol=1e-12)
        np.testing.assert_allclose([np.mean(U1**2),np.mean(U3**2)],[1,1],rtol=1e-12)
        for rho in (.2,.6,.9):
            K=np.prod((1+rho*X[:,None,:]*X[None,:,:])/2,axis=2)
            u=K@F
            for eps in (0.,.02,.2):
                b1=np.mean((1-2*eps)*u*U1);b3=np.mean((1-2*eps)*u*U3)
                recovered=(A1/A3)*(b3/b1)
                err=max(err,abs(recovered-rho*rho));moment_cases+=1
                assert abs(recovered-rho*rho)<2e-12
    return {'ratio_bound_cases':ratio_cases,'max_rho_abs_vi_over_u':worst,
            'moment_ratio_cases':moment_cases,'max_moment_ratio_error':err}

def saddle_constants(rho):
    if rho*rho<=.5:raise ValueError('The supercritical theorem requires rho>1/sqrt(2).')
    co=phase_constants(rho); s=co['s_star']; rr=rho*rho
    var=(3*rr-1)*(1-rr)/(2*rr-1)
    tau=math.atanh(s)*math.sqrt(var)
    w=s/rho; lam=-math.atanh(w);eta=math.atanh(rho)
    V=(1+s)/2*(1-math.tanh(lam+eta)**2)+(1-s)/2*(1-math.tanh(lam-eta)**2)
    cq=2*math.exp(lam)/((1-math.exp(2*lam))*math.sqrt(2*math.pi*V))
    cj=math.sqrt(var/(1-s*s))/(2*cq)
    return {**co,'saddle_variance':var,'tau':tau,'q_prefactor':cq,'J_prefactor':cj}

def phase_diagnostics():
    rows=[];pref=[]
    for rho in (.8,.9):
        co=saddle_constants(rho)
        for n in (101,401,1601):
            tab=posterior_table(n,rho)
            logI=tab.log_fisher();logJ=logI-math.log(4)
            logq=tab.log_q;log1q=tab.log_one_minus_q
            logWin=2*tab.log_r-math.log(4)-logq-log1q-logJ
            nu=np.exp(tab.log_pi+logWin);nu/=nu.sum()
            std=(tab.s-co['s_star'])*math.sqrt(n/co['saddle_variance'])
            targetcdf=ndtr(std)
            cdf=np.cumsum(nu)
            # Lattice cdf discrepancy against a continuous normal.
            dkol=max(np.max(np.abs(cdf-targetcdf)),np.max(np.abs(cdf-nu-targetcdf)))
            pref.append({'rho':rho,'n':n,
                         'J_over_saddle_prefactor':math.exp(logJ-n*co['Gamma']-.5*math.log(n)-math.log(co['J_prefactor'])),
                         'saddle_mean':float(nu@std),'saddle_variance_observed':float(nu@std**2-(nu@std)**2),
                         'saddle_Kolmogorov':float(dkol)})
            logApos=tab.log_r-logq;logAneg=tab.log_r-log1q
            piPos=nu*np.exp(log1q);piNeg=nu*np.exp(logq)
            for c in (-1.,0.,1.):
                login=n*co['I_star']+c*math.sqrt(n)
                loglab=n*co['beta_LAN']+c*math.sqrt(n)
                in_mass=float(nu[logWin<=login].sum())
                lab_mass=float(piPos[2*logApos-logI<=loglab].sum()+piNeg[2*logAneg-logI<=loglab].sum())
                logeps=-.5*(loglab+logI)
                # m H^2 at a nominal Fisher local alternative h=1.
                mH=math.exp(loglab+tab.log_hellinger2(logeps))
                rows.append({'rho':rho,'n':n,'c':c,'input_truncated_mass':in_mass,
                             'input_profile':float(ndtr(c/co['tau'])),
                             'score_truncated_mass':lab_mass,
                             'score_profile':float(ndtr(c/(2*co['tau']))),
                             'four_m_Hellinger_squared':4*mH})
            print('saddle/profile',rho,n,flush=True)
    for name,rr in [('critical_profiles.csv',rows),('saddle_checks.csv',pref)]:
        with (DATA/name).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rr[0]));wr.writeheader();wr.writerows(rr)
    return pref,rows

def sample_importance_rows(tab,wp,wm,m,rng):
    n=tab.n;logJ=tab.log_fisher()-math.log(4)
    lognu=tab.log_pi+2*tab.log_r-math.log(4)-tab.log_q-tab.log_one_minus_q-logJ
    prob=np.exp(lognu-logsumexp(lognu))
    shell=rng.choice(len(prob),size=m,p=prob)
    signs=rng.choice((-1.,1.),size=m)
    X=np.ones((m,n+1))
    for j,ind in enumerate(shell):
        k=int(tab.k[ind]); mask=rng.choice(n,size=k,replace=False)
        X[j,1:]=wm[ind];X[j,mask+1]=wp[ind]
        X[j,1:]*=signs[j]
    return X,prob

def sketch_diagnostics():
    rng=np.random.default_rng(91261597);rows=[]
    for n in (21,101):
        rho=.9;tab,wp,wm=conditional_features(n,rho)
        _,p=sample_importance_rows(tab,wp,wm,1,rng)
        k=tab.k; ell=n-k
        diag=float(p@((k*wp*wp+ell*wm*wm)/n))
        off=float(p@(((k*wp+ell*wm)**2-(k*wp*wp+ell*wm*wm))/(n*(n-1))))
        Sigma=np.zeros((n+1,n+1));Sigma[0,0]=1
        Sigma[1:,1:]=off
        np.fill_diagonal(Sigma[1:,1:],diag)
        H=[np.r_[-1.,np.zeros(n)]]
        for i in range(n):
            for sgn in (-1.,1.):
                h=np.zeros(n+1);h[0]=-1;h[i+1]=sgn;H.append(h)
        for _ in range(500):
            h=rng.normal(size=n);h/=np.abs(h).sum();h*=rng.uniform(.2,1.)
            H.append(np.r_[-1.,h])
        H=np.array(H);pop=np.einsum('bi,ij,bj->b',H,Sigma,H)
        for m in (64,256,1024):
            for rep in range(6):
                X,_=sample_importance_rows(tab,wp,wm,m,rng)
                S=X.T@X/m;Diff=S-Sigma
                vals=np.einsum('bi,ij,bj->b',H,S,H)/pop
                rows.append({'n':n,'rho':rho,'m':m,'rep':rep,
                             'minimum_tested_ratio':float(vals.min()),'maximum_tested_ratio':float(vals.max()),
                             'uniform_entrywise_error_certificate':4*float(np.abs(Diff).max())})
    with (DATA/'sketch_diagnostics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return {'sketch_runs':len(rows),'warning':'Tested directions are not a proof of a uniform bound. The entrywise certificate is a deterministic sufficient bound.'}

if __name__=='__main__':
    out=check_ratio_and_moments();print(out,flush=True)
    pref,phase=phase_diagnostics()
    out.update(sketch_diagnostics())
    out['constants']=[saddle_constants(r) for r in (.8,.9)]
    out['saddle_rows']=len(pref);out['critical_profile_rows']=len(phase)
    (DATA/'checks.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
