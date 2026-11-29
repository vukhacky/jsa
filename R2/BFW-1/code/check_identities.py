"""Independent small-cube checks; not rigorous arithmetic certificates."""
import itertools
import numpy as np

def check(n, rho, f):
    x=np.array(list(itertools.product((-1.,1.),repeat=n)))
    N=len(x)
    flips=[np.arange(N) ^ (1 << (n-1-i)) for i in range(n)]
    ker=np.prod((1+rho*x[:,None,:]*x[None,:,:])/2,axis=2)
    u=ker@f
    v=ker@np.column_stack((f,f[:,None]*x))
    den=1-u*u
    if np.min(den)<=1e-10:
        return
    residual=v[:,1:]-rho*x*u[:,None]
    deriv=np.column_stack([x[:,i]*(u-u[flips[i]])/2 for i in range(n)])
    np.testing.assert_allclose(residual,(1-rho*rho)/rho*deriv,atol=1e-11)
    influences=np.array([np.mean((f-f[p])**2)/4 for p in flips])
    weighted=np.mean(residual**2/den[:,None],axis=0)
    bound=(1-rho*rho)*influences
    if np.any(weighted>bound+1e-10):
        raise AssertionError('Influence commutator bound violated.')
    Lv=sum((v[p]-v)/2 for p in flips)
    Lu=Lv[:,0]
    dG=(Lv.T/den)@v/N+(v.T/den)@Lv/N
    dG+=(v.T*(2*u*Lu/den**2))@v/N
    diss=np.zeros_like(dG)
    for sign in (-1.,1.):
        score=sign*v/(1+sign*u[:,None])
        for flip in flips:
            ds=score-score[flip]
            weight=2+sign*(u+u[flip])
            diss+=(ds.T*weight)@ds/(8*N)
    np.testing.assert_allclose(-dG,diss,rtol=1e-9,atol=1e-10)

def main():
    for bits in itertools.product((-1.,1.),repeat=8):
        f=np.asarray(bits)
        if abs(f.mean())==1:
            continue
        for rho in (.2,.6,.9):
            check(3,rho,f)
    rng=np.random.default_rng(20261107)
    for _ in range(100):
        f=rng.choice((-1.,1.),size=16)
        for rho in (.2,.6,.9):
            check(4,rho,f)
    print('PASS: all 254 nonconstant 3-cube functions and 100 seeded 4-cube sources.')
    print('Checked commutator identity, influence bound, and Fisher dissipation identity.')

if __name__=='__main__':
    main()
