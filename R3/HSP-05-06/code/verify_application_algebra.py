#!/usr/bin/env python3
"""Exact algebra checks for the statistical corollaries (SymPy).

These check identities used in the proofs, not the general inequalities by
sampling. The monotonicity and stochastic-order implications are proved in
the manuscript. No numerical Bessel evaluation or statistical experiment is
used as proof.
"""
from pathlib import Path
import json
import sympy as S
if not __debug__:
    raise RuntimeError('Do not disable assertions (-O/-OO)')
checks = []
def eq(name, lhs, rhs=0):
    if S.simplify(S.together(lhs-rhs)) != 0:
        raise ArithmeticError(name)
    checks.append(name)
E,O,h,v,F,s,t = S.symbols('E O h v F s t', positive=True)
d=(E-O)/(E+O)
eq('parity correction S^2(1-d^2)=4EO',(E+O)**2*(1-d*d),4*E*O)
eq('Gaussian-normalized corrected Renyi power',(E+O)**4*(1-d*d)**2/(8*S.pi),2*(E*O)**2/S.pi)
eq('mesh normalization',2*h*F/S.sqrt(2*S.pi*v),F/S.sqrt(S.pi*(v/h**2)/2))
rs,rt,rst=S.symbols('r_s r_t r_st', real=True)
eq('subadditivity identity',s*rs+t*rt-(s+t)*rst,s*(rs-rst)+t*(rt-rst))
p1,p2=S.symbols('p1 p2', real=True); ps=[p1,p2,1-p1-p2]
us=S.symbols('u0:3', real=True); zs=S.symbols('z0:3', real=True)
f=S.symbols('f0:3', real=True)
Eu=sum(p*x for p,x in zip(ps,us)); Ez=sum(p*x for p,x in zip(ps,zs))
Ef=sum(p*x for p,x in zip(ps,f))
Vu=sum(p*(x-Eu)**2 for p,x in zip(ps,us))
pair=sum(ps[k]*ps[l]*(us[l]-us[k])**2 for k in range(3) for l in range(k+1,3))
eq('variance as weighted pairwise squared differences (three symbolic bins)',Vu,pair)
cov=sum(ps[k]*(f[k]-Ef)*(zs[k]-Ez) for k in range(3))
paircov=sum(ps[k]*ps[l]*(f[l]-f[k])*(zs[l]-zs[k]) for k in range(3) for l in range(k+1,3))
eq('covariance as pairwise product identity',cov,paircov)
q,aa,bb,tau=S.symbols('q aa bb tau', positive=True)
eq('binary-bin variance',q*(aa-(q*aa+(1-q)*bb))**2+(1-q)*(bb-(q*aa+(1-q)*bb))**2,q*(1-q)*(aa-bb)**2)
alpha,A=S.symbols('alpha A',positive=True)
for n in range(2,11):
    geometric=A*(alpha-A)*sum(alpha**(n-2-k)*A**k for k in range(n-1))
    eq(f'likelihood-affinity power factorization n={n}',alpha**(n-1)*A-A**n,geometric)
# Sign conditional on a fixed positive magnitude is independent of the scale.
ratio=S.symbols('ratio',positive=True); r=S.symbols('r',integer=True,positive=True)
eq('conditional sign probability',ratio**(r/2)/(ratio**(r/2)+ratio**(-r/2)),ratio**r/(1+ratio**r))
# A common-scale score can always be projected onto fixed bins.
beta=S.symbols('beta', real=True); ms=S.symbols('m0:3', real=True)
Em=sum(p*m for p,m in zip(ps,ms))
centered_score=[(m-Em)/tau for m in ms]
eq('Fisher information from centered projected score',sum(p*x*x for p,x in zip(ps,centered_score)),sum(ps[k]*ps[l]*(ms[l]-ms[k])**2 for k in range(3) for l in range(k+1,3))/tau**2)
report={
 'status':'PASS','checks_count':len(checks),'checks':checks,
 'sympy_version':S.__version__,
 'scope':'Exact identities used by the new corollaries; no claim of formalizing their analytic or statistical proofs.'
}
out=Path(__file__).resolve().parents[1]/'runs'/'APPLICATION_ALGEBRA.json'
out.write_text(json.dumps(report,indent=2))
print('PASS:',len(checks),'application-algebra checks')
print(out)
