#!/usr/bin/env python3
"""Regenerate displayed identities in the submitted manuscript using SymPy.
This supplements, and does not replace, the two independent upper-mean checkers.
"""
if not __debug__:
    raise RuntimeError('Do not run verification with -O/-OO')
from pathlib import Path
import json
import sympy as S
Q=S.Rational
checks=[]
def eq(name,x,y=0):
    assert S.cancel(x-y)==0, name
    checks.append(name)
def positive_coefficients(name,x,v):
    assert all(a>=0 for a in S.Poly(S.expand(x),v).all_coeffs()),name
    checks.append(name)
t,n,j,r,w,v,z,x=S.symbols('t n j r w v z x',positive=True)
b=t*(2*t-1)/4
a=r-b/r**2
B=-t/(2*r)+(t*t-t/4)/r**2-(20*t**4-12*t**3+t*t)/(16*r**4)
# Along fixed integer j, r'=t/r.
eq('adaptive Riccati residual',r*r-a*a-t*(S.diff(a,t)+S.diff(a,r)*t/r),B)
b0=r-t*t/(4*r*r)
B0=-t*t/(2*r)+t*t/(2*r*r)-9*t**4/(16*r**4)
eq('initial Riccati residual',r*r-b0*b0-t*(S.diff(b0,t)+S.diff(b0,r)*t/r),B0)
ell=S.sqrt(t*t+(j+1)**2)-1
rr=S.symbols('rr',positive=True)
contact=t*t+j*j-ell*ell-t*S.diff(ell,t)
# Substitute t^2=rr^2-(j+1)^2 into a rational expression after replacing its radical.
cs=contact.subs(S.sqrt(t*t+(j+1)**2),rr)
cs=S.cancel(cs).subs(t*t,rr*rr-(j+1)**2)
eq('lower Riccati contact',cs,(rr-j-1)**2/rr)
positive_coefficients('B negative polynomial', (284*t**3-132*t*t-21*t+4).subs(t,1+v),v)
positive_coefficients('B order derivative polynomial',(28*t**3+60*t*t-69*t+8).subs(t,1+v),v)
# Small-time square-root remainder, including corrected printed t^8 coefficient.
c=(n*n-3*n+6)/(1536*n**3*(n+1)*(n+2))
h3=1/(384*n*(n+1)*(n+2));p2=1/(8*n);p4=(n-1)/(128*n*n*(n+1))
eq('small t6 coefficient',h3-2*p2*p4,c)
h4=1/(6144*n*(n+1)*(n+2)*(n+3))
t8=(5*n**4-n**3+9*n*n+21*n-18)/(49152*n**4*(n+1)**2*(n+2)*(n+3))
eq('small t8 coefficient',h4-p4*p4,t8)
eq('small t8 shifted numerator',(5*n**4-n**3+9*n*n+21*n-18).subs(n,1+v),16+56*v+36*v*v+19*v**3+5*v**4)
# Exact Gaussian integration of the lower saddle polynomial.
P=(1-x*x*z/8)*(1+x**4*z/48-x**6*z*z/160)*(1+z/16-z*z/12-19*x*x*z*z/96)
mom=0
for (power,),coeff in S.Poly(S.expand(P),x).terms():
    assert power%2==0
    mom+=coeff*S.factorial(power)/S.factorial(power//2)
eq('saddle polynomial Gaussian moments',mom,1+z/16-37*z*z/24+805*z**3/768+299*z**4/96-1225*z**5/256)
# Reconstruct the four displayed upper-mean rational derivatives.
g0=1/(w+1);g1=4*((w-1)**2+2)/(w+1)**4
k1=-(w+1)/(2*w*w);k2=1/(4*w)+1/(8*w*w)+1/(8*w**4);k3=(w*w-1)*(2*w-1)/(16*w**5)
def dsf(f):return S.cancel(f+(w*w-1)*S.diff(f,w)/w)
def d2(f):return S.cancel((w*w-1)*S.diff(f,w,2)/w**2+S.diff(f,w)/w**3)
f1=(w+1)*g1+k1*g0;f2=k1*g1+k2*g0;f3=k2*g1+k3*g0
N1=41*w**8-300*w**7+542*w**6-112*w**5-215*w**4-44*w**3+40*w*w+32*w+8
N2=4*w**10-120*w**9+1068*w**8-3368*w**7+1580*w**6+3813*w**5-536*w**4-2298*w**3-572*w*w+221*w+64
N3=36*w**7-165*w**6+391*w**5-393*w**4+136*w**3+67*w*w-99*w-5
N4=24*w**7-280*w**6+880*w**5-720*w**4-315*w**3+217*w*w+175*w+35
eq('printed P1 third derivative',d2(dsf(f1)),3*N1/(w**8*(w+1)**4))
eq('printed P2 third derivative',d2(dsf(f2)),-3*N2/(8*w**10*(w+1)**4))
eq('printed P3 first derivative',dsf(f3),-N3/(16*w**7*(w+1)**3))
eq('printed Q fourth derivative',d2(d2((w*w-1)*g1)),-24*N4/(w**7*(w+1)**5))
# Fixed-order/diffusive expansions are intentionally not used in this proof.
p=Path(__file__).resolve().parents[1]/'runs'/'MANUSCRIPT_ALGEBRA.json'
p.write_text(json.dumps({'status':'PASS','checks_count':len(checks),'checks':checks,'sympy_version':S.__version__},indent=2))
print('PASS:',len(checks),'displayed-identity checks');print(p)
