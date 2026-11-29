#!/usr/bin/env python3
"""Exact rational interval certificate for a calibrated convex-kernel failure.

The source has two head coordinates and four parity blocks of length 10.
Only five count states are needed. The full-envelope comparison is also
certified with rational square-root and cube-root bounds. This verifier
uses no floating point
arithmetic for any mathematical decision.
"""
from fractions import Fraction as F
from math import isqrt, comb
from dataclasses import dataclass
import json
from pathlib import Path

@dataclass(frozen=True)
class I:
    lo:F
    hi:F
    @classmethod
    def exact(cls,x):return cls(F(x),F(x))
    def __add__(a,b):
        b=asI(b);return I(a.lo+b.lo,a.hi+b.hi)
    __radd__=__add__
    def __neg__(a):return I(-a.hi,-a.lo)
    def __sub__(a,b):return a+-asI(b)
    def __rsub__(a,b):return asI(b)+-a
    def __mul__(a,b):
        b=asI(b);v=(a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi)
        return I(min(v),max(v))
    __rmul__=__mul__
    def __truediv__(a,b):
        b=asI(b);assert b.lo*b.hi>0
        return a*I(1/b.hi,1/b.lo)
    def __rtruediv__(a,b):return asI(b)/a

def asI(x):return x if isinstance(x,I) else I.exact(x)
def sqrti(x,scale=10**35):
    x=F(x);assert x>=0
    a=isqrt(x.numerator*scale*scale//x.denominator)
    assert F(a*a,scale*scale)<=x<F((a+1)*(a+1),scale*scale)
    return I(F(a,scale),F(a+1,scale))
def cbrti(x,scale=10**35):
    x=F(x);assert x>0
    n=x.numerator*scale**3//x.denominator
    low=0;high=1<<((n.bit_length()+2)//3)
    while low+1<high:
        mid=(low+high)//2
        if mid**3<=n:low=mid
        else:high=mid
    a=low
    assert F(a**3,scale**3)<=x<F((a+1)**3,scale**3)
    return I(F(a,scale),F(a+1,scale))
def sqrt_interval(x):
    x=asI(x);assert x.lo>=0
    return I(sqrti(x.lo).lo,sqrti(x.hi).hi)
def logi(x,M=100):
    x=F(x);assert x>0
    t=(x-1)/(x+1);assert abs(t)<1
    value=sum((t**(2*j+1)/F(2*j+1) for j in range(M)),F(0))*2
    err=2*abs(t)**(2*M+1)/(F(2*M+1)*(1-t*t))
    return I(value-err,value+err)
ROOT3=sqrti(3)
def wi(x):
    x=F(x)
    if x<0:return -wi(-x)
    if x<=F(1,2):return x/sqrti(1-x*x)
    return 1/ROOT3+F(4,3)/ROOT3*logi(1/(2*(1-x)))
def kstar(a,b):return (a-b)*(wi(a)-wi(b))
def qi(a,b):
    d=a-b
    return d*d/sqrti(1-d*d/4)
def kmax(a,b):
    p=kstar(a,b);q=qi(a,b)
    return I(max(p.lo,q.lo),max(p.hi,q.hi))
def native(a,b):
    return (a-b)*(a/sqrti(1-a*a)-b/sqrti(1-b*b))
def full_envelope(a,b):
    if a==b:return I.exact(0)
    for sign in (1,-1):
        u=1-sign*a;v=1-sign*b;k=cbrti(v/u)
        condition=u*(1+k+k*k+k*k*k)
        if condition.hi<2:
            return u*(k-1)*(k-1)*(k+1)*(k+1)*(k+1)*sqrt_interval(1+k+k*k)/(2*k*sqrt_interval(k))
        assert condition.lo>2
    return native(a,b)
def decimal_enclosure(x,scale=10**12):
    lo=x.lo*scale;hi=x.hi*scale
    return {'lower_numerator':lo.numerator//lo.denominator,
            'upper_numerator':-((-hi.numerator)//hi.denominator),'denominator':scale}

r=F(3,4);L=10;s=r**L
b=[1-F(1,8)*(1-s)**k*(1+s)**(4-k) for k in range(5)]
u=[r*x for x in b]
assert all(F(1,2)<x<r for x in u)
h=(sqrti(1-r*r)+sum((comb(4,k)*sqrti(1-u[k]*u[k]) for k in range(5)),I.exact(0))/16)/2
pc=sum((comb(4,k)*(kmax(r,u[k])+kmax(r,-u[k])) for k in range(5)),I.exact(0))/64
pt=F(L,64)*sum((comb(4,k)*(4-k)*kmax(u[k],u[k+1]) for k in range(4)),I.exact(0))
p=pc+pt
gap=h*p+h*h-1
assert gap.hi < -F(1,1000)
assert gap.lo > F(-1035347136,10**12)
assert gap.hi < F(-1035347135,10**12)
pc_full=sum((comb(4,k)*(full_envelope(r,u[k])+full_envelope(r,-u[k])) for k in range(5)),I.exact(0))/64
pt_full=F(L,64)*sum((comb(4,k)*(4-k)*full_envelope(u[k],u[k+1]) for k in range(4)),I.exact(0))
gap_full=h*(pc_full+pt_full)+h*h-1
assert gap_full.lo>F(49,10000)
result={'r':'3/4','parity_blocks':4,'block_length':L,'source_dimension':42,
        'height':decimal_enclosure(h),'head_production':decimal_enclosure(pc),
        'selector_production':decimal_enclosure(pt),'gap':decimal_enclosure(gap),
        'certified_gap_upper_bound':'-1/1000',
        'full_envelope_gap':decimal_enclosure(gap_full),
        'certified_full_envelope_gap_lower_bound':'49/10000',
        'square_root_scale':10**35,'logarithm_terms':100,
        'scope':'Kmax=max(Kstar,Q), not the unrestricted convex envelope'}
Path(__file__).with_name('combined_failure_certificate.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
