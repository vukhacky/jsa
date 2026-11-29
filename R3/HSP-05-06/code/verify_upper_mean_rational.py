#!/usr/bin/env python3
"""Independent rational-polynomial replay; Python standard library only.
Rebuilds derivatives and sign polynomials from h_q, not from SymPy output.
Does not formalize the analytic Taylor argument.
"""
if not __debug__:
    raise RuntimeError("Verification must not run under Python -O/-OO")

from fractions import Fraction as F
from math import comb
from pathlib import Path
import json

def trim(p):
    p=list(map(F,p))
    while len(p)>1 and p[-1]==0:p.pop()
    return tuple(p)
def add(a,b):
    p=[F(0)]*max(len(a),len(b))
    for i,c in enumerate(a):p[i]+=c
    for i,c in enumerate(b):p[i]+=c
    return trim(p)
def neg(a):return tuple(-x for x in a)
def sub(a,b):return add(a,neg(b))
def mul(a,b):
    p=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):p[i+j]+=x*y
    return trim(p)
def sc(a,c):return trim([x*c for x in a])
def deriv(a):return trim([i*a[i] for i in range(1,len(a))] or [0])
def divmodp(a,b):
    if b==(F(0),):raise ZeroDivisionError
    a=list(a);q=[F(0)]*max(1,len(a)-len(b)+1)
    while len(a)>=len(b) and any(a):
        k=len(a)-len(b);c=a[-1]/b[-1];q[k]+=c
        for j,x in enumerate(b):a[k+j]-=c*x
        a=list(trim(a))
    return trim(q),trim(a)
def gcdp(a,b):
    while b!=(F(0),):a,b=b,divmodp(a,b)[1]
    return sc(a,1/a[-1])
def shift1(a):
    return trim([sum((a[k]*comb(k,j) for k in range(j,len(a))),F(0)) for j in range(len(a))])

class Rat:
    def __init__(self,n,d=(1,)):
        n=trim(n if isinstance(n,(list,tuple)) else (n,));d=trim(d)
        if d==(F(0),):raise ZeroDivisionError
        g=gcdp(n,d)
        n,r=divmodp(n,g);assert r==(F(0),)
        d,r=divmodp(d,g);assert r==(F(0),)
        self.n=sc(n,1/d[-1]);self.d=sc(d,1/d[-1])
    @staticmethod
    def cast(a):return a if isinstance(a,Rat) else Rat(a)
    def __add__(self,b):
        b=self.cast(b);return Rat(add(mul(self.n,b.d),mul(b.n,self.d)),mul(self.d,b.d))
    __radd__=__add__
    def __neg__(self):return Rat(neg(self.n),self.d)
    def __sub__(self,b):return self+-self.cast(b)
    def __rsub__(self,b):return self.cast(b)+-self
    def __mul__(self,b):
        b=self.cast(b);return Rat(mul(self.n,b.n),mul(self.d,b.d))
    __rmul__=__mul__
    def __truediv__(self,b):
        b=self.cast(b);return Rat(mul(self.n,b.d),mul(self.d,b.n))
    def __rtruediv__(self,b):return self.cast(b)/self
    def __pow__(self,n):
        if n<0:return (1/self)**(-n)
        p=Rat(1);b=self
        while n:
            if n&1:p=p*b
            b=b*b;n//=2
        return p
    def diff(self):return Rat(sub(mul(deriv(self.n),self.d),mul(self.n,deriv(self.d))),mul(self.d,self.d))
    def eq(self,b):
        b=self.cast(b);return self.n==b.n and self.d==b.d
    def poly(self):
        assert self.d==(F(1),),self.d
        return self.n

checks=[]
def ck(name,b):
    if not b:raise AssertionError(name)
    checks.append(name)
w=Rat((0,1))
g0=1/(w+1);g1=4/(w+1)**2-16/(w+1)**3+24/(w+1)**4
# Exact square-root coefficient recurrence in z.
rad=[Rat(1),-1/w,1/(2*w)+1/(4*w**4),-1/(4*w**4)]
rc=[Rat(1)]
for n in range(1,4):rc.append((rad[n]-sum((rc[i]*rc[n-i] for i in range(1,n)),Rat(0)))/2)
k1=rc[1]-1/(2*w**2);k2=rc[2]+1/(4*w**2);k3=rc[3]
ck('k1',k1.eq(-(w+1)/(2*w**2)))
ck('k2',k2.eq(1/(4*w)+1/(8*w**2)+1/(8*w**4)))
ck('k3',k3.eq((w*w-1)*(2*w-1)/(16*w**5)))

def dsf(f):return f+(w*w-1)*f.diff()/w
def d2(f):return (w*w-1)*f.diff().diff()/w**2+f.diff()/w**3
f1=(w+1)*g1+k1*g0;f2=k1*g1+k2*g0;f3=k2*g1+k3*g0
q=(w*w-1)*g1
A0=-F(1,2)+1/(2*w*w)+q
A1=F(1,4)-1/(4*w*w)+1/(2*w**3)-dsf(f1)
A2=d2(q)/2-dsf(f2)
ck('A0 factor',A0.eq((w-1)**4*(7*w+1)/(2*w*w*(w+1)**3)))
certs={}
for name,r,M in [('P1_third',d2(dsf(f1)),F(2)),('P2_third',d2(dsf(f2)),F(5)),('P3_first',dsf(f3),F(1,3)),('Q_fourth',d2(d2(q)),F(32))]:
    dc=shift1(r.d)
    ck(name+' denominator',all(x>=0 for x in dc) and dc[0]>0)
    signs={}
    for sign in (-1,1):
        a=shift1(add(sc(r.d,M),sc(r.n,sign)))
        ck(name+f' sign {sign}',all(x>=0 for x in a))
        signs[str(sign)]=list(map(str,a))
    certs[name]=signs
D=8*w**6*(w+1)**4
rows=[shift1((D*(100*A0+10*A1+A2-F(1,2))).poly()),
      shift1((D*(20*A0+A1)).poly()),shift1((D*A0).poly())]
ck('row0 tail',all(x>=0 for x in rows[0][3:]))
c,b,a=rows[0][:3]
ck('row0 positive quadratic',a>0 and 4*a*c>b*b)
ck('row0 square location',-b/(2*a)==F(19,104))
ck('row0 square reserve',c-b*b/(4*a)==F(55,13))
for i in (1,2):ck(f'row{i}',all(x>=0 for x in rows[i]))
alg=F(1,32)+(F(41,80)+F(16,25))/8+(F(12,5)+F(24,125)+F(16,3125))/16
ck('sqrt Taylor',F(5,128)**2<F(1,16)**2*F(9,10)**7)
ck('root error',alg+F(1,16)<F(1,2))
err=F(6,5)+F(1,8)+F(2,6)+F(1,3)+F(1,10)*(F(32,24)+F(5,6))
ck('error total',err==F(53,24))
ck('final positive margin',F(1,2)-err/10==F(67,240)>F(1,4))
record={'status':'PASS','checks_count':len(checks),'checks':checks,
        'independence':'Derivatives and polynomials independently regenerated using Fraction polynomial arithmetic. No SymPy data imported. Analytic reasoning is not formally verified.',
        'derivative_coefficients':certs,'comparison_rows':[[str(x) for x in a] for a in rows],
        'algebra_root_bound':str(alg),'remainder_bound':str(err)}
path=Path(__file__).resolve().parents[1]/'runs'/'UPPER_MEAN_RATIONAL.json'
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(record,indent=2),encoding='utf8')
print(f'PASS: {len(checks)} exact checks; standard library only')
print(path)
