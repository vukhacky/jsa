"""Independent state-by-state Decimal check. The paper's rational code certifies endpoints."""
from decimal import Decimal as D, getcontext
from itertools import product
import json
getcontext().prec=65
one=D(1);two=D(2);half=one/two
r=D(3)/4;s=r**10
def phi(a):return (1-a*a).sqrt()
def kw(a):
    if a<0:return -kw(-a)
    if a<=half:return a/phi(a)
    return (1+D(4)/3*(1/(2*(1-a))).ln())/D(3).sqrt()
def kmax(a,b):
    t=a-b
    return max(t*(kw(a)-kw(b)),t*t/(1-t*t/4).sqrt())
def hc(q):
    k=(q.ln()/3).exp()
    return (k-1)**2*(k+1)**3*(1+k+k*k).sqrt()/(2*k*k.sqrt())
def full(a,b):
    if a==b:return D(0)
    for sign in (1,-1):
        u=1-sign*a;v=1-sign*b
        k=((v/u).ln()/3).exp()
        if u*(1+k)*(1+k*k)<=2:return u*hc(v/u)
    return (a-b)*(a/phi(a)-b/phi(b))
def source(state):
    x,y,*bits=state
    b=one
    for v in bits:b*=1-s*v
    b=1-b/8
    return r*((1+b)*x+(1-b)*y)/2
states=list(product((-1,1),repeat=6));field={a:source(a) for a in states}
height=sum(map(phi,field.values()))/len(states)
res={}
for name,ker in [('Kmax',kmax),('unrestricted',full)]:
    energy=D(0)
    for point,a in field.items():
        for i in range(6):
            flipped=point[:i]+(-point[i],)+point[i+1:]
            energy+=(1 if i<2 else 10)*ker(a,field[flipped])
    energy/=4*len(states)
    res[name]=str(height*(energy+height)-1)
assert D(res['Kmax'])<-D('0.001') and D(res['unrestricted'])>D('0.0049')
print(json.dumps(res,indent=2))
