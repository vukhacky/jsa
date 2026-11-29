#!/usr/bin/env python3
"""Independent dyadic interval verification, p-ODE coefficient generation."""
from fractions import Fraction as F
from math import isqrt, factorial
import json,time,sys
S=1<<896
class Ball:
 def __init__(self,lo,hi=None):
  self.lo=lo;self.hi=lo if hi is None else hi
  assert self.lo<=self.hi
 @staticmethod
 def of(v):
  if isinstance(v,Ball):return v
  v=F(v);a=v.numerator*S;b=v.denominator
  return Ball(a//b,-((-a)//b))
 def __add__(self,other):
  other=Ball.of(other);return Ball(self.lo+other.lo,self.hi+other.hi)
 __radd__=__add__
 def __neg__(self):return Ball(-self.hi,-self.lo)
 def __sub__(self,other):return self+-Ball.of(other)
 def __rsub__(self,other):return Ball.of(other)+-self
 def __mul__(self,other):
  other=Ball.of(other)
  p=[self.lo*other.lo,self.lo*other.hi,self.hi*other.lo,self.hi*other.hi]
  return Ball(min(p)//S,-((-max(p))//S))
 __rmul__=__mul__
 def __truediv__(self,other):
  other=Ball.of(other)
  assert other.lo>0
  p=[(a*S,b) for a in (self.lo,self.hi) for b in (other.lo,other.hi)]
  return Ball(min(a//b for a,b in p),max(-((-a)//b) for a,b in p))
 def sqrt(self):
  assert self.lo>=0
  l=isqrt(self.lo*S);u=isqrt(self.hi*S)
  return Ball(l,u+(u*u<self.hi*S))
 def absmax(self):return max(abs(self.lo),abs(self.hi))

def exp_interval(c,K=520):
 term=Ball.of(1);total=term
 for k in range(1,K+1):term=term*F(c,k);total+=term
 tail=term*F(c,K+1)/(1-F(c,K+2))
 return Ball(total.lo,total.hi+tail.hi)
def I_interval(j,c,K=240):
 term=Ball.of((c/2)**j/factorial(j));total=term
 for k in range(1,K+1):term=term*(c*c/(4*k*(j+k)));total+=term
 tail=term*(c*c/(4*(K+1)*(j+K+1)))/(1-c*c/(4*(K+2)*(j+K+2)))
 return Ball(total.lo,total.hi+tail.hi)

def row(c,degree=22):
 start=time.time();c=F(c);u=c+F(3,2);assert u.denominator==1
 cutoff=2*int(u)+62;order=degree+1
 ell=(u*u/(4*(cutoff+1))).__ceil__()
 bound=(u/2)**cutoff/factorial(cutoff)*3**ell
 assert 16*bound<F(1,10**40)
 assert u/(2*(cutoff+1))<F(1,4)
 vals=[I_interval(j,c) for j in range(cutoff+1)]
 decay=Ball.of(1)/exp_interval(c)
 sums=[[Ball.of(0) for _ in range(order+1)] for _ in range(2)]
 for j in range(cutoff):
  p=[decay*vals[j],decay*(vals[j+1]+(F(j,1)/c-1)*vals[j])]
  for n in range(order-1):
   a=(n+1)*(2*c*n+2*c*c+c)
   b=n*n+4*c*n+c-j*j
   pm=p[n-1] if n else Ball.of(0)
   p.append(-(a*p[n+1]+b*p[n]+(2*n-1)*pm)/(c*c*(n+1)*(n+2)))
  q=[p[0].sqrt()]
  for n in range(1,order+1):
   middle=sum((q[k]*q[n-k] for k in range(1,n)),Ball.of(0))
   q.append((p[n]-middle)/(2*q[0]))
  for n in range(order+1):sums[j%2][n]+=(1 if j==0 else 2)*q[n]
 f=[sum((sums[0][k]*sums[1][n-k] for k in range(n+1)),Ball.of(0)) for n in range(order+1)]
 g=[(1-2*n)*f[n]-2*c*(n+1)*f[n+1] for n in range(degree+1)]
 low=F(g[0].lo,S)-sum((F(g[n].absmax(),S*2**n) for n in range(1,degree+1)),F(0))
 rem=F(630)*(3*(degree+1)+c*(2*degree+5))/3**(degree+1)
 lb=low-rem-F(1,10**15)
 assert lb>F(1,40),(c,float(low),float(rem))
 rounded=F((low*10**9).__floor__(),10**9)
 assert rounded-rem-F(1,10**15)>F(1,40)
 return {'center':str(c),'cutoff':cutoff,'degree':degree,'lower_l1':str(F((low*10**9).__floor__(),10**9)),'remainder':str(rem),'G_lower':str(F((lb*10**9).__floor__(),10**9)),'seconds':time.time()-start}

Q=F

def uniform_checks():
    # 3 < pi < 13/4 implies the weighted reciprocal sum <14.
    assert Q(87,32)<Q(11,4)
    assert Q(11,4)**3<21<25
    assert 14*(1+Q(121,16))<120
    assert 30*21==630
    assert 55*5*(1+2*120)*Q(1,10**20)<Q(1,10**15)
    assert Q(1,40)/30==Q(1,1200)

CENTER_KEY='center'
DEGREE=22
ARITHMETIC='dyadic integer intervals / 2^896; differential-equation Taylor recurrence'
OUTPUT_NAME='DYADIC_CERTIFICATE.json'


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--center',type=str,default=None)
    parser.add_argument('--output',type=Path,default=None)
    args=parser.parse_args()
    if args.jobs<1: parser.error('--jobs must be positive')
    if not __debug__: raise RuntimeError('Run this verifier WITHOUT -O/-OO.')
    uniform_checks()
    if args.center is not None:
        print(json.dumps(row(Q(args.center)),indent=2));return
    start=time.time(); rows=[]
    centers=[Q(2*k+1,2) for k in range(3,120)]
    if args.jobs==1:
        for c in centers:
            r=row(c);rows.append(r);print(json.dumps(r),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures=[pool.submit(row,c) for c in centers]
            for future in as_completed(futures):
                r=future.result();rows.append(r);print(json.dumps(r),flush=True)
    rows.sort(key=lambda r:Q(r[CENTER_KEY]))
    assert len(rows)==117
    for c,r in zip(centers,rows):
        assert Q(r[CENTER_KEY])==c
        assert Q(r['lower_l1'])-Q(r['remainder'])-Q(1,10**15)>Q(1,40)
    result={'status':'PASS','domain':['3','120'],
            'inequality':'F(t)-2*t*Fprime(t)>1/40',
            'row_count':len(rows),'degree':DEGREE,'arithmetic':ARITHMETIC,
            'all_real_times':True,'order_tail_error':'<1/10^15',
            'minimum_row':min(rows,key=lambda r:Q(r['lower_l1'])-Q(r['remainder'])),
            'elapsed_seconds':time.time()-start,'rows':rows}
    path=args.output or Path(__file__).resolve().parents[1]/'runs'/OUTPUT_NAME
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+'\n')
    print('FINAL',json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)

if __name__=='__main__': main()
