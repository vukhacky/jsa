#!/usr/bin/env python3
"""Exact Taylor certificate on [3,120].

Analytic contract: Appendix on the compact certificate in the accompanying manuscript. Uses a positive-series interval construction with the stated cutoff, disk bound,
series lengths, degree, and all 117 time cells checked afresh.
No Bessel numerical library, floating point decisions, or external dependency.
All intervals are outward-rounded integer multiples of 10**(-220).
"""
from fractions import Fraction as Q
from math import factorial, comb, isqrt
import json

S = 10**220


class IV:
    def __init__(self, lo, hi=None):
        self.lo, self.hi = lo, lo if hi is None else hi
        assert self.lo <= self.hi

    @staticmethod
    def of(x):
        if isinstance(x, IV):
            return x
        x = Q(x)
        return IV(x.numerator*S//x.denominator,
                  -((-x.numerator*S)//x.denominator))

    def __add__(a, b):
        b = IV.of(b)
        return IV(a.lo+b.lo, a.hi+b.hi)

    __radd__ = __add__

    def __neg__(a):
        return IV(-a.hi, -a.lo)

    def __sub__(a, b):
        return a + (-IV.of(b))

    def __rsub__(a, b):
        return IV.of(b) + (-a)

    def __mul__(a, b):
        b = IV.of(b)
        vals = [a.lo*b.lo, a.lo*b.hi, a.hi*b.lo, a.hi*b.hi]
        return IV(min(vals)//S, -((-max(vals))//S))

    __rmul__ = __mul__

    def __truediv__(a, b):
        b = IV.of(b)
        assert b.lo > 0 or b.hi < 0
        if b.hi < 0:
            return (-a)/(-b)
        reciprocal = IV(S*S//b.hi, -((-S*S)//b.lo))
        return a*reciprocal

    def sqrt(a):
        assert a.lo >= 0
        return IV(isqrt(a.lo*S), isqrt(a.hi*S)+1)

    def abs_upper(a):
        return Q(max(abs(a.lo), abs(a.hi)), S)


def positive_exp_interval(x, terms=120):
    x = Q(x)
    term = Q(1)
    total = term
    for k in range(1, terms+1):
        term *= x/k
        total += term
    nxt = term*x/(terms+1)
    ratio = x/(terms+2)
    assert 0 <= ratio < 1
    upper = total+nxt/(1-ratio)
    return IV(IV.of(total).lo, IV.of(upper).hi)


def bessel_interval(j, c, terms=64):
    term = (c/2)**j/factorial(j)
    total = term
    for k in range(1, terms+1):
        term *= c*c/(4*k*(j+k))
        total += term
    nxt = term*c*c/(4*(terms+1)*(j+terms+1))
    ratio = c*c/(4*(terms+2)*(j+terms+2))
    assert 0 <= ratio < 1
    upper = total+nxt/(1-ratio)
    return IV(IV.of(total).lo, IV.of(upper).hi)


def convolution(a, b, degree):
    return [sum((a[k]*b[n-k] for k in range(n+1)), IV.of(0))
            for n in range(degree+1)]



from math import ceil
import time
def row(c,degree=20):
    start=time.time(); c=Q(c); u=c+Q(3,2)
    N=2*ceil(u)+60
    # All terms below are exact rational inequalities.
    ell=ceil(u*u/(4*(N+1)))
    B=(u/2)**N/factorial(N)*3**ell
    assert u/(2*(N+1)) < Q(1,4)
    assert 16*B < Q(1,10**40)
    order=degree+1
    vals=[bessel_interval(j,c,terms=200) for j in range(N+order)]
    decay=IV.of(1)/positive_exp_interval(c,terms=500)
    ev=[IV.of(0) for _ in range(order+1)]
    od=[IV.of(0) for _ in range(order+1)]
    weights=[[Q(comb(n,k),2**n*factorial(n)) for k in range(n+1)] for n in range(order+1)]
    ew=[Q((-1)**k,factorial(k)) for k in range(order+1)]
    for j in range(N):
        it=[sum((weights[n][k]*vals[abs(j-n+2*k)] for k in range(n+1)),IV.of(0)) for n in range(order+1)]
        pt=[decay*sum((ew[k]*it[n-k] for k in range(n+1)),IV.of(0)) for n in range(order+1)]
        qt=[pt[0].sqrt()]
        for n in range(1,order+1):
            cross=sum((qt[k]*qt[n-k] for k in range(1,n)),IV.of(0))
            qt.append((pt[n]-cross)/(2*qt[0]))
        dest=od if j%2 else ev
        mult=1 if j==0 else 2
        for n in range(order+1): dest[n]=dest[n]+mult*qt[n]
    ft=convolution(ev,od,order)
    gt=[(1-2*n)*ft[n]-2*c*(n+1)*ft[n+1] for n in range(degree+1)]
    low=Q(gt[0].lo,S)-sum((gt[n].abs_upper()/2**n for n in range(1,degree+1)),Q(0))
    rem=Q(630)*(3*(degree+1)+c*(2*degree+5))/3**(degree+1)
    tail=Q(1,10**15)
    assert low-rem-tail>Q(1,40),(c,float(low),float(rem))
    rounded=Q((low*10**9).__floor__(),10**9)
    assert rounded-rem-tail>Q(1,40)
    return dict(c=str(c),cutoff=N,lower_l1=str(Q((low*10**9).__floor__(),10**9)),remainder=str(rem),G_lower=str(Q(((low-rem-tail)*10**9).__floor__(),10**9)),seconds=time.time()-start)

def uniform_checks():
    # 3 < pi < 13/4 implies the weighted reciprocal sum <14.
    assert Q(87,32)<Q(11,4)
    assert Q(11,4)**3<21<25
    assert 14*(1+Q(121,16))<120
    assert 30*21==630
    assert 55*5*(1+2*120)*Q(1,10**20)<Q(1,10**15)
    assert Q(1,40)/30==Q(1,1200)

CENTER_KEY='c'
DEGREE=20
ARITHMETIC='integer intervals / 10^220; binomial Bessel derivatives'
OUTPUT_NAME='DECIMAL_CERTIFICATE.json'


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
