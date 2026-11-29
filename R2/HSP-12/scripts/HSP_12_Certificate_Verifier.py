#!/usr/bin/env python3
"""Exact certificates for Sharp Convex Envelopes and Obstructions to Local Tensorization.

Requires Python 3.10 or newer and only the standard library.
Run:
    python3 HSP_12_Certificate_Verifier.py
    python3 HSP_12_Certificate_Verifier.py --truth-table

All decisions use integers, Fractions, and integer-square-root enclosures.
The optional second method uses full truth tables and integer noise
butterflies, independently of the count-state convolution.
"""
import argparse
import json
from pathlib import Path

from math import comb,isqrt
from fractions import Fraction
from itertools import product

T=(8,7,6,1,0)
PREC=10**30

def f(k,l): return 1 if l>=T[k] else -1

def states(dims): return list(product(*(range(m+1) for m in dims)))
def mult(dims,s):
    z=1
    for m,k in zip(dims,s): z*=comb(m,k)
    return z

def kernels(m):
    ans=[]
    for k in range(m+1):
        row=[]
        for u in range(m+1):
            z=sum(comb(k,j)*comb(m-k,u-j)*39**(m-k-u+2*j)
                  for j in range(max(0,u-m+k),min(k,u)+1))
            row.append(z)
        assert sum(row)==40**m
        ans.append(row)
    return ans

def odd_part(k,l): return (f(k,l)-f(4-k,10-l))//2
def defect(k,l): return int(f(k,l)==f(4-k,10-l))

def source(kind,sgn=1):
    if kind=='f': return (4,10),lambda s:f(*s)
    if kind=='A':
        return (1,3,10),lambda s:odd_part(s[0]+s[1],s[2])+sgn*(2*s[0]-1)*defect(s[0]+s[1],s[2])
    if kind=='B':
        return (1,4,9),lambda s:odd_part(s[1],s[0]+s[2])+sgn*(2*s[0]-1)*defect(s[1],s[0]+s[2])
    if kind=='aux':
        return (1,4,10),lambda s:odd_part(s[1],s[2])+sgn*(2*s[0]-1)*defect(s[1],s[2])
    raise ValueError(kind)

def calculate(kind,sgn=1):
    dims,func=source(kind,sgn); ss=states(dims); n=sum(dims); vals={s:func(s) for s in ss}
    assert all(v in (-1,1) for v in vals.values())
    mean=sum(mult(dims,s)*vals[s] for s in ss)
    assert mean==0
    odd=all(vals[s]==-vals[tuple(m-k for m,k in zip(dims,s))] for s in ss)
    if kind!='f': assert odd
    if kind=='f' or sgn==1:
        for s in ss:
            for j,m in enumerate(dims):
                if s[j]<m:
                    t=list(s);t[j]+=1
                    assert vals[s]<=vals[tuple(t)]
    if kind=='f':
        for k,l in ss:
            if k<4 and l>0: assert vals[(k,l)]<=vals[(k+1,l-1)]
    ks=[kernels(m) for m in dims]; den=40**n
    sumlo=0;sumhi=0
    histogram=[0]*(n+1)
    for x in ss:
        z=0
        for y in ss:
            weight=1
            for j in range(len(dims)): weight*=ks[j][x[j]][y[j]]
            z+=weight*vals[y]
        rad=den*den-z*z
        assert rad>=0
        t=isqrt(rad*PREC*PREC)
        assert t*t<=rad*PREC*PREC<(t+1)*(t+1)
        w=mult(dims,x);sumlo+=w*t;sumhi+=w*(t+1)
        sens=0
        for j,m in enumerate(dims):
            if x[j]>0:
                y=list(x);y[j]-=1
                if vals[x]!=vals[tuple(y)]: sens+=x[j]
            if x[j]<m:
                y=list(x);y[j]+=1
                if vals[x]!=vals[tuple(y)]: sens+=m-x[j]
        histogram[sens]+=w
    assert sum(histogram)==2**n
    lo=Fraction(sumlo,2**n*den*PREC);hi=Fraction(sumhi,2**n*den*PREC)
    slo=shi=0
    for k,v in enumerate(histogram):
        if not v:continue
        t=isqrt(k*PREC*PREC)
        slo+=v*t;shi+=v*(t+1)
    slo=Fraction(slo,2**n*PREC);shi=Fraction(shi,2**n*PREC)
    return dict(dims=dims,H=(lo,hi),Sigma=(slo,shi),histogram=histogram,odd=odd)

def outinterval(ab,scale=10**12):
    a,b=ab
    return [a.numerator*scale//a.denominator, -((-b.numerator*scale)//b.denominator)]

def interval_diff(a,b): return a[0]-b[1],a[1]-b[0]


S=10**35

def sqrt_interval(z):
    assert z>=0
    k=isqrt(z.numerator*S*S//z.denominator)
    lo=Fraction(k,S);hi=Fraction(k+1,S)
    assert lo*lo<=z<hi*hi
    return lo,hi

def w_interval(x):
    assert 0<x<1
    lo,hi=sqrt_interval(1-x*x)
    return x/hi,x/lo

def K(a,b):
    if a<b:a,b=b,a
    alo,ahi=w_interval(a);blo,bhi=w_interval(b)
    return (a-b)*(alo-bhi),(a-b)*(ahi-blo)

def c_majority(L,r):
    p=(1+r)/2;q=(1-r)/2
    m=L//2
    return 1-2*sum(Fraction(comb(L,j))*p**j*q**(L-j) for j in range(m+1))

def gap(L,r):
    c=c_majority(L,r);e=(1-c*c)/2
    A=c+e*(c+2*r-c*r*r)/2
    B=c+e*(c+c*r*r)/2
    C=c+e*(c-2*r-c*r*r)/2
    mid=K((A+B)/2,(B+C)/2);left=K(A,B);right=K(B,C)
    J=(mid[0]-(left[1]+right[1])/2,mid[1]-(left[0]+right[0])/2)
    q=e*e*c*c*r**4
    assert ((A-B)**2+(B-C)**2)/2-((A-C)/2)**2==q
    return (A,B,C),J,(J[0]/q,J[1]/q)


def verify_full_truth_tables(cert):
    M=10**30
    n0=14;N0=1<<n0;T=(8,7,6,1,0)
    f=[1 if (x>>4).bit_count()>=T[(x&15).bit_count()] else -1 for x in range(N0)]
    assert sum(f)==0
    assert sum(f[x]==f[N0-1-x] for x in range(N0))==3024
    for x in range(N0):
        for i in range(n0):
            if not x&(1<<i):
                assert f[x]<=f[x|(1<<i)]
                for j in range(i+1,n0):
                    if x&(1<<j): assert f[x]<=f[x^(1<<i)^(1<<j)]
    
    def calc(truth):
        N=len(truth);n=N.bit_length()-1
        vals=truth.copy()
        for i in range(n):
            bit=1<<i
            for start in range(0,N,2*bit):
                for j in range(bit):
                    a=start+j;b=a+bit;u=vals[a];v=vals[b]
                    vals[a]=39*u+v;vals[b]=u+39*v
        D=40**n;Slo=Shi=0
        for z in vals:
            rad=(D*D-z*z)*M*M
            lo=isqrt(rad);assert lo*lo<=rad<(lo+1)*(lo+1)
            Slo+=lo;Shi+=lo+1
        hist=[0]*(n+1)
        for x in range(N):hist[sum(truth[x]!=truth[x^(1<<i)] for i in range(n))]+=1
        return (Fraction(Slo,N*D*M),Fraction(Shi,N*D*M)),hist
    
    def interval(ab):
        a,b=ab;scale=10**12
        return [a.numerator*scale//a.denominator,-((-b.numerator*scale)//b.denominator)]
    baseH,basehist=calc(f)
    assert basehist==cert['base_histogram']
    assert interval(baseH)==cert['base_H_interval_1e12']
    verified=[]
    for name,i,sign in [('A+',0,1),('A-',0,-1),('B+',4,1),('B-',4,-1),('aux+',14,1)]:
        n=14 if i<14 else 15;N=1<<n
        truth=[]
        for x in range(N):
            z=x&(N0-1);a=f[z];b=f[N0-1-z]
            truth.append((a-b)//2+sign*(1 if x&(1<<i) else -1)*int(a==b))
        assert sum(truth)==0
        assert all(truth[x]==-truth[N-1-x] for x in range(N))
        H,hist=calc(truth)
        assert hist==cert['repairs'][name]['histogram']
        gap=H[0]-baseH[1],H[1]-baseH[0]
        assert interval(gap)==cert['repairs'][name]['H_gap_interval_1e12']
        verified.append(name)
    return verified

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truth-table', action='store_true',
                        help='also verify by direct truth-table convolution and edge counts')
    parser.add_argument('--output', type=Path, help='optional JSON output path')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without Python optimization flags; assertions are proof checks.')
    base = calculate('f')
    results = {}
    for kind, sgn in [('A',1),('A',-1),('B',1),('B',-1),('aux',1)]:
        value = calculate(kind,sgn)
        key = kind + ('+' if sgn == 1 else '-')
        hgap = interval_diff(value['H'], base['H'])
        sgap = interval_diff(value['Sigma'], base['Sigma'])
        assert hgap[0] > Fraction(29,10000)
        assert sgap[0] > Fraction(29,1000)
        if kind == 'aux':
            assert hgap[0] > Fraction(61,10000)
        results[key] = {
            'dimensions': value['dims'],
            'H_gap_interval_1e12': outinterval(hgap),
            'Sigma_gap_interval_1e12': outinterval(sgap),
            'histogram': value['histogram']}
    defect_count = sum(comb(4,k)*comb(10,l)*defect(k,l)
                       for k in range(5) for l in range(11))
    assert Fraction(defect_count,2**14) == Fraction(189,1024)
    root39 = isqrt(39*PREC*PREC)
    assert base['H'][0] - Fraction(root39+1,20*PREC) > Fraction(75,1000)
    result = {
        'square_root_scale': PREC,
        'base_H_interval_1e12': outinterval(base['H']),
        'base_Sigma_interval_1e12': outinterval(base['Sigma']),
        'base_histogram': base['histogram'],
        'even_mass': '189/1024',
        'repairs': results}
    abc, jgap, lam = gap(1, Fraction(19,20))
    assert abc == (Fraction(12781699,12800000),
                   Fraction(12723901,12800000),
                   Fraction(11596099,12800000))
    assert jgap[0] > Fraction(67382511369,10**12)
    assert jgap[1] < Fraction(67382511370,10**12)
    result['five_bit_face'] = {
        'posterior_values': [str(v) for v in abc],
        'Jensen_gap_interval_1e12': outinterval(jgap)}
    if args.truth_table:
        result['independent_truth_table_types'] = verify_full_truth_tables(result)
    result['all_exact_checks_passed'] = True
    rendered = json.dumps(result,indent=2) + '\n'
    if args.output:
        args.output.write_text(rendered,encoding='utf-8')
    print(rendered,end='')

if __name__ == '__main__':
    main()
