"""Exact Fourier-domain check of the parity lift for a two-bit source.

Large auxiliary cubes are represented by their distinct parity masks.
All error values are rational; no simulation or quadrature is used.
"""
from fractions import Fraction as Q
from functools import reduce
from operator import xor
from itertools import product
from math import ceil, log
import random, json


def transform(a):
    a=list(a);stride=1
    while stride<len(a):
        for start in range(0,len(a),2*stride):
            for j in range(start,start+stride):
                a[j],a[j+stride]=a[j]+a[j+stride],a[j]-a[j+stride]
        stride*=2
    return [v/len(a) for v in a]


def signed_bit(x,i):return 1-2*((x>>i)&1)


def experiment(m,s):
    eps=Q(1,2**m); J=m+1
    k=ceil(max(8*(J+1)*log(2),2*log(2/float(eps)**2)/log(1/float(s))))
    assert s**k<=eps**4/4
    rng=random.Random(20261128+J+k)
    attempts=0
    while True:
        attempts+=1
        rows=[rng.getrandbits(k) for _ in range(J)]
        words=[reduce(xor,(row for i,row in enumerate(rows) if (mask>>i)&1),0)
               for mask in range(1<<J)]
        if 4*min(w.bit_count() for w in words[1:])>=k:break
    rows=[row|((1-row.bit_count()%2)<<k) for row in rows]
    words=[reduce(xor,(row for i,row in enumerate(rows) if (mask>>i)&1),0)
           for mask in range(1<<J)]
    assert len(set(words))==1<<J and all(row.bit_count()%2 for row in rows)
    distance=min(w.bit_count() for w in words[1:])
    assert 4*distance>=k
    # Balanced and odd g, with both off-grid and exact-grid values.
    g=[Q(3*signed_bit(x,0)+2*signed_bit(x,1),7) for x in range(4)]
    def round_odd(v):
        q=v*2**m
        sign=1 if q>=0 else -1
        return Q(sign*((2*abs(q.numerator)+q.denominator)//(2*q.denominator)),2**m)
    q=[round_odd(v) for v in g]
    table=[]
    for x in range(4):
        values=[]
        for b in range(1<<J):
            threshold=q[x]+sum(Q(signed_bit(b,i),2**(i+1)) for i in range(J))
            assert threshold
            values.append(Q(1 if threshold>0 else -1))
        assert sum(values)/(1<<J)==q[x]
        table.append(values)
    assert sum(map(sum,table))==0
    assert all(table[x][b]==-table[3^x][((1<<J)-1)^b] for x,b in product(range(4),range(1<<J)))
    by_x=list(map(transform,table))
    # Walsh expansion in the retained coordinates for every auxiliary character.
    coefficients=[transform([by_x[x][b]-(g[x] if b==0 else 0) for x in range(4)])
                  for b in range(1<<J)]
    errors={}
    for r in [Q(0),s/2,s]:
        exact=sum(value*value*r**(2*(u.bit_count()+words[b].bit_count()))
                  for b,row in enumerate(coefficients) for u,value in enumerate(row))
        assert exact<=eps*eps
        errors[str(r)]=str(exact)
    return dict(m=m,s=str(s),epsilon=str(eps),auxiliary_dimension=k+1,
                minimum_codeword_weight=distance,tries=attempts,rows_hex=[hex(v) for v in rows],exact_squared_errors=errors)


def monotone_checks():
    """Generate monotone truth tables recursively, with exact spectral checks."""
    monotone=[0,1]
    counts={}
    for n in range(1,6):
        half=1<<(n-1)
        monotone=[u|(v<<half) for u in monotone for v in monotone if (u&~v)==0]
        N=1<<n
        checked=0
        for truth in monotone:
            if truth.bit_count()!=N//2:continue
            f=[Q(1 if (truth>>v)&1 else -1) for v in range(N)]
            coeff=transform(f)
            for s in [Q(1,2),Q(3,4)]:
                # x = ||T_s F||^2/s^2.  The logarithmic condition is
                # 16*n*x >= (log(1/x))^2. Enclose the logarithm from above.
                x=sum(s**(2*(v.bit_count()-1))*coeff[v]**2 for v in range(1,N))
                assert n*x>=1 and x<=1
                z=(1-x)/(1+x)
                terms=18
                hi=2*sum(z**(2*j+1)/(2*j+1) for j in range(terms))
                hi+=2*z**(2*terms+1)/((2*terms+1)*(1-z*z))
                assert 16*n*x>=hi*hi
            checked+=1
        counts[n]=checked
    assert len(monotone)==7581
    return counts


if __name__=='__main__':
    print(json.dumps(dict(parity_lifts=[experiment(m,s) for m,s in
                                      [(2,Q(1,2)),(3,Q(3,4)),(5,Q(4,5))]],
                          balanced_monotone_truth_tables=monotone_checks()),indent=2))
