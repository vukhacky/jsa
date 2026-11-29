"""Audit checks only. Enumerate every Boolean function for n=1,2,3."""
from decimal import Decimal as D, getcontext
from itertools import combinations
getcontext().prec=60
tested=0
rates=(D(0), D(1)/2, D(3)/4, D(15)/16)
for n in range(1,4):
    size=1<<n
    for table in range(1<<size):
        f=[(table>>x)&1 for x in range(size)]
        s=[sum(f[x]!=f[x^(1<<i)] for i in range(n)) for x in range(size)]
        b2=[sum(f[x]!=f[x^(1<<i)^(1<<j)] for i,j in combinations(range(n),2)) for x in range(size)]
        assert 2*sum(t for v,t in zip(s,b2) if v==0)<=sum(k*(k-1) for k in s)
        sigma=sum(D(v).sqrt() for v in s)/size
        K=D(sum(v*(v-1) for v in s))/size
        for r in rates:
            p=(1-r)/2; a=1-p; d=(1-r*r).sqrt()
            masses=[p**k*a**(n-k) for k in range(n+1)]
            height=D(0)
            for x in range(size):
                q=sum((masses[(y^x).bit_count()] for y in range(size) if f[y]!=f[x]),D(0))
                height+=2*(q*(1-q)).sqrt()
            assert abs(height/size/d-sigma)<=d*K.sqrt()+D('1e-53')
        tested+=1
print(f'{tested} truth tables; {tested*len(rates)} function-correlation pairs; exact distance-two count and 60-digit numerical error comparison PASS.')
