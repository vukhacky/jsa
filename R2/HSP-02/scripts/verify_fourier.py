"""Exact Boolean-cube checks. Standard-library Python 3.10+."""
from fractions import Fraction as Q
from itertools import combinations
from collections import defaultdict
import json


def walsh(a):
    a=a.copy()
    stride=1
    while stride<len(a):
        for start in range(0,len(a),2*stride):
            for j in range(start,start+stride):
                a[j],a[j+stride]=a[j]+a[j+stride],a[j]-a[j+stride]
        stride*=2
    return a


def all_four_bit_functions():
    n=4; N=1<<n
    bands=defaultdict(set)
    for truth in range(1<<N):
        f=[1 if (truth>>x)&1 else -1 for x in range(N)]
        co=walsh(f)
        deg=max(a.bit_count() for a,v in enumerate(co) if v)
        w=sum(co[1<<j]**2 for j in range(n))
        if w==N*N:continue
        for d in range(max(deg,2),5):
            bands[d,False].add(w)
            if not co[0]:bands[d,True].add(w)
    answer={f'd{d}-'+('balanced' if balanced else 'all'):
            [str(Q(t,N*N)) for t in sorted(weights,reverse=True)[:2]]
            for (d,balanced),weights in sorted(bands.items())}
    assert answer['d2-all']==['1/2','0']
    assert answer['d3-all']==['3/4','11/16']
    assert answer['d3-balanced']==['3/4','5/8']
    assert answer['d4-all'][0]=='13/16'
    return answer


def partitions(total, minimum=1):
    if total==0:yield ()
    for p in range(minimum,total+1):
        for suffix in partitions(total-p,p):yield (p,)+suffix


def models(d):
    """Canonical representatives from the saturated-coordinate classification."""
    for q in range(d+1):
        k=d-q
        if q%2:
            for j in range(k//2+1):
                for parts in partitions(j):
                    yield q,q+1,k-2*j,tuple(2*i+1 for i in parts),True
        if k%2:
            for parts in partitions((k-1)//2):
                yield q,0,q+1,tuple(2*i+1 for i in parts),False


def binary_rank(words):
    basis={}
    for value in words:
        while value:
            pivot=value.bit_length()-1
            if pivot not in basis:
                basis[pivot]=value
                break
            value^=basis[pivot]
    return len(basis)


def check_distances(d):
    g=Q(1,2**(d-1)); cases=[]
    for q,core,nfixed,blocks,balanced in models(d):
        n=max(d+1,core+nfixed+sum(blocks));N=1<<n
        cube_mask=(1<<N)-1
        coord=[sum(1<<x for x in range(N) if (x>>i)&1) for i in range(n)]
        groups=[];offset=0;A=cube_mask
        if core:
            groups.append(tuple(range(core)))
            for i in range(1,core):A&=cube_mask^(coord[0]^coord[i])
            offset+=core
        if nfixed:
            fixed=tuple(range(offset,offset+nfixed));groups.append(fixed)
            for i in fixed:A&=coord[i]
            offset+=nfixed
        for b in blocks:
            block=tuple(range(offset,offset+b));groups.append(block)
            for i in block[1:]:A&=cube_mask^(coord[block[0]]^coord[i])
            offset+=b
        groups.extend((j,) for j in range(offset,n))
        group_of={i:k for k,block in enumerate(groups) for i in block}
        f=coord[0]^A
        assert A.bit_count()*2**d==N
        assert (f.bit_count()==N//2)==balanced
        co=walsh([1 if f&(1<<x) else -1 for x in range(N)])
        assert max(j.bit_count() for j,a in enumerate(co) if a)==d
        assert sum(Q(co[1<<j],N)**2 for j in range(n))==(1-g)**2+q*g*g
        best=N; r=n
        fixed=set(range(core,core+nfixed))
        labels=[0 if i in fixed else 1<<group_of[i] for i in range(n)]
        def score(B,T):
            return min(min(v,N-v) for v in ((f^(coord[j]^B)).bit_count() for j in T))
        for T in combinations(range(n),d+(d%2)):
            if d%2 and 0 in T:r=min(r,len({group_of[j] for j in T})-1)
            masks=[cube_mask]
            for j in T[1:]:
                different=coord[T[0]]^coord[j]
                masks=[child for parent in masks for child in
                       (parent&different,parent&(cube_mask^different))]
            if d%2:
                for B in masks:best=min(best,score(B,T))
                continue
            if 0 in T:r=min(r,binary_rank(labels[j] for j in T))
            for B in masks:
                for pattern in (B&coord[T[0]], B&(cube_mask^coord[T[0]])):
                    best=min(best,score(pattern,T))
            for j in range(n):
                if j in T:continue
                if 0 in T:r=min(r,binary_rank([labels[t]^labels[0] for t in T]+[labels[j]]))
                for B in masks:
                    best=min(best,score(B&coord[j],T),score(B&(cube_mask^coord[j]),T))
        assert Q(best,N)==g*(1-Q(1,2**r))
        deficit=d-int(d%2==0)-q
        assert r<=deficit
        cases.append(dict(q=q,balanced=balanced,fixed=nfixed,other_blocks=blocks,r=r,
                          distance=str(Q(best,N)),n=n))
    return cases


if __name__=='__main__':
    print(json.dumps(dict(all_four_bit_truth_tables=65536,levels=all_four_bit_functions(),
                          canonical_distance_cases={d:check_distances(d) for d in (4,5,6,7)}),indent=2))
