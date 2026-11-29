"""Exact finite checks for Section III. Standard-library Python 3.10+."""
from fractions import Fraction as Q
from itertools import combinations, product
from math import isqrt, prod
import json


def erasure(keep, denominator):
    erase = denominator - keep
    return ((keep, 0, erase), (0, keep, erase)), denominator


def affinity_interval(left, right, factor):
    """Sum sqrt(left_i*right_i)*factor, enclosed by rational endpoints."""
    scale = 10**25
    lo = hi = 0
    for a, b in zip(left, right):
        x = a*b
        v = isqrt(x*scale**2)
        lo += v
        hi += v + int(v*v != x*scale**2)
    return factor*Q(lo, scale), factor*Q(hi, scale)


def check_channels(channels, exhaustive_balanced, is_erasure):
    n = len(channels)
    inputs = list(product((0, 1), repeat=n))
    outputs = list(product(*(range(len(rows[0])) for rows, _ in channels)))
    N = len(inputs)
    denominator = prod(d for _,d in channels)
    affinities=[]
    for (u,v),d in channels:
        assert sum(u)==sum(v)==d
        lo,hi=affinity_interval(u,v,Q(1,d))
        assert lo==hi
        affinities.append(lo)
    h, h2 = affinities[0], min(affinities[1:])
    assert h < h2
    c = h2*(h2-h)
    constant = c*(1-h)**2/(8+2*c*(1-h))
    factor=Q(2,N*denominator)
    weights=[[prod(channels[i][0][x[i]][y[i]] for i in range(n)) for y in outputs] for x in inputs]
    total=list(map(sum,zip(*weights)))
    if exhaustive_balanced:
        subsets=combinations(range(N),N//2)
    else:
        subsets=([i if bit else N-1-i for i,bit in enumerate(bits)] for bits in product((0,1),repeat=N//2))
    equality=0
    count=0
    linear_sharp=0
    min_nonzero=None
    for positive in subsets:
        positive=set(positive)
        a=Q(sum((1 if i in positive else -1)*(1 if x[0] else -1) for i,x in enumerate(inputs)),N)
        left=list(map(sum,zip(*(weights[i] for i in positive))))
        right=[t-l for t,l in zip(total,left)]
        lo,hi=affinity_interval(left,right,factor)
        if abs(a)==1:
            assert lo<=h<=hi and hi-lo<=Q(1,10**22)
            equality+=1
        else:
            assert lo>h
            min_nonzero=lo-h if min_nonzero is None else min(min_nonzero,lo-h)
        t=1-a*a
        assert lo>=h+constant*t*t or abs(a)==1
        if is_erasure:
            bound=h+(h2-h)*t
            assert lo>=bound or (abs(a)==1 and lo<=bound<=hi)
            if a==0 and lo==hi==bound:linear_sharp+=1
        count+=1
    assert equality==2
    if is_erasure:assert linear_sharp>=2
    return dict(coordinate_affinities=list(map(str,affinities)),inputs=n,functions=count,
                enumeration='balanced' if exhaustive_balanced else 'antipodal',
                minimum_affinity_functions=equality,
                sharp_linear_witnesses_orthogonal_to_first=linear_sharp if is_erasure else None,
                smallest_positive_excess_lower_bound=str(min_nonzero))


if __name__=='__main__':
    asymmetric=(((25,0),(9,16)),25)
    symmetric=(((9,16),(16,9)),25)
    reports=[check_channels([asymmetric,erasure(1,5),erasure(1,10),symmetric],False,False),
             check_channels([erasure(3,4),erasure(1,2),erasure(1,4)],True,True),
             check_channels([erasure(1,1),erasure(1,3),erasure(0,1)],True,True)]
    print(json.dumps(reports,indent=2))
