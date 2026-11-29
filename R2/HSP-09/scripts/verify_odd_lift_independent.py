"""Independent exact tests for HSP-09's tapered unanimity and bit-weight bounds."""
from fractions import Fraction as Q
from itertools import product
from math import comb
import json


def first_unanimous(value, widths):
    for w in widths:
        mask = (1 << w) - 1
        local = value & mask
        if local == 0:
            return -1
        if local == mask:
            return 1
        value >>= w
    return 2 * (value & 1) - 1


def walsh(table):
    data = list(table)
    stride = 1
    while stride < len(table):
        for k in range(0, len(table), 2 * stride):
            for i in range(k, k + stride):
                x, y = data[i], data[i + stride]
                data[i], data[i + stride] = x+y, x-y
        stride *= 2
    return data


def survival_step(w, t, continuation):
    same = 2*((1+t)/4)**w
    opposite = 2*((1-t)/4)**w
    quiet = 1-2*Q(2,2**w)+same+opposite
    return same-opposite + quiet*continuation


def noisy_recurrence(widths, t):
    continuation = t
    for w in reversed(widths):
        continuation = survival_step(w, t, continuation)
    return continuation


def verify_rows():
    qs = list(map(Q, ('0','1/10','1/3','1/2','5/6','1')))
    configs = [(w,)*k for w in [2,3,4,5] for k in range(1, 1+min(4,13//w))]
    configs.extend(((4,3,2),(5,3,2,2),(3,3,2,2),(2,3,4),(3,2,3,2),(2,2,2,3,3)))
    states = 0
    for widths in configs:
        n=sum(widths)+1; size=1<<n
        vals=[first_unanimous(v,widths) for v in range(size)]
        assert sum(vals)==0
        for v in range(size):
            assert vals[size-1-v]==-vals[v]
            assert all(vals[v]<=vals[v|(1<<j)] for j in range(n))
        coeff=walsh(vals)
        degs=[0]*(n+1)
        for i,c in enumerate(coeff):
            degs[i.bit_count()]+=c*c
        assert sum(degs)==size**2
        for t in qs:
            assert noisy_recurrence(widths,t)==sum(Q(weight,size**2)*t**j for j,weight in enumerate(degs))
        states+=size
    return {'distinct_tables':len(configs),'input_rows':states,'independent_noise_comparisons':len(configs)*len(qs)}


def verify_thresholds():
    thresholds = 0
    inequalities=0
    for j in range(1,10):
        size=1<<j
        # q numerator has even parity on denominator 2^j, threshold sorted by lexical order.
        for q in range(-size,size+1,2):
            vals=[1 if q+2*k+1-size>0 else -1 for k in range(size)]
            assert Q(sum(vals),size)==Q(q,size)
            coeff=walsh(vals)
            for i in range(1,j+1):
                bit = 1<<(j-i)
                energy=sum(v*v for a,v in enumerate(coeff) if a&bit)
                assert Q(energy,size*size)<=Q(1,2**(i-1))
                inequalities+=1
            thresholds+=1
    return {'dyadic_thresholds':thresholds,'weighted_bit_energy_inequalities':inequalities}


if __name__=='__main__':
    print(json.dumps({'unanimity_stability':verify_rows(),'threshold_energies':verify_thresholds()},indent=2))
