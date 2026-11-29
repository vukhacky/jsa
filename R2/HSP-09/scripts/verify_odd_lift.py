"""Exact small-cube checks for the monotone order-preserving construction."""
from fractions import Fraction as Q
from itertools import product
import json


def spectrum(values):
    a = list(values)
    step = 1
    while step < len(a):
        for start in range(0, len(a), 2 * step):
            for pos in range(start, start + step):
                left, right = a[pos], a[pos + step]
                a[pos], a[pos + step] = left + right, left - right
        step *= 2
    return [Q(x, len(a)) for x in a]


def stab(values, t):
    return sum(a*a*t**i.bit_count() for i, a in enumerate(spectrum(values)))


def signbit(x, i):
    return 1 if x & (1 << i) else -1


def selection(x, widths):
    offset = 0
    for w in widths:
        mask = (1 << w) - 1
        row = (x >> offset) & mask
        if row == 0:
            return -1
        if row == mask:
            return 1
        offset += w
    return signbit(x, offset)


def recurrence(widths, t):
    v = t
    for w in reversed(widths):
        p = Q(2, 2**w)
        same = 2 * ((1+t)/4)**w
        opp = 2 * ((1-t)/4)**w
        v = same - opp + (1-2*p+same+opp)*v
    return v


def threshold(q, bits):
    value = q + sum(Q(b, 2**(j+1)) for j,b in enumerate(bits))
    assert value
    return 1 if value > 0 else -1


def main():
    table_count = correlation_count = prefix_count = 0
    for widths in ((),(2,), (3,), (2,2), (3,2), (3,2,2), (2,2,2,2), (4,3,2)):
        n = sum(widths)+1
        values = [selection(x, widths) for x in range(2**n)]
        assert sum(values) == 0
        for x,fx in enumerate(values):
            assert fx == -values[(2**n-1)^x]
            for j in range(n):
                assert fx <= values[x | (1 << j)]
        for t in (Q(0), Q(1,8), Q(1,3), Q(2,3), Q(1)):
            assert stab(values,t) == recurrence(widths,t)
            correlation_count += 1
        table_count += 1
    for J in range(1,8):
        for k in range(-2**(J-1), 2**(J-1)+1):
            q = Q(k, 2**(J-1))
            values = [threshold(q,[signbit(x,j) for j in range(J)]) for x in range(2**J)]
            h = spectrum(values)
            assert h[0] == q
            for j in range(J):
                mass = sum(v*v for i,v in enumerate(h) if i & (1 << j))
                assert mass <= Q(1,2**j)
                prefix_count += 1
    t = Q(3,7)
    # A retained source and distinct auxiliary noise stabilities. The first
    # auxiliary input is the three-bit unanimous-pair/fallback rule.
    lifted = []
    head_coeffs = []
    for x in (0,1):
        q = Q(2*x-1,2)
        head_coeffs.append(spectrum([threshold(q,[signbit(i,0),signbit(i,1)]) for i in range(4)]))
    for i in range(32):
        q = Q(signbit(i,0),2)
        lifted.append(threshold(q,[selection(i>>1,(2,)),signbit(i,4)]) - q)
    lhs = stab(lifted,t)
    beta = [recurrence((2,),t),t]
    rhs = sum(stab([h[a] for h in head_coeffs],t)
              * beta[0]**bool(a&1) * beta[1]**bool(a&2) for a in (1,2,3))
    assert lhs == rhs
    print(json.dumps({"exact_stability_cases":correlation_count,
                      "recurrence_truth_tables":table_count,
                      "threshold_influence_cases":prefix_count,
                      "nonidentical_gadgets_error":str(lhs)}, indent=2))


if __name__ == '__main__':
    main()
