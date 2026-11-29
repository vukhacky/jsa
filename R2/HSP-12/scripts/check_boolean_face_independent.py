"""Check majority-of-majorities faces by direct noise-channel enumeration.

No manuscript code is imported. Only the standard library is required. The
integer channel sums and finite root enclosures are exact. Decimal estimates
for the large-block limit are illustrative.
"""
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb, isqrt
import json


def source_value(bits, block_length):
    block_mask = (1 << block_length) - 1
    signs = []
    for block in range(3):
        plus = ((bits >> (block * block_length)) & block_mask).bit_count()
        signs.append(1 if 2 * plus > block_length else -1)
    x = 2 * ((bits >> (3 * block_length)) & 1) - 1
    y = 2 * ((bits >> (3 * block_length + 1)) & 1) - 1
    inner = 1 if signs[2] + x + y > 0 else -1
    return 1 if signs[0] + signs[1] + inner > 0 else -1


def direct_counts(block_length):
    dimension = 3 * block_length + 2
    mask = (1 << dimension) - 1
    function = [source_value(i, block_length) for i in range(mask + 1)]
    assert sum(function) == 0
    for bits, value in enumerate(function):
        assert value == -function[mask ^ bits]
        absent = mask ^ bits
        while absent:
            low = absent & -absent
            assert value <= function[bits | low]
            absent ^= low
    observations = [mask, mask ^ (1 << (dimension - 2)),
                    mask ^ (1 << (dimension - 1)),
                    mask ^ (3 << (dimension - 2))]
    counts = []
    for observation in observations:
        tally = [0] * (dimension + 1)
        for bits, value in enumerate(function):
            tally[(bits ^ observation).bit_count()] += value
        counts.append(tally)
    return counts


def posterior_from_counts(tally, correlation):
    dim = len(tally) - 1
    same = correlation.denominator + correlation.numerator
    different = correlation.denominator - correlation.numerator
    numerator = sum(count * same ** (dim - i) * different ** i
                    for i, count in enumerate(tally))
    return Fraction(numerator, (same + different) ** dim)


def delta_exact(block_length, correlation):
    plus = (1 + correlation) / 2
    minus = (1 - correlation) / 2
    return 2 * sum(comb(block_length, j) * plus ** j * minus ** (block_length-j)
                   for j in range((block_length + 1) // 2))


def face_formula(delta, r):
    c = 1 - delta
    def value(x, y):
        return c + (1 - c*c)/4 * (c + r*(x+y) - c*r*r*x*y)
    return [value(1, 1), value(1, -1), value(-1, 1), value(-1, -1)]


def kernel_interval(a, b):
    assert 1 > a >= b > 0
    scale = 10 ** 45
    def w_interval(s):
        z = 1-s*s
        k = isqrt((z.numerator * scale ** 2) // z.denominator)
        assert k*k*z.denominator <= scale**2*z.numerator < (k+1)**2*z.denominator
        return s*scale/(k+1), s*scale/k
    alo, ahi = w_interval(a)
    blo, bhi = w_interval(b)
    return (a-b)*(alo-bhi), (a-b)*(ahi-blo)


def gap_interval(face):
    a, b, b2, c = face
    assert b == b2
    ilo, ihi = kernel_interval((a+b)/2, (b+c)/2)
    llo, lhi = kernel_interval(a, b)
    rlo, rhi = kernel_interval(b, c)
    return ilo-(lhi+rhi)/2, ihi-(llo+rlo)/2


def decimal(value):
    return Decimal(value.numerator)/Decimal(value.denominator)


def ratio_test(block_length, correlation):
    delta = delta_exact(block_length, correlation)
    with localcontext() as ctx:
        ctx.prec = 180
        r, eps = decimal(correlation), decimal(delta)
        u, v = 1-r, 1+r
        d_r = r*(1/u.sqrt()-1/v.sqrt())*(1-(u.sqrt()+v.sqrt())/2)
        a, b, _, c = map(decimal, face_formula(delta, correlation))
        def kernel(a, b):
            return (a-b)*(a/(1-a*a).sqrt()-b/(1-b*b).sqrt())
        gap = kernel((a+b)/2, (b+c)/2) - (kernel(a,b)+kernel(b,c))/2
        return {'L': block_length, 'r': str(correlation),
                'J_over_D_sqrt_delta': format(gap/(d_r*eps.sqrt()), '.12g')}


def main():
    counts_verified = []
    example = {}
    for block_length in [1, 3, 5]:
        tallies = direct_counts(block_length)
        for r in map(Fraction, ['1/10', '1/3', '1/2', '3/4', '19/20']):
            face = [posterior_from_counts(t, r) for t in tallies]
            assert face == face_formula(delta_exact(block_length, r), r)
            lo, hi = gap_interval(face)
            assert hi < 0 or lo > 0
            counts_verified.append({'L': block_length, 'r': str(r),
                                    'gap_sign': 1 if lo > 0 else -1})
            if (block_length, r) == (1, Fraction(19,20)):
                assert face == [Fraction(n, 12800000)
                                for n in [12781699,12723901,12723901,11596099]]
                assert Fraction(67382511369, 10**12) < lo < hi < Fraction(67382511370, 10**12)
                example = {'face': list(map(str,face)),
                           'gap_lower': str(lo), 'gap_upper': str(hi)}
    print(json.dumps({'truth_tables': [5, 11, 17], 'direct_checks': counts_verified,
                      'exact_five_coordinate_example': example,
                      'asymptotic_examples_decimal_only': [ratio_test(L,r)
                      for r in map(Fraction, ['1/2','3/4','19/20'])
                      for L in [1,31,101]]}, indent=2))


if __name__ == '__main__':
    main()
