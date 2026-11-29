"""Exact rational certificate for the small-time theorem in Paper 3.

Python standard library only. No floating point, time grid, or Bessel library.
Appendix C supplies the uniform infinite-tail and remainder arguments.
Run with --dump-certificate to print all 55 exact Bernstein coefficients.
"""
if not __debug__:
    raise RuntimeError("Verification must not run under Python -O/-OO")

from fractions import Fraction as Q
from math import comb, factorial, isqrt
import json
import sys


def add(a, b):
    out = [Q(0)] * max(len(a), len(b))
    for i, x in enumerate(a):
        out[i] += x
    for i, x in enumerate(b):
        out[i] += x
    return out


def scale(a, s):
    return [s*x for x in a]


def sub(a, b):
    return add(a, scale(b, -1))


def mul(a, b):
    out = [Q(0)] * (len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] += x*y
    return out


def power(a, n):
    out = [Q(1)]
    for _ in range(n):
        out = mul(out, a)
    return out


def value(a, t):
    return sum((x*t**k for k, x in enumerate(a)), Q(0))


def bernstein_on_0_3(a):
    n = len(a)-1
    return [
        sum((a[j]*3**j*Q(comb(k, j), comb(n, j))
             for j in range(k+1)), Q(0))
        for k in range(n+1)
    ]


def reciprocal_root_interval(n, precision=10**12):
    m = isqrt(n*precision**2)
    assert m*m <= n*precision**2 < (m+1)**2
    return Q(precision, m+1), Q(precision, m)


def quadratic_series_intervals(parity):
    lo, hi = [Q(0)]*13, [Q(0)]*13
    for k in range(9):
        j = 2*k+parity
        if k == 0:
            a = b = Q(1)
        else:
            a, b = reciprocal_root_interval(factorial(j))
            factor = Q(2 if parity == 0 else 1, 2**k)
            a, b = a*factor, b*factor
        nu = j+1
        for shift, c in [(0, Q(1)), (2, Q(1, 8*nu)),
                         (4, Q(nu-1, 128*nu**2*(nu+1)))]:
            lo[k+shift] += a*c
            hi[k+shift] += b*c
    return lo, hi


EVEN_HEAD = [
    Q(7, 1000), -Q(231, 20000), Q(79, 10000),
    Q(523, 100000), -Q(317, 250000), Q(217, 10**6),
    -Q(1, 5*10**6),
]
ODD_HEAD = [
    Q(8159, 100000), -Q(49823, 10**6), Q(3233, 500000),
    Q(1461, 10**6), -Q(27, 200000), Q(1109, 50000000),
    -Q(258, 125000000),
]


def head_checks():
    al, ah = quadratic_series_intervals(0)
    bl, bh = quadratic_series_intervals(1)
    for n in range(7):
        da = Q(5, 7)*al[n]-(n+1)*ah[n+1]
        db = Q(2, 7)*bl[n]-(n+1)*bh[n+1]
        if n:
            da -= ah[n-1]/16
            db += bl[n-1]/16
        if n >= 2:
            da += al[n-2]/160
            db -= bh[n-2]/160
        assert da > EVEN_HEAD[n]
        assert db > ODD_HEAD[n]
    assert bh[5] < Q(93, 10**6)
    assert bh[8] < Q(87, 10**10)
    tail = (Q(93, 10**6)/160+8*Q(87, 10**10))/(1-Q(27, 80))
    assert tail == Q(13017, 13250000000) < Q(1, 10**6)
    # The exceptional beta-component ratios at coefficient index 5.
    assert Q(3, 25**2) < Q(1, 100)  # sqrt(3)/25 < 1/10
    assert Q(625, 189**2)/5 < Q(1, 100)  # 25/(189 sqrt(5)) < 1/10


def cnu(nu):
    return Q(nu*nu-3*nu+6, 1536*nu**3*(nu+1)*(nu+2))


def h4(nu):
    return Q(1, 6144*nu*(nu+1)*(nu+2)*(nu+3))


def remainder_constants():
    z = Q(9, 140)
    k1 = Q(5, 7)*3/(2*(1+Q(9, 24))) * (
        7*cnu(3)+9*h4(3)*9/(1-z)+2*z*h4(3)*9/(1-z)**2
    )
    assert k1 == Q(122509, 1739713536) < Q(1, 14000)
    k2 = Q(5, 48)*9/2*(8*cnu(5)+100*h4(5))
    assert k2 == Q(1649, 137625600)
    assert k2/(1-Q(7, 20)) == Q(1649, 89456640)
    assert Q(1, 14000)+Q(1649, 89456640) < Q(1, 10000)
    assert Q(1, 2) < Q(25, 49)  # a_1 < 5/7
    assert Q(1, 96) < Q(25, 48**2)  # a_2 < 5/48
    # The bracket involving h4 is bounded by 10(k+8)h4, k>=2.
    assert Q(9)/(1-Q(1, 20))+Q(9, 100)/(1-Q(1, 20))**2 < 10

    odd_max = (Q(1, 98304)+4*Q(9, 5160960)*Q(128, 119))/(1+Q(9, 32))
    assert odd_max == Q(7237, 524590080) < Q(1, 70000)
    exp_upper = sum((Q(3, 4)**k/factorial(k) for k in range(5)), Q(0))
    exp_upper += Q(3, 4)**5/factorial(5)/(1-Q(1, 8))
    assert exp_upper == Q(151747, 71680) < Q(17, 8)
    assert Q(1, 24) < Q(41, 200)**2
    bracket = Q(41, 200)*(4*(Q(17, 8)-1)+Q(1, 2)*Q(17, 8))
    assert bracket == Q(3649, 3200)
    assert bracket/Q(70000) < Q(1, 60000)


def rational_certificate(P, Pp, S, q, N, gamma, d, q_power):
    """Numerator of d - J, with R'_upper=N/q**q_power."""
    T = add(scale(power(P, 2), 4), S)
    W = add(scale(power(P, 2), 4), scale(S, 3))
    qp = power(q, q_power)
    den = scale(mul(mul(mul(P, W), qp), T), 2)
    first = mul(d, den)
    second = mul(sub(mul(N, T), scale(mul(mul(P, Pp), mul(S, qp)), 4)), T)
    third = scale(mul(mul(mul(gamma, power(P, 2)), S), mul(W, qp)), 4)
    return add(sub(first, second), third), den


def certificates():
    P = [Q(1), 0, Q(1, 8)]
    Pp = [0, Q(1, 4)]
    S = [0]*6+[Q(1, 2304)]
    q = [Q(1), 0, -Q(1, 64)]
    N = mul([0]*5+[Q(1, 2304)], [Q(6), 0, -Q(1, 16)])
    alpha = [Q(5, 7), -Q(1, 16), Q(1, 160)]
    d = EVEN_HEAD.copy()
    d[5] -= Q(1, 10000)
    even, _ = rational_certificate(P, Pp, S, q, N, alpha, d, 2)
    be = bernstein_on_0_3(even)
    assert len(even) == 25 and all(x > Q(1, 10) for x in be)
    assert min(be) == Q(6402340633, 56672000000)

    P = [Q(1), 0, Q(1, 16), 0, Q(1, 1536)]
    Pp = [0, Q(1, 8), 0, Q(1, 384)]
    c3, c4, c5 = Q(1, 36864), Q(11, 11796480), Q(1, 88473600)
    assert c3 == cnu(2)
    assert c4 == h4(2)-Q(1, 1536)**2
    S = [0]*6+[c3, 0, c4]
    q = [Q(1), 0, -Q(1, 140)]
    N = add(mul([0]*5+[6*c3, 0, 8*c4], q), [0]*9+[10*c5])
    beta = [Q(2, 7), Q(1, 16), -Q(1, 160)]
    d = ODD_HEAD.copy()+[-Q(1, 10**6)]
    d[5] -= Q(1, 60000)
    odd, den = rational_certificate(P, Pp, S, q, N, beta, d, 1)
    bo = bernstein_on_0_3(odd)
    assert len(odd) == 30 and all(x > 1 for x in bo)
    assert min(bo) == Q(9313346426174365962080257703, 6896136929411072000000000000)
    # Uniform denominator bound, used for the quantitative monotonicity gap.
    assert value(P, Q(3)) < Q(13, 8)
    assert value(S, Q(3)) < Q(1, 32)
    assert 4*Q(13, 8)**2+3*Q(1, 32) < 11
    assert 2*Q(13, 8)*11**2 < 400
    e3_upper = sum((Q(3**k, factorial(k)) for k in range(9)), Q(0))
    e3_upper += Q(10, 7)*Q(3**9, factorial(9))
    assert e3_upper < Q(201, 10) < 25
    assert Q(21, 16) < Q(3, 2)
    return {"even_degree": 24, "odd_degree": 29,
            "even_bernstein": [str(x) for x in be],
            "odd_bernstein": [str(x) for x in bo]}


def main():
    head_checks()
    print("PASS: 14 exact radical head bounds and the odd coefficient tail.")
    remainder_constants()
    print("PASS: uniform root-remainder constants for both parities.")
    cert = certificates()
    print("PASS: all 25 even Bernstein coefficients exceed 1/10.")
    print("PASS: all 30 odd Bernstein coefficients exceed 1.")
    print("PASS: quantitative gap d log(F/sqrt(t))/dt < -1/2000 on (0,3].")
    from pathlib import Path
    output = Path(__file__).resolve().parents[1]/"runs"/"SMALL_TIME_CERTIFICATE.json"
    output.parent.mkdir(exist_ok=True)
    cert["status"]="PASS"
    output.write_text(json.dumps(cert, indent=2))
    if "--dump-certificate" in sys.argv:
        print(json.dumps(cert, indent=2))


if __name__ == "__main__":
    main()
