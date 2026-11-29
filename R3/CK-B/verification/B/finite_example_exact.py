"""Exact rational log enclosures for the supplementary one-bit counterexample.

This is a small analytic certificate, not a floating-point search or a
certificate for a Boolean-noise-realizable source.
"""
from fractions import Fraction as F


def add(x, y):
    return x[0] + y[0], x[1] + y[1]


def scale(a, x):
    return (a*x[0], a*x[1]) if a >= 0 else (a*x[1], a*x[0])


def log_interval(x, terms=30):
    z = (x-1)/(x+1)
    value = 2*sum((z**(2*k+1)/F(2*k+1) for k in range(terms)), F(0))
    error = 2*abs(z)**(2*terms+1)/(F(2*terms+1)*(1-z*z))
    if z >= 0:
        return value, value+error
    return value-error, value


def phi(x):
    return scale(F(1,2), add(scale(1+x, log_interval(1+x)),
                            scale(1-x, log_interval(1-x))))


def psi(x):
    return add(scale(1+x, log_interval(1+x)), (-x, -x))


r, up, um, pp, pm = F(1,2), F(3,5), -F(2,5), F(2,5), F(3,5)
delta = add(phi(r), scale(-1, add(scale(pp, phi(up)), scale(pm, phi(um)))))
kminus = add(phi(r), scale(-1, add(scale(pp, psi(-up)), scale(pm, psi(-um)))))
assert F(4344, 10**6) < delta[0] <= delta[1] < F(4345, 10**6)
assert -F(5219, 10**6) < kminus[0] <= kminus[1] < -F(5218, 10**6)
print("PASS: 0.004344 < delta < 0.004345")
print("PASS: -0.005219 < K(-1) < -0.005218")
print("All calculations use exact rational arithmetic and an explicit log-series remainder.")
