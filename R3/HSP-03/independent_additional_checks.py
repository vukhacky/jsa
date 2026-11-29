"""Independent symbolic checks and numerical evaluations cited in the editorial audit."""
import sympy as s
import mpmath as mp
from math import comb
h,y=s.symbols('h y')
D=(1+h)*y**3-h*(1-h)*y-2*h
R=1+2*h+2*h*(1-h)*y-3*y**2
P=8*h**5-12*h**4+4*h**3+58*h**2-3*h-1
assert s.factor(s.resultant(D,R,y)+(1-h)**2*(1+h)*P)==0
dy=((1+h**2)*y-2*h)/(2*h*(1-h**2))
assert s.factor(s.diff(D,h)+s.diff(D,y)*dy-(h**2+2*h+3)/(2*h*(1-h**2))*D-R/(1-h))==0
# derivative of R-H_beta, using its quotient Q=R/(a H'_beta).
a,t=s.symbols('a t')
z=a*a;q=1-t*z;b=(1+t)/2
Q=(1-(3*t+1)*z/2+t*(3-t)*z**2/2)/q**2
logsp=a*(1-b)*(3-t*z)/((1-z)*q)
Pt=t*t*(t+3)*z*z-6*t*(t+3)*z+17*t+3
assert s.factor(Q+a*s.diff(Q,a)+a*Q*logsp-1-z*z*(1-t)*Pt/(4*(1-z)*q**3))==0
print('HSP resultant, first-order crossing identity, 7/17 threshold polynomial: exact symbolic PASS')
