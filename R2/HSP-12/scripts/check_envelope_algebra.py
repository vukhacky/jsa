"""Symbolic identities in the central and corner pieces of the Hellinger envelope.
Run with Python 3.12 and SymPy 1.14. The check concerns only the displayed algebra.
"""
from pathlib import Path
import json
import sympy as s

k,A,B=s.symbols('k A B',positive=True)
a,b,T,Z,w=s.symbols('a b T Z w',real=True)
S=1+k+k**2
profile=(k-1)**2*(k+1)**3*s.sqrt(S)/(2*k**s.Rational(3,2))
dq=lambda f:s.diff(f,k)/(3*k**2)
claimed=(k+1)*(k**2+1)*(9*k**6+8*k**5+7*k**4+7*k**2+8*k+9)/(24*k**s.Rational(15,2)*S**s.Rational(3,2))
assert s.factor(dq(dq(profile))-claimed)==0
P=lambda a,b:2-2*(a*a+a*b+b*b)-(a+b)*(a*a+b*b)
Q=lambda a:(1+a)**2*(1-a*a)
assert s.expand(Q(a)-Q(b)-(a-b)*P(a,b))==0
g1=(3*T*B-A)/A**4;g2=(3*T*A-B)/B**4;off=-(A**3+B**3)/(A**3*B**3)
F=9*T**2-3*Z*T-Z**3+3*Z-1
assert s.factor((g1*g2-off**2)*(A*B)**3-F.subs(Z,A/B+B/A))==0
positive=s.Poly(s.factor(4*F.subs(T,(Z**2-2)/2)/(Z-2)).subs(Z,w+2),w)
assert all(coef>0 for coef in positive.all_coeffs())
assert s.factor(P(a,-a)-2*(1-a**2))==0
out={'sympy':s.__version__,'pass':True,'identities':['corner profile second derivative with q=k^3','corner interface difference of fourth powers','central Hessian determinant in T,Z','positive polynomial coefficients after Z=2+w','centered edges in the central region'],'positive_cubic_ascending':[int(positive.nth(j)) for j in range(4)]}
Path(__file__).with_name('envelope_algebra.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
