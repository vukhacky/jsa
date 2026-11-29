#!/usr/bin/env python3
"""Exact algebra for the Q2A proof. No sampling is used for positivity.
Requires SymPy. Analytic Taylor remainder arguments are in REPORT_vi.md.
"""
if not __debug__:
    raise RuntimeError("Verification must not run under Python -O/-OO")

from pathlib import Path
import json
import sympy as S

w,v,z,t=S.symbols('w v z t')
Q=S.Rational
checks=[]
def check(name, assertion):
    if not bool(assertion):
        raise AssertionError(name)
    checks.append(name)
def equal(name,a,b):
    check(name,S.cancel(a-b)==0)
def ds_sf(f):
    return S.factor(f+(w*w-1)*S.diff(f,w)/w)
def d2(f):
    return S.factor((w*w-1)*S.diff(f,w,2)/w**2+S.diff(f,w)/w**3)

g0=1/(w+1)
g1=4*((w-1)**2+2)/(w+1)**4
k1=-(w+1)/(2*w**2)
k2=1/(4*w)+1/(8*w**2)+1/(8*w**4)
k3=(w*w-1)*(2*w-1)/(16*w**5)
c=Q(1,2)-z/4
root_arg=1-2*c*z/w+c*c*z*z/w**4
# Recompute square-root coefficients algebraically rather than numerically.
rc=[S.Integer(1)]
for n in range(1,4):
    cn=S.expand(root_arg).coeff(z,n)
    rc.append(S.factor((cn-sum(rc[i]*rc[n-i] for i in range(1,n)))/2))
equal('K coefficient z',rc[1]-1/(2*w**2),k1)
equal('K coefficient z^2',rc[2]+1/(4*w**2),k2)
equal('K coefficient z^3',rc[3],k3)
equal('hq scaled g1',g1,4/(w+1)**2-16/(w+1)**3+24/(w+1)**4)

f1=(w+1)*g1+k1*g0
f2=k1*g1+k2*g0
f3=k2*g1+k3*g0
q=(w*w-1)*g1
A0=S.factor(-Q(1,2)+1/(2*w*w)+q)
A1=S.factor(Q(1,4)-1/(4*w*w)+1/(2*w**3)-ds_sf(f1))
A2=S.factor(d2(q)/2-ds_sf(f2))
explicit0=(w-1)**4*(7*w+1)/(2*w*w*(w+1)**3)
explicit1=(w-1)*(w**6+4*w**5-76*w**4+142*w**3-33*w*w-18*w-4)/(4*w**4*(w+1)**3)
explicit2=(2*w**8-218*w**7+1267*w**6-2165*w**5+716*w**4+428*w**3+83*w*w-13*w-4)/(8*w**6*(w+1)**4)
for i,(a,b) in enumerate(zip([A0,A1,A2],[explicit0,explicit1,explicit2])):
    equal(f'A{i} formula',a,b)

certificates={}
derivatives=[('P1_third',d2(ds_sf(f1)),Q(2)),
             ('P2_third',d2(ds_sf(f2)),Q(5)),
             ('P3_first',ds_sf(f3),Q(1,3)),
             ('Q_fourth',d2(d2(q)),Q(32))]
for name,expr,bound in derivatives:
    n,d=S.fraction(S.factor(expr))
    den_coeff=S.Poly(S.expand(d.subs(w,1+v)),v).all_coeffs()
    check(name+' positive denominator',all(a>=0 for a in den_coeff) and d.subs(w,1)>0)
    data={'function':str(expr),'bound':str(bound),'coefficient_order':'ascending in v=w-1','sign_polynomials':{}}
    for sign in [-1,1]:
        p=S.Poly(S.expand((bound*d+sign*n).subs(w,1+v)),v)
        coeff=[p.nth(i) for i in range(p.degree()+1)]
        check(name+f' sign {sign}',all(a>=0 for a in coeff))
        data['sign_polynomials'][str(sign)]=[str(a) for a in coeff]
    certificates[name]=data

D=8*w**6*(w+1)**4
poly=S.Poly(S.cancel(D*(t*t*A0+t*A1+A2-Q(1,2))),t,w)
shift=S.Poly(S.expand(poly.as_expr().subs({t:10+z,w:1+v})),z,v)
rows={}
for k in range(3):
    row=[shift.coeff_monomial(z**k*v**j) for j in range(11)]
    rows[str(k)]=[str(a) for a in row]
    if k:
        check(f'comparison row {k} nonnegative',all(a>=0 for a in row))
    else:
        check('comparison row 0 tail nonnegative',all(a>=0 for a in row[3:]))
        a,b0,c0=row[2],row[1],row[0]
        check('comparison positive quadratic',a>0 and 4*a*c0-b0*b0>0)
        equal('comparison completed square center',-b0/(2*a),Q(19,104))
        equal('comparison completed square remainder',c0-b0*b0/(4*a),Q(55,13))

# Scalar bounds for the analytic square-root remainder, z<=1/10.
root_alg=Q(1,32)+(Q(41,80)+Q(16,25))/8+(Q(12,5)+Q(24,125)+Q(16,3125))/16
check('small correction bound',Q(3,4)+Q(1,40)+Q(1,1600)<Q(4,5))
check('Taylor sqrt remainder bound',(Q(5,128))**2 < Q(1,16)**2*Q(9,10)**7)
check('root remainder below one half',root_alg+Q(1,16)<Q(1,2))
# |s|g0<=1, |s|g1<=4, 0<=k3<=1/(8w^2).
equal('g1 elementary majorant numerator',(w+1)**4-w*w*((w-1)**2+2),6*w**3+3*w*w+4*w+1)
check('P error bound',Q(1,2)+Q(1,2)*(1+Q(4,10))==Q(6,5))
error=Q(6,5)+Q(1,8)+Q(2,6)+Q(1,3)+Q(1,10)*(Q(32,24)+Q(5,6))
equal('total remainder coefficient',error,Q(53,24))
check('uniform final positive margin',Q(1,2)-error/10==Q(67,240) and Q(67,240)>Q(1,4))
# Corrections to the previous handoff: exact algebra, not new Q1 positivity.
a,e,B=S.symbols('a e B')
equal('Riccati sign for gap a-m',-(-2*a*(-e)-(-e)**2+B),-2*a*e+e*e-B)

out={
 'status':'PASS','sympy_version':S.__version__,
 'checks_count':len(checks),'checks':checks,
 'derivative_certificates':certificates,
 'comparison_polynomial':{'D':'8*w^6*(w+1)^4','rows_u=t-10':rows},
 'root_algebra_remainder_bound':str(root_alg),
 'total_delta_remainder_coefficient':str(error),
 'theorem':'Delta_q(t,x)>1/(4*t^2) for every real t>=10 and real x',
 'boundary':'This program checks finite algebra. The all-parameter implication uses the analytic Taylor proof.'
}
path=Path(__file__).resolve().parents[1]/'runs'/'UPPER_MEAN_SYMBOLIC.json'
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(out,indent=2),encoding='utf8')
print(f'PASS: {len(checks)} exact checks; SymPy {S.__version__}')
print(path)
