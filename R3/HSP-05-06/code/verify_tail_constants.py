#!/usr/bin/env python3
"""Exact elementary constants for Sections 2 and 4 and Appendix D.
Stdlib only; analytic implications are proved in the manuscript.
"""
if not __debug__:
    raise RuntimeError('Verification requires assertions enabled')
from fractions import Fraction as Q
from math import factorial
from pathlib import Path
import json
checks=[]
values={}
def check(name,condition):
    if not condition: raise AssertionError(name)
    checks.append(name)
def exp_lower(v,n):
    return sum((v**k/factorial(k) for k in range(n+1)),Q(0))
def exp_upper(v,n):
    ratio=v/(n+2)
    check('exp_tail_ratio_'+str(v)+'_'+str(n),0<=ratio<1)
    return exp_lower(v,n)+v**(n+1)/factorial(n+1)/(1-ratio)
# Initial order comparisons, using only rational square tests.
check('sqrt2_lower',Q(24,17)**2<2)
check('sqrt2_upper',Q(17,12)**2>2)
check('sqrt10_lower',Q(79,25)**2<10)
check('sqrt5_upper',Q(56,25)**2>5)
check('initial_order_separators',-Q(3,10)<-Q(7,24)<-Q(5,136)<-Q(3,100))
# Forcing over a fixed time window, not a moving-edge initialization.
w=Q(103,100); z=Q(1,118)
check('window_radius',1+Q(25,4)*Q(120,118**2)<w*w)
check('forcing_decreasing',2*w*w-5+3*z<0)
check('linear_z_sign',w*w<3)
f=1/(2*w)-1/w**2+Q(5,4)/w**4+z*(1/(4*w**2)-Q(3,4)/w**4)
check('forcing_constant',f==Q(4314995900,6640501979)>Q(16,25))
check('exp4_lower',exp_lower(Q(4),7)==Q(16319,315)>50)
central=Q(16,25)*Q(50,103)*Q(49,50)
check('central_gap',central==Q(784,2575)>Q(3,10))
# Saddle lower-bound constants and full-line summation errors, t>=120.
check('phase_moment',Q(25,64)*Q(12,11)**7<1)
check('root_slack',Q(1,48)-Q(1,64)==Q(1,192)>0)
check('lower_poly_product',Q(5,8)*Q(13,600)*Q(51,100)<Q(1,144))
check('gaussian_moment_reserve',Q(805,768)-Q(1225,256)/120**2>1)
check('exp3_lower',exp_lower(Q(3),8)>20)
check('exp_three_halves_lower',exp_lower(Q(3,2),2)>2)
check('sqrt120_upper',120<11**2)
# (25/8)*sqrt(r)*exp(-11r/24) <=1/(8r^2): endpoint and monotonicity in proof.
check('lower_contour_endpoint',25*120**2*11<20**18)
check('gaussian_tail_polynomial',Q(64+0)+32*Q(10,7)*Q(40,37)>0)
tailcoeff=(64+32*Q(10,7)*Q(40,37))*Q(7,12)/144
check('gaussian_tail_coefficient',tailcoeff==Q(17,37)<Q(79,144))
check('lower_truncation_endpoint',Q(79,72)*120**3*11<20**20)
check('hermite_coefficient_bound',6*factorial(10)*3**10<2*10**12)
check('hermite_gaussian_envelope',exp_lower(Q(5),8)>1 and 10**5/exp_lower(Q(5),8)<10**5)
check('lower_poisson_endpoint',16*10**17*120**3<2**360)
# Upper saddle and actual kernel tail.
check('upper_contour_endpoint',48*120**2*11<20**6)
check('exp_minus_sixth_denominator',1/(1+Q(1,6))<=Q(6,7))
check('far_tail_endpoint',14000*120*11<20**6)
D=Q(106037,1474560); H=Q(257,20971520); G=Q(257,1179648)
M=Q(257,256)
check('upper_B_bound',1+Q(1,16*120)+Q(1,8*120**2)<M)
check('D_cross_terms',D==Q(61,960)/48+9*M/128)
check('H_cross_terms',H==9*M/(6144*120))
check('G_cross_terms',G==M/4608)
A0=1+Q(1,16*120)+Q(1,8*120**2)
A4=Q(1,48*120)+D/120**2; A8=H/120**2; B8=G/120**2
check('small_exp_upper',exp_upper(Q(3,8),1)<Q(3,2))
check('derivative_positive_range',Q(192,11)<18)
drift=A0/2-8*A4-3456*A8-3*Q(144,11)**3*B8
check('decreasing_envelope',drift>Q(49,100))
check('cutoff_shift',Q(4,120)<Q(1,5)**2)
check('sqrtpi_lower_from_pi_gt3',Q(12,7)**2<3)
def mills(k,gamma,a):
    ans=1/(2*gamma*a)
    for m in range(1,k+1):
        ans=a**(2*m-1)/(2*gamma)+(2*m-1)*ans/(2*gamma)
    return ans
a=Q(23,10); ga=Q(1,4); gb=Q(11,48)
def ene(v):return 1/exp_lower(v,12)
U=Q(7,12)*(ene(ga*a*a)*(A0*mills(0,ga,a)+A4*mills(2,ga,a)+A8*mills(4,ga,a))+B8*ene(gb*a*a)*mills(4,gb,a))
check('integral_upper',U<Q(1371,10000))
check('escort_probability',Q(1371,10000)+Q(1,1000*120**2)<Q(69,500))
check('normalizer_gt1',3*120-74>0)
check('mean_gap',Q(3,10)*(1-Q(69,500))==Q(1293,5000)>Q(1,4))
check('final_R_constant',2*(Q(1293,5000)-Q(1,4))==Q(43,2500))
values.update(forcing_lower=str(f),central_gap=str(central),majorant_coefficients=list(map(str,[A0,A4,A8,B8])),derivative_reserve=str(drift),tail_integral_upper=str(U))
out={'status':'PASS','checks_count':len(checks),'checks':checks,'values':values,'boundary':'Exact constants, not formal verification of the analytic reductions.'}
p=Path(__file__).resolve().parents[1]/'runs'/'TAIL_CONSTANTS.json';p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(out,indent=2))
print('PASS:',len(checks),'exact comparisons');print(p)
