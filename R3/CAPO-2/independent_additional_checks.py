from math import comb
import mpmath as mp
mp.mp.dps=70
# independent quadrature for paper's inverse Gaussian example
t0=mp.mpf('0.242935');m=mp.mpf('0.5')
def Dc(t,c):
 ss=mp.sqrt(2*c-9); phi=mp.atan(3/ss)
 return -2*mp.log(mp.cos(phi+ss*t/2)/mp.cos(phi))/c-3*t/c
d6,dx,d9=Dc(t0,6),1-mp.sqrt(1-2*t0)-t0,Dc(t0,9)
print('IG D6, D, D9, width/D, Tb(H)',*[mp.nstr(x,18) for x in (d6,dx,d9,(d9-d6)/dx,mp.quad(lambda u:1/(1+3*u+mp.mpf('4.5')*u*u),[0,m]))])
for c in (mp.mpf(-3)/2,mp.mpf(-4)/5):
 nu=-2/c;n=int(mp.floor(nu))+2;v1=mp.mpf(1)/3;v0=mp.mpf(1)
 J=mp.matrix(n,n)
 for i in range(n):
  J[i,i]=i*v1
  if i:
   J[i,i-1]=J[i-1,i]=mp.sqrt(i*v0*(1+(i-1)*c/2))
 # first n moment norms, and 2n coefficient via formal Taylor coefficients
 rr=mp.sqrt(v1**2+4*v0/nu); pp=(1-v1/rr)/2
 def Mc(t):return mp.exp(-nu*pp*rr*t)*(1-pp+pp*mp.exp(rr*t))**nu
 Hn=mp.factorial(n)*v0**n*mp.fprod(1+j*c/2 for j in range(n))
 A=-Hn/mp.factorial(2*n)
 moments=mp.taylor(Mc,0,2*n)
 for k in range(2*n):
  assert abs(moments[k]*mp.factorial(k)-(J**k)[0,0])<mp.mpf('1e-55')
 assert abs((J**(2*n))[0,0]-moments[-1]*mp.factorial(2*n)+Hn)<mp.mpf('1e-54')
 print('Jacobi at c=',mp.nstr(c,5),'n=',n,'matches through',2*n-1,'first discrepancy',mp.nstr(-Hn,15),'A',mp.nstr(A,15))
