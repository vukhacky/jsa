"""Independent finite checks of the CK-A distance inequalities and HSP-10 endpoint-error bounds."""
import itertools,json,math
import numpy as np
n=4; N=2**n; points=np.arange(N); coords=np.arange(n);bits=(points[:,None]>>coords)&1
masks=np.arange(2**N,dtype='uint32');all_f=(masks[:,None]>>points)&1
f=all_f[1:-1].astype('int16'); H=np.bitwise_xor.outer(points,points);h=np.array([[int(i).bit_count() for i in row] for row in H],dtype='int16')
edges=f[:,:,None]!=f[:,points[:,None]^(1<<coords)]
s=edges.sum(2);dist=np.full(f.shape,5)
for j in points:dist=np.minimum(dist,np.where(f!=f[:,j,None],h[j,:],5))
assert dist.max()<=4
thresholds=set()
for signs in itertools.product([-1,0,1],repeat=n):
 k=sum(x!=0 for x in signs)
 for j in range(-k+1,k,2):
  fv=((2*bits-1)@signs)>j
  thresholds.add(int(fv.astype('int64')@(1<<points)))
summary={}
for a,q in [([1,1,1,1],2),([1,2,3,4],5)]:
 a=np.array(a,dtype='int64');weight=np.prod(np.where(bits,a,q-a),axis=1);W=q**n
 I=np.zeros(len(f),dtype='int64')
 for i in coords:
  Id=edges[:,bits[:,i]==0,i]@(weight[bits[:,i]==0]//(q-a[i]))
  I+=4*a[i]*(q-a[i])*Id*(W//q)
 P=f@weight;M=W-P;Dplus=(f*dist)@weight;Dminus=((1-f)*dist)@weight
 slack=I-4*(M*Dplus+P*Dminus-P*M)
 assert slack.min()==0
 equality=set(masks[1:-1][slack==0])
 assert equality==thresholds
 summary[str((a.tolist(),q))]={'functions':len(f),'exact_equalities':len(equality),'smallest_positive_slack':int(slack[slack>0].min()),'slack_denominator':int(W*W)}
sigma=np.sqrt(s).mean(axis=1);K=(s*(s-1)).mean(axis=1);out={}
for r in [0,0.25,0.5,0.75,0.9375,0.984375]:
 a=(1+r)/2;p=(1-r)/2;d=math.sqrt(1-r*r);T=(a**(n-h))*(p**h)
 m=(2*f-1)@T;y=np.sqrt(np.maximum(0,1-m*m)).mean(axis=1)/d
 e=y-sigma;two=np.abs(e)-d*np.sqrt(K);one=e-d*np.sqrt(K)/(1+r)
 assert max(two.max(),one.max()) < 2e-13
 out[r]=[float(two.max()),float(one.max())]
print(json.dumps({'CK-A integer verification of distance inequality and equality classification':summary,'HSP10 maximum excess over two-sided and upper bound at six correlations, all 65534 nonconstant functions; floating point':out,'numpy':np.__version__},indent=2))
