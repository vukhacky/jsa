"""Exact finite-support tests of the two reference identifications in HSP-01."""
from fractions import Fraction as Q
from itertools import combinations, product
import json

laws = cases = 0
for counts in product(range(1,5), repeat=3):
    probs=[Q(v,sum(counts)) for v in counts]
    for vals in combinations((-4,-1,0,2,7), 3):
        laws+=1
        for i,gap in enumerate([vals[1]-vals[0], vals[2]-vals[1]]):
            x=Q(vals[i]+vals[i+1],2)
            cdf=sum(p for v,p in zip(vals,probs) if v<=x)
            survival=sum(p for v,p in zip(vals,probs) if v>=x)
            # The squared partitionwise terms represent the same nonnegative root.
            assert (gap**2)*cdf*(1-cdf)==(gap**2)*survival*(1-survival)
        cumul=[sum(probs[:i+1]) for i in range(3)]
        for t in sorted(set([Q(1,7),Q(1,2),Q(6,7)]+cumul[:-1])):
            points=sorted(set(map(Q,vals))|{Q(x+y,2) for x,y in zip(vals,vals[1:])})
            def loss(c):
                return sum(p*(t*max(0,v-c)+(1-t)*max(0,c-v)) for p,v in zip(probs,vals))
            vals_loss=[loss(c) for c in points]
            best=min(vals_loss)
            for c,l in zip(points,vals_loss):
                quantile=(sum(p for p,v in zip(probs,vals) if v<c)<=t<=sum(p for p,v in zip(probs,vals) if v<=c))
                assert (l==best)==quantile
            integrated=sum((b-a)*min(t*(1-u),(1-t)*u) for a,b,u in zip(vals,vals[1:],cumul))
            assert integrated==best
            cases+=1
print(json.dumps({'three_atom_laws':laws,'loss_minimizer_and_integral_checks':cases,'includes_nonunique_quantiles':True},indent=2))
