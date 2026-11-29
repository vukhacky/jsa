#!/usr/bin/env python3
"""Independent cover-move catalogue and full final-certificate Arb replay."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
from flint import arb,ctx
ctx.prec=384
BASE=Path(__file__).resolve().parent
source=BASE.parent/'curvature_audit/all_rho_shifted_g7_certificate.json'
N=7;SIZE=1<<N
def Q(v):
    v=F(v);return arb(v.numerator)/v.denominator
def fwht(a):
    a=a.copy();stride=1
    while stride<len(a):
        for offset in range(0,len(a),2*stride):
            for j in range(stride):
                v,w=a[offset+j],a[offset+j+stride]
                a[offset+j],a[offset+j+stride]=v+w,v-w
        stride*=2
    return a
def catalogue(n):
    size=1<<n;full=(1<<size)-1
    # Build the order from elementary Boolean upward moves and left shifts,
    # without using prefix inequalities from the generator under audit.
    closures=[]
    for x in range(size):
        reached={x};todo=[x]
        while todo:
            z=todo.pop();neighbors=[]
            for i in range(n):
                if not (z>>i)&1:
                    neighbors.append(z|(1<<i))
                    for j in range(i+1,n):
                        if (z>>j)&1:neighbors.append(z^(1<<i)^(1<<j))
            for y in neighbors:
                if y not in reached:reached.add(y);todo.append(y)
        closures.append(sum(1<<z for z in reached))
    lower=[sum(1<<y for y in range(size) if (closures[y]>>x)&1) for x in range(size)]
    result=[];nodes=0
    def visit(wins,losses):
        nonlocal nodes
        nodes+=1
        if wins.bit_count()>size//2 or losses.bit_count()>size//2:return
        if wins.bit_count()==size//2:result.append(wins);return
        if losses.bit_count()==size//2:result.append(full^losses);return
        free=full^(wins|losses)
        # Different branch rule from the certificate generator.
        x=(free&-free).bit_length()-1
        assert not closures[x]&losses and not lower[x]&wins
        visit(wins|closures[x],losses)
        visit(wins,losses|lower[x])
    visit(0,0)
    assert len(result)==len(set(result))
    return sorted(result),nodes
def h(q):return -q*q.log()-(1-q)*(1-q).log()
def low_constant(R,w):
    cap=F(35,16);v=w+(1-w)*R*R;m2=cap*cap*R*R
    assert 0<R<1/cap
    return (1-R*R)*(F(1,2)-v/2-m2*v/(12*(1-m2)))-cap*R*v/3

start=time.monotonic()
cert=json.loads(source.read_text())
six,sixnodes=catalogue(6);cat,nodes=catalogue(7)
assert len(six)==41 and len(cat)==1007 and cat==cert['catalogue']
digest=hashlib.sha256(json.dumps(cat,separators=(',',':')).encode()).hexdigest()
assert digest==cert['catalogue_sha256']
def dual(mask):return sum((1-((mask>>(SIZE-1-x))&1))<<x for x in range(SIZE))
todo=set(cat);orbits=[]
while todo:
    m=min(todo);o={m,dual(m)};assert o<=todo
    todo-=o;orbits.append(sorted(o))
assert len(orbits)==571 and [row['dual_orbit'] for row in cert['records']]==orbits
assert low_constant(F(1,32),F(967,1024))==F(6599732773489,1120638571905024)
print(json.dumps({'catalogue':'PASS','count':len(cat),'independent_DFS_nodes':nodes,'orbits':len(orbits)}),flush=True)
total=0;global_low=None;skipped=0;dictators=0
for serial,(orbit,row) in enumerate(zip(orbits,cert['records'])):
    mask=orbit[0];assert row['inner']==mask
    truth=[2*((mask>>x)&1)-1 for x in range(SIZE)]
    raw=fwht(truth)
    assert raw[0]==0 and sum(c*c for c in raw)==SIZE*SIZE
    w=F(sum(raw[1<<i]**2 for i in range(N)),SIZE*SIZE)
    influence=F(sum(k.bit_count()*a*a for k,a in enumerate(raw)),SIZE*SIZE)
    essential=sum(any(truth[x]!=truth[x^(1<<i)] for x in range(SIZE)) for i in range(N))
    if row['dictator']:
        assert w==1 and influence==1 and essential==1;dictators+=1;continue
    assert w<=F(967,1024) and influence>=F(37,32)
    assert F(row['W1'])==w and F(row['total_influence'])==influence
    assert essential==row['essential_arity']
    if 'covered_by' in row:
        assert essential<=5;skipped+=1;continue
    panels=row['panels'];R=F(row.get('low_rho_endpoint',panels[0][0]))
    low=low_constant(R,w);assert low>0
    if 'low_margin_coefficient' in row:assert F(row['low_margin_coefficient'])==low
    eps=F(row['high_epsilon_endpoint']);assert 0<essential*eps<F(1,2)
    high=Q(influence)*(1-Q(eps))**(essential-1)-essential*h(Q(eps))/h(essential*Q(eps))
    assert high>0
    end=1-2*eps
    assert F(row['compact_endpoint'])==end
    assert F(panels[0][0])==R and F(panels[-1][1])==end
    assert all(F(a[1])==F(b[0]) for a,b in zip(panels,panels[1:]))
    # Rebuild every distance count from the truth table.
    counts=[]
    for x in range(SIZE):
        a=[0]*(N+1)
        for y in range(SIZE):
            if truth[x]!=truth[y]:a[(x^y).bit_count()]+=1
        assert a[0]==0 and sum(a)==SIZE//2
        counts.append(tuple(a))
    assert [list(a) for a in counts]==row['error_distance_counts']
    types=sorted(set(counts));lookup={v:i for i,v in enumerate(types)}
    ids=[lookup[v] for v in counts];multiplicities=Counter(ids)
    # Independent polynomial construction used only for exact midpoint pairing.
    levels=[fwht([a if k.bit_count()==d else 0 for k,a in enumerate(raw)]) for d in range(N+1)]
    poly=[[levels[d][x] for d in range(N+1)] for x in range(SIZE)]
    assert all(sum(v)==SIZE*f for v,f in zip(poly,truth))
    for a,b,_ in panels:
        lo,hi=F(a),F(b);assert R<=lo<hi<=end
        mid=(lo+hi)/2;an,bn=mid.numerator,mid.denominator
        basis=[an**d*bn**(N-d) for d in range(N+1)]
        nums=[sum(v*w for v,w in zip(pol,basis)) for pol in poly]
        order=sorted(range(SIZE),key=lambda x:nums[x])
        pairs=[(order[j],order[-1-j]) for j in range(SIZE//2)]
        assert sorted(x for pair in pairs for x in pair)==list(range(SIZE))
        rr=Q(lo).union(Q(hi));ep=(1-rr)/2;stay=(1+rr)/2
        # Positive error-polynomial enclosure, retaining every exact coefficient.
        epowers=[arb(1)];spowers=[arb(1)]
        for d in range(N):epowers.append(epowers[-1]*ep);spowers.append(spowers[-1]*stay)
        kernels=[spowers[N-d]*epowers[d] for d in range(N+1)]
        probs=[sum(c*k for c,k in zip(t,kernels)) for t in types]
        assert all(0<q<1 for q in probs)
        entropies=[h(q) for q in probs]
        gap=sum(multiplicities[i]*entropies[i] for i in multiplicities)/SIZE-h(ep)
        logs=[(1-arb(2).log())*(1-2*q)+q*q.log()-(1-q)*(1-q).log() for q in probs]
        cost=arb(0)
        for x,y in pairs:
            if truth[x]==-truth[y] and ids[x]==ids[y]:continue
            cost+=abs(truth[x]*logs[ids[x]]+truth[y]*logs[ids[y]])/SIZE
        margin=rr/rr.atanh()*gap-cost
        assert margin>0,(serial,str(lo),str(hi),str(margin))
        lower=margin.lower()
        if global_low is None or lower<global_low:global_low=lower
        total+=1
    if serial%25==0:
        print(json.dumps({'completed_orbits':serial+1,'panels':total,'elapsed_seconds':round(time.monotonic()-start,2)}),flush=True)
assert total==cert['total_compact_panels']==250250
result={'status':'PASS_INDEPENDENT_FULL_ARITY7_CERTIFICATE',
        'precision_bits':ctx.prec,'catalogue_built_from_elementary_moves':len(cat),
        'six_bit_crosscheck':len(six),'independent_DFS_nodes':nodes,
        'catalogue_sha256':digest,'dual_orbits':len(orbits),
        'dictator_orbits':dictators,'arity_five_dependency_orbits':skipped,
        'all_final_certificate_panels_replayed':total,
        'minimum_replayed_margin':str(global_low),
        'elapsed_seconds':time.monotonic()-start,
        'scope':'Complete exact catalogue, every analytic endpoint, every closed rational panel; arbitrary inner/outer conclusion additionally uses audited convex compression.'}
(BASE/'g7_independent_certificate.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
