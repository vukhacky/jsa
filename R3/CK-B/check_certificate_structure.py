# Portable path adapter; mathematical audit logic unchanged.
from pathlib import Path
from fractions import Fraction as F
from itertools import permutations
import hashlib,json
root=Path(__file__).resolve().parent
arc=root
def digest(obj):return hashlib.sha256(json.dumps(obj,separators=(',',':')).encode()).hexdigest()
def catalogue(n,shifted,balanced):
    size=1<<n;full=(1<<size)-1
    def leq(x,y):
        if not shifted:return x&y==x
        return all((x&((1<<j)-1)).bit_count()<=(y&((1<<j)-1)).bit_count() for j in range(1,n+1))
    up=[sum(1<<y for y in range(size) if leq(x,y)) for x in range(size)]
    down=[sum(1<<y for y in range(size) if leq(y,x)) for x in range(size)]
    out=[]
    def rec(pos,neg):
        if balanced:
            if pos.bit_count()>size//2 or neg.bit_count()>size//2:return
            if pos.bit_count()==size//2:out.append(pos);return
            if neg.bit_count()==size//2:out.append(full^neg);return
        rem=full^(pos|neg)
        if not rem:out.append(pos);return
        x=rem.bit_length()-1
        assert not(up[x]&neg or down[x]&pos)
        rec(pos|up[x],neg);rec(pos,neg|down[x])
    rec(0,0)
    assert len(out)==len(set(out))
    return sorted(out)
def fwht(a):
    a=list(a);n=len(a);s=1
    while s<n:
        for k in range(0,n,2*s):
            for j in range(s):a[k+j],a[k+j+s]=a[k+j]+a[k+j+s],a[k+j]-a[k+j+s]
        s*=2
    return a
seven=json.loads((arc/'certificates/curvature_audit/all_rho_shifted_g7_certificate.json').read_text())
five=json.loads((arc/'certificates/curvature_audit/all_rho_monotone_g5_compact_certificate.json').read_text())
cat7=catalogue(7,True,True);cat6=catalogue(6,True,True)
assert len(cat7)==1007 and len(cat6)==41 and cat7==seven['catalogue']
assert digest(cat7)==seven['catalogue_sha256']=='7337045434a4089973c151add2ddaf899d5ee80157d1a849056d19d3360a3700'
def dual(m):return sum((1-((m>>(127-x))&1))<<x for x in range(128))
todo=set(cat7);orbits7=[]
while todo:
    m=min(todo);o=sorted({m,dual(m)});assert set(o)<=todo;todo-=set(o);orbits7.append(o)
assert len(orbits7)==571 and orbits7==[r['dual_orbit'] for r in seven['records']]
counts={'dictator':0,'dependency_le5':0,'middle':0};panels7=0
for row in seven['records']:
    m=row['inner'];truth=[2*((m>>x)&1)-1 for x in range(128)];raw=fwht(truth)
    W=F(sum(raw[1<<i]**2 for i in range(7)),128**2)
    I=F(sum(i.bit_count()*r*r for i,r in enumerate(raw)),128**2)
    ess=sum(any(truth[x]!=truth[x^(1<<i)] for x in range(128)) for i in range(7))
    if row['dictator']:
        assert W==I==1 and ess==1;counts['dictator']+=1;continue
    assert W==F(row['W1'])<=F(967,1024) and I==F(row['total_influence'])>=F(37,32)
    assert ess==row['essential_arity']
    if 'covered_by' in row:
        assert ess<=5;counts['dependency_le5']+=1;continue
    counts['middle']+=1
    for x in range(128):
        expected=[0]*8
        for y in range(128):
            if truth[y]!=truth[x]:expected[(x^y).bit_count()]+=1
        assert expected==row['error_distance_counts'][x]
    p=row['panels'];end=1-2*F(row['high_epsilon_endpoint'])
    assert F(p[0][0])==F(row.get('low_rho_endpoint',p[0][0])) and F(p[-1][1])==end==F(row['compact_endpoint'])
    last=F(p[0][0])
    R=last;v=W+(1-W)*R*R;m2=F(35,16)**2*R*R
    low=(1-R*R)*(F(1,2)-v/2-m2*v/(12*(1-m2)))-F(35,16)*R*v/3
    assert 0<R<F(16,35) and low>0
    for a,b,_ in p:
        a,b=F(a),F(b);assert a==last and a<b<=end;last=b
    panels7+=len(p)
assert counts=={'dictator':1,'dependency_le5':6,'middle':564} and panels7==250250==seven['total_compact_panels']
cat5=catalogue(5,False,False);balanced={m for m in cat5 if m.bit_count()==16}
assert len(cat5)==7581 and len(balanced)==621
maps=[]
for p in permutations(range(5)):
    maps.append([sum(((x>>p[i])&1)<<i for i in range(5)) for x in range(32)])
todo=set(balanced);orbits5=[]
while todo:
    m=min(todo);o=sorted({sum(((m>>mp[x])&1)<<x for x in range(32)) for mp in maps})
    assert set(o)<=todo;todo-=set(o);orbits5.append(o)
assert orbits5==five['orbits'] and len(orbits5)==16 and digest(orbits5)==five['orbit_sha256']
panels5=0
for row in five['records']:
    truth=[2*((row['inner']>>x)&1)-1 for x in range(32)];raw=fwht(truth)
    W=F(sum(raw[1<<i]**2 for i in range(5)),1024)
    I=F(sum(i.bit_count()*r*r for i,r in enumerate(raw)),1024)
    if row['dictator']:assert W==I==1;continue
    assert W==F(row['W1'])<=F(53,64) and I==F(row['total_influence'])>=F(11,8)
    p=row['panels'];last=F(1,8)
    for v in p:
        a,b=F(v['lo']),F(v['hi']);assert a==last and a<b<=F(99,100);last=b
        assert sorted(x for pair in v['pairs'] for x in pair)==list(range(32))
    assert last==F(99,100);panels5+=len(p)
assert panels5==8811==five['total_panels']
manifest={line[66:]:line[:64] for line in (arc/'BASELINE_MANIFEST.sha256').read_text().splitlines() if line}
paths=[p for p in arc.rglob('*') if p.is_file() and (str(p.relative_to(arc)).startswith('certificates/') or p.name in ('g5_run.log','g7_run.log','requirements-core.txt'))]
filehashes={str(p.relative_to(arc)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
assert all(manifest[k]==v for k,v in filehashes.items())
result={'scope':'Exact catalogue/count/statistics/distance-count/panel-coverage/hash audit only; no new Arb positivity replay.','catalogue7_count':len(cat7),'catalogue6_count':len(cat6),'catalogue7_sha256':digest(cat7),'dual7_counts':counts,'panels7_exact_coverage':panels7,'monotone5_count':len(cat5),'balanced5_count':len(balanced),'permutation5_orbits':len(orbits5),'orbit5_sha256':digest(orbits5),'panels5_exact_coverage_and_pairings':panels5,'manifest_hashes_match':filehashes}
(root/'structure_results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
