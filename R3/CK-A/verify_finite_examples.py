"""Independent exact checks of finite cases; these checks do not prove the general theorems."""
from itertools import combinations, product
from collections import Counter
from fractions import Fraction
from math import comb
from json import dumps

def signed_majorities(n):
    masks = []
    for size in range(1,n+1,2):
        for indices in combinations(range(n),size):
            coords = sum(1<<i for i in indices)
            for signs in product((0,1),repeat=size):
                flips = sum(s<<i for i,s in zip(indices,signs))
                masks.append(sum(1<<x for x in range(1<<n) if 2*((x^flips)&coords).bit_count()>size))
    return set(masks)

def all_thresholds(n):
    return {sum(1<<x for x in range(1<<n) if (x&J).bit_count()>=k)
            for J in range(1, 1<<n) for k in range(1,J.bit_count()+1)}

def face_data(n,mask):
    vertices=range(1<<n)
    signs=[mask>>x&1 for x in vertices]
    sens=[sum(signs[x]!=signs[x^1<<i] for i in range(n)) for x in vertices]
    radii=[min((x^y).bit_count() for y in vertices if signs[y]!=signs[x]) for x in vertices]
    return signs,sens,radii

def check_small(n):
    size=1<<n; count_balanced=count_increasing=0; maj=signed_majorities(n); thresholds=all_thresholds(n)
    for mask in range(1,(1<<size)-1):
        balanced=mask.bit_count()*2==size
        bits=[mask>>x&1 for x in range(size)]
        increasing=all(bits[x]<=bits[x|1<<i] for x in range(size) for i in range(n))
        if not (balanced or increasing): continue
        signs,sens,radii=face_data(n,mask)
        if balanced:
            count_balanced+=1
            deficit=sum(sens)-2*sum(radii)+size
            assert deficit>=0 and ((deficit==0)==(mask in maj))
        if increasing:
            count_increasing+=1
            pairs=[(sens[x],sens[x^1<<i]) for x in range(size) if signs[x]==0 for i in range(n) if signs[x^1<<i]]
            ratio=len({Fraction(b,a) for a,b in pairs})==1
            diff=len({b-a for a,b in pairs})==1
            assert ratio==diff==(mask in thresholds)
    return {'dimension':n,'balanced':count_balanced,'equality_majorities':len(maj),'increasing_nonconstant':count_increasing,'thresholds':len(thresholds)}

def eight():
    n=8; size=1<<n
    positive=lambda x:(x&15).bit_count()+bool(x&48)+bool(x&192)>=4
    F=sum(1<<x for x in range(size) if positive(x))
    f=F ^ (1<<(1+2+16+64)) ^ (1<<(1+4+16+64))
    _,sf,rf=face_data(n,f); majority=signed_majorities(n)
    values=[Fraction(sum(sf),size),Fraction(sum(rf),size),Fraction(sum(sf)-2*sum(rf)+size,size),Fraction(min((f^M).bit_count() for M in majority),size)]
    assert values==[Fraction(17,8),Fraction(187,128),Fraction(13,64),Fraction(7,64)]
    assert Counter(rf)=={1:158,2:79,3:18,4:1} and Counter(face_data(n,F)[2])=={1:155,2:81,3:19,4:1}
    return {'signed_majorities_tested':len(majority),'influence_radius_deficit_distance':list(map(str,values)),'radius_histogram':dict(Counter(rf))}
if __name__=='__main__':
    print(dumps({'small':[check_small(n) for n in range(1,5)],'eight':eight()},indent=2))
