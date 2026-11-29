"""Check the upper-band distance formula by true-table Hamming search.

Uses integer bit masks for complete truth tables. The direct minimization
enumerates all templates and their input/output signs, and includes every
choice of distinguished coordinate, not just the one selected by f.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
import json

def partitions(m,lo=1):
    if m==0:yield ();return
    for h in range(lo,m+1):
        for w in partitions(m-h,h):yield (h,)+w

@lru_cache(None)
def cube(n):
    allbits=(1<<(1<<n))-1
    pos=tuple(sum(1<<x for x in range(1<<n) if ((x>>j)&1)) for j in range(n))
    return allbits,pos

def constrained(n,fixed,blocks):
    whole,pos=cube(n);v=whole
    for i in fixed:v&=pos[i]
    for block in blocks:
        for j in block[1:]:v&=whole^(pos[j]^pos[block[0]])
    return v

def models(d,n):
    whole,pos=cube(n)
    # Emit (family, points where function is +1) for both output signs.
    def right_sides(T,ref=None):
        rows=[pos[j] if ref is None else (pos[j]^pos[ref]) for j in T if j!=ref]
        masks=[whole]
        for row in rows:masks=[x&y for x in masks for y in (row,whole^row)]
        return masks
    if d%2:
        for T in combinations(range(n),d+1):
            for B in right_sides(T,T[0]):
                for j in T:
                    F=pos[j]^B
                    yield 'relative',F;yield 'relative',whole^F
    else:
        for T in combinations(range(n),d):
            for B in right_sides(T):
                for j in T:
                    F=pos[j]^B
                    yield 'all-fixed',F;yield 'all-fixed',whole^F
            for D in right_sides(T,T[0]):
                for a in set(range(n))-set(T):
                    for B in (D&pos[a],D&(whole^pos[a])):
                        for j in T:
                            F=pos[j]^B
                            yield 'relative-plus-fixed',F;yield 'relative-plus-fixed',whole^F

def partition_candidates(d):
    for q in range(d+1):
        if q%2:
            for j in range((d-q)//2+1):
                for part in partitions(j):
                    fixed=list(range(q+1,q+1+d-q-2*j))
                    block=[tuple(range(q+1))];offset=q+1+len(fixed)
                    for h in part:
                        block.append(tuple(range(offset,offset+2*h+1)));offset+=2*h+1
                    yield q,'balanced',part,fixed,block,offset
        if (d-q)%2:
            for part in partitions((d-q-1)//2):
                fixed=list(range(q+1));block=[];offset=q+1
                for h in part:
                    block.append(tuple(range(offset,offset+2*h+1)));offset+=2*h+1
                yield q,'unbalanced',part,fixed,block,offset

def rank(rows):
    basis={}
    for x in rows:
        while x:
            lead=x.bit_length()
            if lead not in basis:basis[lead]=x;break
            x^=basis[lead]
    return len(basis)

def predicted(d,n,fixed,blocks):
    labels=[None]*n
    for i in fixed:labels[i]=0
    for k,block in enumerate(blocks):
        for i in block:labels[i]=1<<k
    k=len(blocks)
    for i in range(n):
        if labels[i] is None:labels[i]=1<<k;k+=1
    vals=defaultdict(list)
    for choose in combinations(range(1,n),d if d%2 else d-1):
        T=(0,)+choose;D=[labels[j]^labels[0] for j in T]
        if d%2:vals['relative'].append(rank(D))
        else:
            vals['all-fixed'].append(rank([labels[j] for j in T]))
            for j in set(range(n))-set(T):
                vals['relative-plus-fixed'].append(rank(D+[labels[j]]))
    return {k:min(v) for k,v in vals.items()}

def main():
    result=[]
    for d in (4,5,6):
        by_n=defaultdict(list)
        for q,kind,part,fixed,blocks,true_n in partition_candidates(d):
            n=max(d+1,true_n)
            for ambient in set([n,n+1]) if d<=5 else [n]:
                a=constrained(ambient,fixed,blocks);whole,pos=cube(ambient)
                f=pos[0]^a
                by_n[ambient].append((dict(d=d,q=q,kind=kind,partition=part,ambient=ambient),f,
                                  predicted(d,ambient,fixed,blocks)))
        for n,ff in by_n.items():
            low=[defaultdict(lambda:1<<n) for x in ff]
            for k,F in models(d,n):
                for i,(_,f,_) in enumerate(ff):
                    hd=(F^f).bit_count()
                    if hd<low[i][k]:low[i][k]=hd
            for (rec,f,rr),ll in zip(ff,low):
                # An unaligned family member can theoretically beat the
                # aligned candidate *within a single family*, so compare
                # the actual global minimum as claimed by the theorem.
                pred_count=min((1<<(n-d+1))-(1<<(n-d+1-t)) if t<=n-d+1 else
                               (2**(n-d+1))*(1-2.**(-t)) for t in rr.values())
                obs=min(ll.values())
                assert pred_count==obs,(rec,rr,ll,pred_count)
                k=(d if d%2 else d-1)-rec['q']
                assert min(rr.values())<=k
                rec.update(ranks=rr,hamming_counts=dict(ll),nearest_count=obs,deficit=k)
                result.append(rec)
    target=Path(__file__).with_name('independent_metric_results.json')
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(len(result),'strata/ambient checks; all pass')
if __name__=='__main__':main()
