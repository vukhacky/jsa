"""Independently check the two ranks and the sharp sorted-group formula."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from fractions import Fraction
import json
from verify_block_formula import minimum_other_groups

def partitions(k, floor=1):
    if k == 0:
        yield ()
    for step in range(floor, k + 1):
        for suffix in partitions(k - step, step):
            yield (step,) + suffix

def classes(d):
    for q in range(d + 1):
        if q % 2:
            for j in range((d - q)//2 + 1):
                for partition in partitions(j):
                    sizes = [2*h + 1 for h in partition]
                    yield q, "balanced", q+1, d-q-2*j, sizes
        if (d-q) % 2:
            for partition in partitions((d-q-1)//2):
                yield q, "unbalanced", q+1, 0, [2*h + 1 for h in partition]

def binary_rank(rows):
    pivots = {}
    for value in rows:
        while value:
            pivot = value.bit_length()
            if pivot not in pivots:
                pivots[pivot] = value
                break
            value ^= pivots[pivot]
    return len(pivots)

def test_class(d, form, core, fixed, block_sizes, extra):
    # Distinct nonzero labels are linearly independent on the disagreement set.
    labels = ([1] if form == "balanced" else [0]) * core
    labels.extend([0] * fixed)
    for j, size in enumerate(block_sizes, 1):
        labels.extend([1<<j] * size)
    native = len(labels)
    threshold = d + d % 2
    for j in range(max(0, threshold - native) + extra):
        labels.append(1 << (len(block_sizes)+1+j))
    n = len(labels)
    other_sizes = ([fixed] if fixed else []) + block_sizes
    r = minimum_other_groups(d,core,other_sizes,extra)
    bound = d+2
    best = {}
    all_coordinates = set(range(n))
    for rest in combinations(range(1,n), threshold-1):
        t = (0,)+rest
        distinct = set(labels[i] for i in t)
        rel = [v^labels[0] for v in distinct]
        reference = len(distinct)-1
        assert binary_rank(rel)==reference
        if d%2:
            key = "relative"
            best[key] = min(best.get(key,bound), reference)
        else:
            assert 0 in labels
            a = binary_rank(distinct)
            b = min((binary_rank(rel+[labels[j]]) for j in all_coordinates.difference(t)),default=bound)
            assert min(a,b) == reference
            best["unbalanced"] = min(best.get("unbalanced",bound),a)
            best["balanced"] = min(best.get("balanced",bound),b)
    assert min(best.values())==r
    return "+".join(sorted(f for f,v in best.items() if v==r)),n

family_tallies=Counter()
strata=Counter()
for d in range(4,11):
    for q,form,core,fixed,other in classes(d):
        strata[d]+=1
        for extra in (0,1,2):
            family,n=test_class(d,form,core,fixed,other,extra)
            family_tallies[family]+=1

direct = json.loads(Path(__file__).with_name('independent_metric_results.json').read_text())
for row in direct:
    d,q=row["d"],row["q"]
    form=row["kind"]
    part=row["partition"]
    fixed=d-q-2*sum(part) if form=="balanced" else 0
    sizes=([fixed] if fixed else [])+[2*h+1 for h in part]
    r=minimum_other_groups(d,q+1,sizes)
    assert Fraction(2**r-1,2**(d-1+r))==Fraction(row['nearest_count'],2**row['ambient'])
print(json.dumps({'algebraic_strata_by_degree':strata,'native_and_extended_cases':sum(family_tallies.values()),
                  'which_extremal_families_attained_minimum':family_tallies,
                  'independent_direct_truth_table_minima_checked':len(direct)},indent=2))
