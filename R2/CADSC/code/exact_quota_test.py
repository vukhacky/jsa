"""Independent exact comparison on tiny integral quota supports, with ties and nonzero dual prices."""
from fractions import Fraction as F
from itertools import product
from random import Random
import json
from pathlib import Path
rng=Random(783490); groups=(0,0,0,1,1,1)
trials=0; flat=0
for _ in range(120):
    capacity=[rng.randint(1,3) for _ in groups]
    quota=[rng.randrange(1,sum(capacity[i] for i,g in enumerate(groups) if g==k)+1) for k in range(2)]
    prices=[F(rng.randrange(7),rng.randrange(1,5)) for _ in range(2)]
    resource=[[rng.randrange(4) for _ in groups] for _ in prices]
    profit=[rng.randrange(8) for _ in groups]
    reduced=[profit[j]-sum(prices[k]*resource[k][j] for k in range(2)) for j in range(len(groups))]
    if len(set(reduced))<len(groups):flat+=1
    exact=max(sum(z[j]*reduced[j] for j in range(len(groups))) for z in product(*(range(c+1) for c in capacity)) if all(sum(z[j] for j,g in enumerate(groups) if g==k)==quota[k] for k in range(2)))
    greedy=F(0)
    for k in range(2):
        missing=quota[k]
        for j in sorted((j for j,g in enumerate(groups) if g==k),key=lambda j:reduced[j],reverse=True):
            take=min(missing,capacity[j]);greedy+=take*reduced[j];missing-=take
        assert missing==0
    assert greedy==exact
    trials+=1
out={'seed':783490,'cases':trials,'cases_with_a_tie':flat,'all_fractional_price_support_checks_passed':True}
Path(__file__).with_name('quota_oracle_exact.json').write_text(json.dumps(out,indent=2)+'\n')
