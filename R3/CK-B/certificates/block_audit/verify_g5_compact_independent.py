"""Independent monotone five-bit catalogue, fixed-coupling replay, endpoints."""
from fractions import Fraction as F
from pathlib import Path
from flint import arb, ctx
import hashlib, json

ctx.prec = 384
BASE = Path(__file__).resolve().parent
SOURCE = BASE.parent / "curvature_audit"
N, SIZE = 5, 32


def Q(v):
    v = F(v)
    return arb(v.numerator)/v.denominator


def fwht(a):
    a = list(a)
    s = 1
    while s < len(a):
        for i in range(0, len(a), 2*s):
            for j in range(s):
                x, y = a[i+j], a[i+j+s]
                a[i+j], a[i+j+s] = x+y, x-y
        s *= 2
    return a


def all_upsets(n):
    size = 1 << n
    full = (1 << size)-1
    up = [sum(1 << y for y in range(size) if y & x == x) for x in range(size)]
    down = [sum(1 << y for y in range(size) if y & x == y) for x in range(size)]
    out = []
    def visit(pos, neg):
        rem = full ^ (pos | neg)
        if not rem:
            out.append(pos)
            return
        x = (rem & -rem).bit_length()-1
        assert not up[x] & neg and not down[x] & pos
        visit(pos | up[x], neg)
        visit(pos, neg | down[x])
    visit(0, 0)
    assert len(out) == len(set(out))
    return out


def evaluate(p, r):
    v = arb(0)
    for c in reversed(p):
        v = v*r+c
    return v/SIZE


def Phi(u):
    return ((1+u)*(1+u).log()+(1-u)*(1-u).log())/2


def chi(u):
    return u-((1+u)*(1+u).log()-(1-u)*(1-u).log())/2


def main():
    cert = json.loads((SOURCE / "all_rho_monotone_g5_compact_certificate.json").read_text())
    catalogues = [all_upsets(n) for n in range(6)]
    counts = list(map(len, catalogues))
    assert counts == [2, 3, 6, 20, 168, 7581]
    balanced = {m for m in catalogues[-1] if m.bit_count() == 16}
    assert len(balanced) == 621
    maps = [[x ^ (((x >> j) ^ (x >> (j+1))) & 1)*((1 << j)+(1 << (j+1)))
             for x in range(SIZE)] for j in range(N-1)]
    def act(m, mp):
        return sum(((m >> mp[x]) & 1) << x for x in range(SIZE))
    todo = set(balanced)
    orbits = []
    while todo:
        rep = min(todo)
        orbit, queue = {rep}, [rep]
        while queue:
            m = queue.pop()
            for mp in maps:
                z = act(m, mp)
                assert z in balanced
                if z not in orbit:
                    orbit.add(z)
                    queue.append(z)
        assert orbit <= todo
        todo -= orbit
        orbits.append(sorted(orbit))
    assert len(orbits) == 16 and orbits == cert["orbits"]
    digest = hashlib.sha256(json.dumps(orbits, separators=(",", ":")).encode()).hexdigest()
    assert digest == cert["orbit_sha256"]
    lookup = {o[0]: o for o in orbits}
    assert len(cert["records"]) == 16
    assert {r["inner"] for r in cert["records"]} == set(lookup)
    total = 0
    minimum = None
    nondictators = 0
    for record in cert["records"]:
        m = record["inner"]
        assert record["orbit_size"] == len(lookup[m])
        truth = [1 if m >> x & 1 else -1 for x in range(SIZE)]
        wh = fwht(truth)
        assert wh[0] == 0 and sum(c*c for c in wh) == SIZE**2
        w = F(sum(wh[1 << j]**2 for j in range(N)), SIZE**2)
        infl = F(sum(s.bit_count()*c*c for s, c in enumerate(wh)), SIZE**2)
        dictator = w == 1
        assert dictator == record["dictator"]
        if dictator:
            assert infl == 1 and sum(c != 0 for c in wh) == 1
            continue
        nondictators += 1
        assert w <= F(53, 64) and infl >= F(11, 8)
        assert w == F(record["W1"]) and infl == F(record["total_influence"])
        levels = [fwht([c if s.bit_count() == k else 0 for s, c in enumerate(wh)])
                  for k in range(N+1)]
        poly = [[levels[k][x] for k in range(N+1)] for x in range(SIZE)]
        assert poly == record["polynomial_numerators"] and record["polynomial_denominator"] == SIZE
        assert all(sum(poly[x]) == SIZE*truth[x] for x in range(SIZE))
        panels = record["panels"]
        assert F(panels[0]["lo"]) == F(1, 8) and F(panels[-1]["hi"]) == F(99, 100)
        assert all(F(a["hi"]) == F(b["lo"]) for a, b in zip(panels, panels[1:]))
        for row in panels:
            lo, hi = F(row["lo"]), F(row["hi"])
            assert F(1, 8) <= lo < hi <= F(99, 100)
            pairs = row["pairs"]
            assert len(pairs) == 16 and all(len(p) == 2 for p in pairs)
            assert sorted(x for p in pairs for x in p) == list(range(SIZE))
            r = Q(lo).union(Q(hi))
            u = [evaluate(p, r) for p in poly]
            assert all(-1 < v < 1 for v in u)
            gap = Phi(r)-sum(Phi(v) for v in u)/SIZE
            cost = arb(0)
            for x, y in pairs:
                if all(a == -b for a, b in zip(poly[x], poly[y])):
                    continue
                cost += abs(chi(u[x])+chi(u[y]))/SIZE
            margin = r/r.atanh()*gap-cost
            assert margin > 0
            low = margin.lower()
            if minimum is None or low < minimum:
                minimum = low
            total += 1
    assert nondictators == 15 and total == cert["total_panels"] == 8811
    R, w, c = F(1, 8), F(53, 64), F(15, 8)
    v, m2 = w+(1-w)*R*R, c*c*R*R
    low_margin = (1-R*R)*(F(1, 2)-v/2-m2*v/(12*(1-m2)))-c*R*v/3
    assert low_margin == F(8352649, 579862528) > 0
    eps = Q(F(1, 200))
    h = lambda p: -p*p.log()-(1-p)*(1-p).log()
    high_margin = Q(F(11, 8))*(1-eps)**4-5*h(eps)/h(5*eps)
    assert high_margin > Q(F(1374, 1000000))
    report = {"status": "PASS: independent full monotone-five-bit certificate replay",
              "precision_bits": ctx.prec, "monotone_counts_by_poset_DFS": counts,
              "balanced_count": len(balanced), "orbits_by_adjacent_swap_BFS": len(orbits),
              "orbit_sha256": digest, "nondictator_orbits": nondictators,
              "rational_panels_checked": total, "minimum_compact_margin": str(minimum),
              "exact_low_rho_coefficient": str(low_margin), "high_rho_endpoint_margin": str(high_margin),
              "scope": "Complete monotone arity-five compact replay plus endpoint constants; the extension to nonmonotone inners requires the separately proved convex compression argument."}
    (BASE / "g5_compact_independent_certificate.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
