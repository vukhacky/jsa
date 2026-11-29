"""Exact pointwise reflection checks for a tilted pilot subspace."""
from fractions import Fraction as Q
import json


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def minimum_tilted_solution(response, second_row, tilt):
    """The first pilot row is e1. Free coordinates are 2, 3 and 4."""
    y1, y2 = response
    first = y1
    last = tilt * y1
    free_row = second_row[1:4]
    required = y2 - second_row[0] * first - second_row[-1] * last
    scale = Q(required, dot(free_row, free_row))
    return (first, *(scale * val for val in free_row), last)


rows = [(2, 1, -1, 2, 3), (-1, 0, 2, 1, 1), (3, 1, 0, -2, -4)]
tilts = [Q(-7, 3), Q(-1), Q(0), Q(1, 2), Q(2)]
responses = [(Q(1), Q(3)), (Q(-1, 2), Q(2)), (Q(0), Q(4))]
count = 0
strict = 0
for row in rows:
    for tilt in tilts:
        for yi in responses:
            out = minimum_tilted_solution(yi, row, tilt)
            reflected_rows = row[:-1] + (-row[-1],)
            reflected_out = minimum_tilted_solution(yi, reflected_rows, tilt)
            paired = reflected_out[:-1] + (-reflected_out[-1],)
            aligned = minimum_tilted_solution(yi, row, Q(0))
            mean = tuple((a+b)/2 for a,b in zip(out,paired))
            assert out[0] == paired[0] == yi[0]
            assert dot(row,out) == dot(row,paired) == yi[1]
            assert mean == aligned
            discrepancy = (dot(out,out) + dot(paired,paired))/2 - dot(aligned,aligned)
            expected = dot(tuple(a-b for a,b in zip(out,paired)),tuple(a-b for a,b in zip(out,paired)))/4
            assert discrepancy == expected and discrepancy >= 0
            count += 1
            strict += int(discrepancy > 0)
print(json.dumps({'dimension':5,'n':2,'r':1,'q':4,'cases':count,
                  'strict_jensen_improvements':strict,'arithmetic':'exact rational',
                  'tested':'reflection preserves interpolation, cancels tilt, and satisfies quadratic midpoint identity'},indent=2))
