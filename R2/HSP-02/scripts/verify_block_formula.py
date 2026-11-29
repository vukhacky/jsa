"""Check the sorted-block distance against independently enumerated truth tables.

Run once after verify_fourier.py. Uses only the standard library.
"""
from fractions import Fraction
from pathlib import Path
import json


def minimum_other_groups(degree, distinguished_size, sizes, added_singletons=0):
    threshold = degree + degree % 2
    remaining = threshold - distinguished_size
    native_dimension = distinguished_size + sum(sizes)
    extended = list(sizes) + [1] * (max(0, threshold - native_dimension) + added_singletons)
    for count, size in enumerate(sorted(extended, reverse=True)):
        if remaining <= 0:
            return count
        remaining -= size
    assert remaining <= 0
    return len(extended)


def recorded_cases():
    path = Path(__file__).with_name("finite_checks.json")
    return json.loads(path.read_text())["canonical_distance_cases"]


def verify():
    checks = []
    for degree, cases in recorded_cases().items():
        d = int(degree)
        for case in cases:
            if case["balanced"]:
                center_size = case["q"] + 1
                groups = ([case["fixed"]] if case["fixed"] else []) + list(case["other_blocks"])
            else:
                center_size = case["fixed"]
                groups = list(case["other_blocks"])
            r = minimum_other_groups(d, center_size, groups)
            calculated = Fraction(2**r - 1, 2**(d - 1 + r))
            assert calculated == Fraction(case["distance"]), (case, calculated)
            for extra in [1, 2, 5, 20]:
                assert minimum_other_groups(d, center_size, groups, extra) == r
            checks.append(dict(degree=d, q=case["q"], balanced=case["balanced"],
                               center_size=center_size, other_sizes=groups,
                               distance=str(calculated), rank=r))
    return {"truth_table_cases":len(checks), "additional_dummy_counts":[1,2,5,20],
            "cases":checks}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
