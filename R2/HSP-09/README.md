# HSP-09 · Boolean lifting and finite-dimensional approximation for Hellinger noise curves

Computational supplement for manuscript v2.

## Scope

The coded-lift program tests parity constructions using fixed seeds and enumerates balanced monotone functions through five bits. The odd-lift program checks 40 stability identities and 1,566 threshold-energy inequalities. Its independent counterpart enumerates 19 complete truth tables containing 43,416 input rows, checks 114 noise comparisons, and tests 8,239 marginal-energy inequalities across 1,031 dyadic thresholds. The asymptotic lifting rate is proved analytically.

## Requirements

Python 3.10 or later, standard library only. Tested with Python 3.12.14.

## Replay

From this directory run

```sh
sh run_checks.sh
```

The runner uses the interpreter named by `PYTHON`, or `python3` by default. Use standard Python with assertions enabled. It runs the programs in a temporary directory and compares each generated file with the corresponding original in `reference/`. A successful run prints the names of every matched file. To retain the regenerated outputs, pass a destination directory, for example `sh run_checks.sh results`.

The executable steps inside the temporary directory, in order, are

```sh
python3 verify_coded_lift.py > finite_checks.json
python3 verify_odd_lift.py > odd_lift_checks.json
python3 verify_odd_lift_independent.py > odd_lift_independent_checks.json
```
