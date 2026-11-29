# HSP-02 · Sharp first-level Fourier bounds for Boolean functions of bounded degree

Computational supplement for manuscript v2.

## Scope

The first two programs enumerate all 65,536 four-bit Boolean truth tables and compare the sorted-group distance formula with 48 canonical cases in degrees 4–7, including extensions by irrelevant coordinates. The independent metric program directly minimizes over extremizers for 43 pairs of strata and ambient dimension. The family comparison checks 145 strata in degrees 4–10 with three choices of ambient dimension per stratum, and compares its formulas with all 43 direct minima. The general classification and distance theorem require the paper’s proof.

## Requirements

Python 3.10 or later, standard library only. Tested with Python 3.12.14. The script for the family comparison imports its companion from the same directory and consumes the freshly computed independent minima.

## Replay

From this directory run

```sh
sh run_checks.sh
```

The runner uses the interpreter named by `PYTHON`, or `python3` by default. Use standard Python with assertions enabled. It runs the programs in a temporary directory and compares each generated file with the corresponding original in `reference/`. A successful run prints the names of every matched file. To retain the regenerated outputs, pass a destination directory, for example `sh run_checks.sh results`.

The executable steps inside the temporary directory, in order, are

```sh
python3 verify_fourier.py > finite_checks.json
python3 verify_block_formula.py > block_formula_checks.json
python3 verify_metric_independent.py
python3 compare_families.py > compare_families.json
```
