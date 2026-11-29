# HSP-04 · Hellinger affinity and stability for antipodal decisions on independent binary channels

Computational supplement for manuscript v13.

## Scope

The experiment enumerates all 256 antipodal decisions on a four-bit mixed channel and all 70 balanced decisions on each of two three-bit erasure channels. It uses exact arithmetic and rational square-root bounds. The reference JSON records the number of minimizers, erasure witnesses where applicable, and lower bounds on the smallest positive excess. These are finite instances of the strict-gap estimates.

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
python3 verify_stability.py > finite_checks.json
```
