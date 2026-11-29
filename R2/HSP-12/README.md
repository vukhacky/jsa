# HSP-12 · Sharp convex envelopes for Hellinger production and obstructions to local tensorization

Computational supplement for manuscript v1.

## Scope

The rational verifier recomputes the discrete certificate, including its independent truth-table branch. The combined-surrogate verifier certifies a selector on 42 original coordinates. For that example the restricted gap is below −0.001 and the unrestricted gap exceeds 0.0049. The separate 64-state Decimal calculation reproduces both signs. Another implementation checks the conditional face values of 5-, 11- and 17-coordinate truth tables at five correlations. The SymPy script verifies derivative, seam, Hessian and coefficient identities for the convex envelope. The global maximality proof is analytic.

## Requirements

Python 3.10 or later for the four numerical and rational checks, with the standard library. For the symbolic identities, install SymPy using `python3 -m pip install -r requirements.txt`. All five checks were tested with Python 3.12.14 and SymPy 1.14.0.

## Replay

From this directory run

```sh
sh run_checks.sh
```

The runner uses the interpreter named by `PYTHON`, or `python3` by default. Use standard Python with assertions enabled. It runs the programs in a temporary directory and compares each generated file with the corresponding original in `reference/`. A successful run prints the names of every matched file. To retain the regenerated outputs, pass a destination directory, for example `sh run_checks.sh results`.

The executable steps inside the temporary directory, in order, are

```sh
python3 HSP_12_Certificate_Verifier.py --truth-table > discrete_certificate.json
python3 HSP_12_Combined_Surrogate_Verifier.py
python3 recount_selector.py > recount.json
python3 check_boolean_face_independent.py > core_boolean_faces.json
python3 check_envelope_algebra.py
```
