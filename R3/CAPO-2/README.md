# Finite-step KL bounds and realizability of variance profiles

Computational supplement for manuscript CAPO-2, version v9.
Computational supplement to the accompanying manuscript by Ky Vu. The four-point example gives a certified improvement strictly greater than 597/1,000,000,000 in the lower bound for Kullback–Leibler divergence.

## Run the exact certificate

From the root of the repository, run the following command with Python 3 and assertions enabled. It uses only the Python standard library.

```sh
python capo2_rational_witness.py
```

The JSON output reports the certified lower bound under `proved_gap_strictly_greater_than`. The complete reference output is in [expected/rational.txt](expected/rational.txt).

## Additional calculations

The constructive and polynomial examples reproduce the witness construction. The final command checks moment identities involving the Jacobi matrix. Tested package versions are in [requirements-tested.txt](requirements-tested.txt).

```sh
python -m pip install -r requirements-tested.txt
python capo2_construct_witness.py
python capo2_construct_witness.py --c=-4/5 --v1=1/3 --delta=1/2
python capo2_polynomial_witness.py
python independent_additional_checks.py
```

Reference outputs are in [expected/](expected/). Verify file integrity with `sha256sum -c SHA256SUMS`.
