# HSP-01 · CDF entropy power inequalities for Lévy convolution

Computational supplement for manuscript v3.

## Scope

The two-panel figure uses two deterministic grids of 201 points. An independent implementation evaluates elliptic integrals by 52-digit quadrature and checks five entries from each grid by bisection, with an absolute tolerance of 1e-9. A separate exact calculation checks the signed Choquet and quantile-loss identities for 640 three-atom laws and 3,020 loss/quantile cases. These calculations illustrate the profiles and check finite identities. The convolution inequalities and asymptotic results have analytic proofs.

## Requirements

Python 3.12.14 with NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and mpmath 1.3.0 produced the archived reference outputs. In a Python virtual environment, install these versions using `python3 -m pip install -r requirements.txt`. The reference comparison includes floating-point values, the Python patch version recorded in the JSON, and PDF bytes. Changes to the numerical libraries, rendering environment or interpreter can change these outputs. The high-precision benchmark can also be run independently against the distributed tables with `python3 scripts/check_profiles_independent.py --tables reference`.

## Replay

From this directory run

```sh
sh run_checks.sh
```

The runner uses the interpreter named by `PYTHON`, or `python3` by default. Use standard Python with assertions enabled. It runs the programs in a temporary directory and compares each generated file with the corresponding original in `reference/`. A successful run prints the names of every matched file. To retain the regenerated outputs, pass a destination directory, for example `sh run_checks.sh results`.

The executable steps inside the temporary directory, in order, are

```sh
python3 reproduce_profiles.py --output .
python3 check_profiles_independent.py --tables . > check_profiles_independent.json
python3 check_citation_identities.py > citation-identities.json
```
