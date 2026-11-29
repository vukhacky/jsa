# Partial design access and minimax interpolation

From this directory with Python 3.12, install the version of NumPy in `requirements.txt`. The experiments generate their inputs using fixed seeds. The exact arithmetic check uses Python's standard library.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python code/check_completion.py
python code/check_pilot_tilts.py
python code/check_reflection_exact.py
```

The first two commands regenerate `results/conditional_completion.json` and `results/tilt_checks.json`. The first estimates the conditional risk with 20,000 subspaces and records its Monte Carlo standard error. The second checks 1,280 pairs of tilted pilot spaces across five budgets. The third prints the exact reflection check for 45 rational examples, including 24 strict inequalities. Its reference output is `results/check_reflection_exact.json`.
