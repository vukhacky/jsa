# Residual enrichment for restricted linear programs

The benchmark generates quota-constrained linear programs and compares expanded, directly aggregated and restricted formulations. SciPy supplies the HiGHS solver. The independent quota-oracle check uses exact rational arithmetic.

From this directory run the following commands with Python 3.12.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python code/exact_quota_test.py
python code/coupled_quotas.py --out reproduced
```

Compare `code/quota_oracle_exact.json` with `results/quota_oracle_exact.json`. The full comparison writes its instance parameters, objective values, solve counts and timings to `reproduced/coupled_quotas.csv`, with environment information in `reproduced/environment.json`. The twelve seeds, three replication sizes and three randomized repeats give 324 solver runs across the three formulations. Reference outputs are in `results/`. Timing depends on the machine. For a smaller run, use `--seeds 1 --copies 8 --repeats 1 --out quick_results`.
