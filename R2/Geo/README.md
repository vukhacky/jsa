# Acquisition margins and finite-budget regret

The five scripts generate synthetic graph experiments and a deterministic quadrature check of the three-node sharpness example. All inputs are generated locally. Reference tables are in `results/`.

From this directory, using Python 3.12, run the following commands.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python code/check_margin_rates.py
python code/run_negative_mechanisms.py
python code/run_geometry_regret_raw.py
python code/run_alignment_diagnostics.py
python code/run_oracle_gp_raw.py
```

For a quick check, the first command after setup evaluates three exponents on 65,536 quadrature nodes per exponent and writes `results/sharp_star_quadrature.csv`. The four longer programs regenerate graph experiment tables and plots under `results/` and `figures/`. They compare optimization policies on grid, block-model, barbell and hypercube graphs. Run in a working copy to preserve the supplied reference tables.
