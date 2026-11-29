# Fisher cones under Boolean noise

The supplied scripts evaluate finite-dimensional Fisher quantities, check calibration and normalization identities and draw the analytic limiting profile. The experiments generate their inputs. The `data/` directory contains reference CSV and JSON outputs.

From this directory run the following commands with Python 3 and the listed dependencies.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python code/check_identities.py
python code/majority_fisher.py --n 101 401 1601 --output data/spectrum.csv
python code/calibrated_design.py --output data/channel_calibration_checks.json
python code/radial_calibration_certificate.py --output data/radial_calibration_certificate.json
python code/normalized_shape.py --output data/normalized_shape_checks.json
python code/refinement_checks.py
python code/revision_checks.py --out data
python code/venue_checks.py --output data
python code/critical_likelihood_checks.py
python code/make_figures.py
```

The radial certificate uses integer and rational arithmetic to compare the unnormalized Fisher scale at two channel parameters. The normalized-shape experiment compares two shape coefficients across dimensions and correlations. The figure command generates `figures/conic_profile.pdf` from the limiting formula. To reproduce the related label-corruption experiment, run `python code/label_noise_geometry.py --out label_noise_results`, which keeps its outputs separate from `data/checks.json`.
