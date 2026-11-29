# Covariance completion in Fisher geometry

Given a full-column-rank observation matrix of size m by m−1 from a known-zero-mean model, `complete` returns an orthogonal basis and the logarithms of the completed covariance eigenvalues.

From this directory run the seeded demonstration with Python 3, NumPy and SciPy.

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python determinant_completion.py --output reproduced.json
```

The 720 examples check determinant calibration, sample-subspace agreement, the completion-distance identity and a Lipschitz bound. Compare the errors and tolerance in `reproduced.json` with `completion_checks.json`. Errors near machine precision may differ across numerical libraries.
