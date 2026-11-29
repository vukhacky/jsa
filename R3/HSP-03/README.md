# Sharp Entropy Profiles for Hilbert-Valued Functions under Reversible Markov Semigroups

The paper gives a sharp contraction profile for Hilbert-valued functions under reversible Markov semigroups. The main theorem is analytic. This repository certifies the numerical enclosure of its optimal power exponent, and reproduces the profile plot and its plotted values.

Companion manuscript version v4.

## Reproducing the results

With Python 3.12, run these commands from this directory.

```sh
python HSP_03_Certify_Exponent.py
python -m pip install -r requirements-tested.txt
python HSP_03_Plot_Profiles.py --output reproduced-figure
python independent_additional_checks.py
```

The first command uses only exact rational arithmetic and integer square roots from the Python standard library. It writes `power_exponent_certificate.json`, which can be compared byte for byte with `expected/power_exponent_certificate.json`. The bracket for the exponent has decimal endpoints 0.66115674259126717 and 0.66115674259126718. The plot script writes PNG, PDF, CSV and JSON in its output directory. Reference CSV data and summary values are in `expected/`. PDF metadata and floating-point output may vary across platforms.

The file `SHA256SUMS` lists the files in this directory and its subdirectories. To verify a fresh checkout on a system with GNU coreutils, run `sha256sum -c SHA256SUMS`.
