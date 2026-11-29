# Finite-noise boundary inequalities from Boolean certificates

These computations check finite examples in the study of Boolean certificates and finite-noise boundary inequalities. Here a Boolean certificate is a set of fixed input coordinates that determines a function value. The proofs of the dimension-independent inequalities are analytic.

Companion manuscript version v4.

## Reproducing the results

With Python 3.12, run these commands from this directory.

```sh
python enumerate.py
python -m pip install -r requirements-tested.txt
python independent_endpoint_and_product_check.py
```

The standard-library enumeration covers all 276 truth tables on one to three inputs, at four correlations (1,104 pairs). The distance-two counts are exact; the error comparisons use Decimal arithmetic. The NumPy script checks all 65,534 nonconstant functions on four inputs at six correlations. It also prints an exact product-measure diagnostic shared with a companion paper. See `expected/` for the output of each script.

The file `SHA256SUMS` lists the files in this directory and its subdirectories. To verify a fresh checkout on a system with GNU coreutils, run `sha256sum -c SHA256SUMS`.
