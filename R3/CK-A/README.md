# Distance–influence inequalities and a boundary characterization of unweighted Boolean thresholds

Computational supplement for manuscript CK-A, version v4.
The exact computations enumerate Boolean functions on up to four inputs and the eight-variable example in the manuscript. The eight-variable case compares all 3,280 signed majorities and gives deficit 13/64 and distance 7/64 to a nearest signed majority.

## Reproducing the results

With Python 3.12, run these commands from the extracted archive root.

```sh
python verify_finite_examples.py
python -m pip install -r requirements-tested.txt
python independent_endpoint_and_product_check.py
```

The first script uses only the Python standard library. The second script uses NumPy for the four-variable truth tables; the product-measure comparison in that script uses integer arithmetic. It also prints a separate finite-noise diagnostic shared with a companion paper. Compare the printed JSON with the examples in `expected/`.

The file `SHA256SUMS` lists the files in this archive. To verify the extracted files on a system with GNU coreutils, run `sha256sum -c SHA256SUMS`.
