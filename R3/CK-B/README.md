# Binary Experiment Comparison by Boolean Composition

Computational supplement for manuscript CK-B, version v4.
The code verifies the finite-dimensional application to balanced Boolean functions on at most seven inputs. The general comparison criterion is analytic. The separate non-strict result in arbitrary dimension assumes an external asymmetric Hellinger inequality, whose proof is outside this repository.

The archived output of the version-4 certificate replay is in `replay/`.

## Reproducing the results

With Python 3.12, run these commands from the unpacked archive directory.

```sh
python -m pip install -r requirements-core.txt
python unpack_inputs.py
python replay.py --output replay-results
```

The seven-input gzip archive is distributed in 53 numbered pieces in `inputs/g7-parts/`. Running `python unpack_inputs.py` reassembles it automatically when missing, preserving the original gzip bytes. Before installing each certificate, the script verifies the original lengths and SHA-256 digests of both the gzip archive and the decompressed JSON. It uses the Python standard library. The two separately implemented interval verifiers require python-flint 0.9.0 and run at 384-bit precision. The structural check enumerates the catalogue independently. The five-input certificate has 8,811 compact intervals and the seven-input certificate has 250,250. Expected output is in `expected/`; runtime fields may differ. The replay works on a temporary copy. Keep Python assertions enabled. Optional exploratory scripts in `verification/B/` use the additional dependencies in `requirements-tested.txt`.

The file `SHA256SUMS` records the hashes of the packaged files. To verify the unpacked archive on a system with GNU coreutils, run `sha256sum -c SHA256SUMS`.
