# Hellinger affinities of odd translates of the discrete heat kernel

These verifiers certify the finite inequalities used in the proof for the discrete heat kernel. Two independent interval implementations cover all real times in 117 closed intervals on [3,120]. The manuscript supplies the mathematical reductions for small and large times.

Companion manuscript version v4. The proof of the mathematical reductions is in the paper.

## Reproducing the results

With Python 3.12, run these commands from this directory.

```sh
python run_all.py
python -m pip install -r requirements-tested.txt
python run_all.py --with-symbolic
```

The first command runs five core checks with the Python standard library. The final command runs all eight checks, including three symbolic cross-checks using SymPy. Each run writes fresh JSON results and logs under `runs/`; compare the mathematical fields with the archived JSON files in `expected/`, ignoring elapsed-time fields. The 220-digit decimal and 896-bit dyadic interval schemes use separate recurrences and independent directed error bounds. Leave Python assertions enabled.

The file `SHA256SUMS` lists the files in this directory and its subdirectories. To verify a fresh checkout on a system with GNU coreutils, run `sha256sum -c SHA256SUMS`.
