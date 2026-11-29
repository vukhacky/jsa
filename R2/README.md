# Computational supplements for ten R2 manuscripts

Each directory is a stand-alone supplement to the manuscript version listed below. Start in the paper directory and follow its README. The Python programs cover finite certificates, exact algebra, numerical checks and synthetic experiments. The general results and their hypotheses are in the corresponding manuscripts.

| Paper | Version | Computations |
| --- | --- | --- |
| [BO](BO/README.md) | v2, working manuscript | Exact rational reflection examples, seeded pilot-space comparisons and Monte Carlo completion |
| [BFW-1](BFW-1/README.md) | v3 | Fisher calibration by rational arithmetic, numerical metric and normalized-shape checks, figures |
| [HSP-04](HSP-04/README.md) | v13 | Exhaustive four-bit antipodal checks and two three-bit erasure-channel checks |
| [Fisher-4](Fisher-4/README.md) | v1 | Numerical covariance-completion identities and determinant calibration |
| [HSP-02](HSP-02/README.md) | v2 | Boolean truth-table enumeration, Fourier bounds and exact distances to classified extremizers |
| [HSP-09](HSP-09/README.md) | v2 | Exact finite Walsh, odd-lift and threshold-bit checks |
| [HSP-01](HSP-01/README.md) | v3 | Gaussian and mixed jump profiles, high-precision quadrature, exact citation-identity examples |
| [HSP-12](HSP-12/README.md) | v1 | Rational certificates for restricted surrogates, truth-table checks and symbolic envelope identities |
| [Geo](Geo/README.md) | v1 | Graph optimization experiments, acquisition-margin quadrature and regret comparisons |
| [CADSC](CADSC/README.md) | v1 | Quota-constrained LP benchmarks and exact primal–dual checks |

Use a fresh working directory for experiments that regenerate the supplied reference outputs. Preserve the pinned dependency versions when comparing floating-point or binary figure outputs. CPU timings may vary across machines. The HSP runners compare generated results with their archived reference files. The package-level SHA256SUMS records file identity for this distribution.
