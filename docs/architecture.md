# Architecture and reproducibility

The package separates model definitions, numerical estimators and economic
accounting so that each can be validated independently.

| Module | Responsibility | Independent checks |
|---|---|---|
| `models.py` | Admissible Heston parameters and deterministic variance moments | Boundary and integrated-variance limits |
| `pricing.py` | Black–Scholes, implied volatility, Heston characteristic function, Fourier inversion | Riccati ODE integration, put–call parity, adaptive quadrature, analytic limits |
| `simulation.py` | Raw full-truncation variance and positive log-stock paths | Exact constant-volatility path identity, conditional moments |
| `estimators.py` | MC, antithetic, pilot control and randomized Sobol | Manually computed independent-unit variances and pilot/production split |
| `mlmc.py` | Fine/coarse Brownian coupling and telescoping estimators | Explicit aggregation of both Brownian drivers, level-zero identity |
| `calibration.py` | Weighted multistart nonlinear least squares | Held-out quote isolation, synthetic recovery, rank-deficient quote design |
| `hedging.py` | Cash account, delta inventory, trade fees, final payoff | Hand-calculated financing and liquidation, future-data independence |
| `risk.py` | Empirical loss quantiles and expected shortfall | Fractional tail atom and translation/scaling identities |
| `experiments.py` | Fixed research protocol and CSV/JSON outputs | Complete offline execution |
| `provenance.py` | Named RNG streams and SHA-256 inventories | Stream independence from execution order and tamper detection |
| `cpp/` | Independent C++20 simulation implementation | Analytic benchmark and statistical Python/C++ agreement |

## Runtime contract

Python 3.11 or later, NumPy, SciPy and Matplotlib run the full study. No market
API, broker connection, GPU, database or network access is needed after
installation. The C++ component uses only the C++20 standard library. Notebooks
add an optional Jupyter environment and are also verified by the supplied
plain-Python cell runner.

The JSON configuration is strict: missing keys, unknown keys, invalid seeds,
odd antithetic path counts, invalid model parameters and negative trading fees
fail before simulation. Individual kernels also validate their own inputs.
The source checkout and installed `svlab` entrypoint use the same code.

## Randomness and identity

`random_stream(seed, name)` constructs a NumPy `SeedSequence` from the seed and
SHA-256 digest of a descriptive stream name. Adding another experiment does
not change existing streams. The experiment runner has no global RNG state.
Different languages and different generator layouts need not produce the same
sample paths; cross-language checks compare estimates relative to their
independent sampling errors.

A run ID hashes the canonical configuration and Python/C++ numerical source
inventory. This identifies the study specification, not a universal bitwise
result across platforms. NumPy/SciPy versions, platform details, reduction
order, compiler and floating-point arithmetic can affect numerical outputs.
The manifest records Python package versions and platform information.

The Python package and C++ source hashes identify the numerical implementation
used even if the Git commit is unavailable or the checkout contains uncommitted
work. A recorded Git revision is therefore context, not a substitute for the
source inventory. The committed baseline was generated before its publication
commit existed; its source hashes are the relevant implementation identifier.

`manifest.json` contains SHA-256 checksums of all other files in the run.
`svlab verify DIRECTORY` detects missing or changed indexed files. It does not
authenticate a signer, revalidate the mathematics, or detect extra unindexed
files. Output directories must be new or empty, preventing accidental mixtures
of different experiments.

## Memory and scaling

Plain, antithetic and control MC aggregate moments in blocks. MLMC also streams
level payoffs and uses memory proportional to block size. Terminal-only
simulation stores current states; full-path mode stores two arrays of shape
`(paths, steps + 1)`. Sobol sampling stores one scramble's normal coordinates,
whose dimension is twice the number of time steps. It is bounded by SciPy's
Sobol dimension limit and by available memory.

The demonstration records complete terminal hedging P&L arrays and a small
sample of paths. The exact remaining paths can be regenerated from the seed,
configuration, source and environment. The C++ executable reports elapsed time
only if explicitly implemented in that executable; the project makes no
unmeasured acceleration claim.

## Numerical failure versus model validity

An admissible stochastic model can still be numerically difficult. Fourier
quadrature order and tail handling require refinement for extreme correlation,
volatility of volatility, short maturity or wing strikes. The reference study
checks refinement at the reported benchmark; this is not an error theorem over
the complete parameter domain. A failed optimizer or pricing calculation must
be inspected rather than converted into an economic claim.

