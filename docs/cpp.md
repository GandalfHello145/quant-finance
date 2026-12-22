# C++20 Heston Monte Carlo engine

The optional C++ engine prices a European call using full truncation for variance,
an Euler update for log spot, and antithetic Gaussian increments. It has no third
party C++ dependencies. It complements the Python research code with a separately
implemented simulation kernel and explicit statistical checks.

## Build and run

From the repository root, using GNU Make and a C++20 compiler, run

```bash
make -C cpp
make -C cpp test
cpp/build/heston_mc --paths 100000 --steps 256 --seed 20260907
```

For a direct compilation, run

```bash
g++ -O3 -std=c++20 -Wall -Wextra -Wpedantic -Icpp/include cpp/src/main.cpp -o /tmp/heston_mc
/tmp/heston_mc --xi 0 --v0 0.04 --theta 0.04 --rate 0.05 --steps 8
```

For a CMake build, run

```bash
cmake -S cpp -B cpp/build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build-cmake
ctest --test-dir cpp/build-cmake --output-on-failure
```

## Inputs and output

Rates are continuously compounded. Maturity is measured in years, variance is an
annualized squared return rate, and prices use the same currency unit as spot.
There are no dividends. All floating point inputs must be finite.

| Flag | Default | Meaning and accepted range |
| --- | ---: | --- |
| `--paths` | 100000 | Total paths, even and at least four |
| `--steps` | 256 | Positive number of uniform time intervals |
| `--seed` | 20260907 | Unsigned 64 bit integer random seed |
| `--kappa` | 2 | Nonnegative mean reversion coefficient |
| `--theta` | 0.04 | Nonnegative long-run variance |
| `--xi` | 0.3 | Nonnegative variance diffusion coefficient |
| `--rho` | -0.7 | Spot/variance Brownian correlation in [-1, 1] |
| `--v0` | 0.04 | Nonnegative initial variance |
| `--spot` | 100 | Positive initial spot |
| `--strike` | 100 | Positive European call strike |
| `--rate` | 0.03 | Continuously compounded risk-free rate |
| `--maturity` | 1 | Positive time to maturity |

`--help` describes usage. Successful output is a JSON object containing the full
parameter set, price, standard error, nominal 95% confidence interval, independent
pair count, and discounted terminal stock mean with its standard error. The last
two fields are a martingale diagnostic. For `xi=0`, the JSON also contains
`deterministic_variance_exact_call`; otherwise that field is `null`. Invalid
arguments or numerical overflow return status 2 with an error on stderr.

## Discretization and error accounting

Section 3 of [Hedging errors and simulation benchmarks](../paper/methods.pdf)
derives the stock and variance recursions, the martingale check, and the
standard errors of the independent pairs. The equations and numerical
table are in [methods.tex](../paper/methods.tex).

The [simulation kernel](../cpp/include/heston.hpp) uses full truncation.
The raw variance can become negative. Its positive part enters both
diffusions and the variance drift, while the stored state retains the raw
update. The scheme is described in [Lord, Koekkoek and van Dijk (2010)](https://papers.tinbergen.nl/06046.pdf),
*Quantitative Finance* 10, 177–194 ([published version](https://doi.org/10.1080/14697680802392496)).

Each path is paired with a trajectory driven by the negatives of both
normal streams. The kernel applies [Welford’s update](https://www.tandfonline.com/doi/abs/10.1080/00401706.1962.10490022)
to the pair means. A nominal 95% interval measures sampling uncertainty
at the chosen grid resolution. The discounted terminal stock mean should
agree with the starting stock price within sampling error.

## Deterministic variance benchmark

For `--xi 0` the integrated variance is known analytically. Section 4 of
the [methods note](../paper/methods.pdf) also derives the exact call price
of the Euler grid when each variance update is a convex combination. The
example below has an initial variance above its long-run mean. Its grid
price at four steps is 10.943530, compared with 10.801293 in continuous time.

```bash
cpp/build/heston_mc --xi 0 --v0 0.09 --theta 0.04 --kappa 2 --rate 0.02 --steps 4
```

The simulated price fluctuates around the first value. The JSON field
`deterministic_variance_exact_call` gives the second. Set the initial and
long-run variances equal to isolate sampling error on every grid.

## Reproducibility and tests

The engine uses `std::mt19937_64` and `std::normal_distribution<double>`. Identical
parameters and seeds reproduce results with the same executable and standard
library. Different C++ standard libraries may implement the normal transform
differently, and NumPy uses a different random stream. Cross-language tests
therefore compare statistical estimates and analytic values.

The standalone C++ test executable checks argument validation, the
Black–Scholes reference value 10.450583572185565 for a one-year call
with spot and strike 100, a 5% rate and 20% volatility, online moment algebra, the deterministic variance integral,
same-seed reproducibility, pair counts, a zero-variance path, and a Monte Carlo
comparison within five estimated standard errors. Run the Python integration
checks with

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_cpp_parity.py -v
```

They compile the CLI into a temporary directory and check JSON output,
reproducibility, errors, analytic agreement, pair-aware uncertainty, and a direct
comparison to the Python Monte Carlo engine. The test combines the
standard errors of the independent estimates in quadrature. Its five
standard error tolerance applies to the seeded regression test.
