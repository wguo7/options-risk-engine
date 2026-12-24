# options-risk-engine

An options pricing and portfolio risk engine in C++20, header-only. It prices European options in closed form (Black-Scholes-Merton with a dividend yield) and American options on a binomial tree. It computes price and the five standard Greeks (delta, gamma, vega, theta, rho) for every position, sums them per underlying, and fully revalues the portfolio under a grid of spot and volatility shocks. A Monte Carlo pricer for path-dependent options cuts its variance with antithetic sampling and control variates, and runs its math through SIMD array functions.

## Run it

```sh
make test       # GoogleTest: closed forms, Greeks vs finite differences, tree and Monte Carlo vs closed forms
make sanitize   # the same tests under AddressSanitizer + UBSan
make bench      # risk engine timing, then Monte Carlo variance and speed
```

The Makefile builds with the system C++ compiler (Apple clang on macOS) and `-std=c++20 -O3 -march=native`, links GoogleTest (Homebrew on macOS), and links Apple's Accelerate framework on macOS. Elsewhere the Monte Carlo code falls back to scalar math, so the SIMD path is macOS only. `.github/workflows/ci.yml` builds everything with GCC and clang on Linux, runs the tests there, and runs them again under both sanitizers. All timings below are from macOS. The Linux runs (`results/linux-ci-2026-12-23-*.txt`) print the same accuracy and variance-reduction figures as the Mac.

## Results

Measured on 2026-10-20 on an Apple M6 Mac mini (12 cores: 2 "Super", 4 performance, 6 efficiency) with macOS 27 and Apple clang 21. Raw output is in `results/`. A second run on 2026-12-23 from a fresh clone (the files dated `2026-12-23`) reproduced every accuracy and variance figure exactly, and its median times were 18% shorter to 25% longer than the ones below. The low-volatility tree described under Design was added after both runs. Repeats of both benchmarks with it (`results/*-2026-12-23-final.txt`) printed the same accuracy and variance figures.

### Risk engine

Each run computes price, delta, gamma, vega, theta and rho for every position, multiplies by the signed quantity, and sums per underlying. Greeks are per share (no contract multiplier), so the summed delta is in shares and vega is not bucketed by expiry. With the scenario grid it also revalues every position under 21 shocks: spot down or up 2%, 5% and 10% or unchanged, times volatility down 5 points, unchanged or up 5 points. Portfolios are random: 100 underlyings with volatilities from 15% to 64.5% (so a 5-point shock never goes below 10%), 10% stock positions, and options with strikes from 70% to 130% of spot and expiries from 1 week to 2 years and 1 week. American options use a 100-step tree. Their price, delta, gamma and theta come from one tree, and vega and rho from four more trees with the volatility bumped 1 point or the rate 1 basis point each way. Times are the median of 20 runs after one warm-up run. The multi-threaded runs start their threads on every run and give each thread an equal, contiguous slice of positions, so a slice with more American options finishes last. That, and the 12 cores being of three speeds, probably explain why 12 threads give only 2.2x to 5.7x, but I did not measure either one separately.

| Portfolio | Positions | Greeks only, 1 thread | Greeks only, 12 threads | Greeks + 21 scenarios, 1 thread | Greeks + 21 scenarios, 12 threads |
|---|---|---|---|---|---|
| European options and stock | 10,000 | 0.24 ms | 0.11 ms | 3.7 ms | 0.73 ms |
| European options and stock | 100,000 | 2.3 ms | 0.47 ms | 37 ms | 7.1 ms |
| 10% of options American | 10,000 | 14.5 ms | 2.6 ms | 78 ms | 13.6 ms |
| All options American | 10,000 | 145 ms | 27 ms | 758 ms | 162 ms |

With the 21-scenario revaluation, an all-American book takes 162 ms even on 12 threads, because it builds about 234,000 binomial trees (9,000 American positions times 26 trees each).

The 100-step tree trades accuracy for that speed. Against a 2,000-step tree, on 1,000 American options from the benchmark book:

| Quantity | Median error | 95th percentile | Worst |
|---|---|---|---|
| Price, relative (options worth over 0.05) | 0.11% | 0.45% | 1.9% |
| Delta, absolute | 0.0002 | 0.0008 | 0.0018 |
| Gamma, relative (to at least 0.001) | 0.26% | 0.69% | over 1000%, on options with gamma near zero |
| Vega, relative (to at least 1.0; bumped 1 volatility point) | 1.2% | 4.6% | 10.7% |

The gamma and vega errors are divided by the fine tree's value, or by 0.001 and 1.0 where that value is smaller, so on those options they understate the true relative error.

Vega is the weak spot. Bumping the volatility moves the tree's nodes relative to the strike, so the bumped prices carry discretization noise that does not cancel. More steps, or smoothing the tree's last step with Black-Scholes values, should reduce it. Neither is implemented.

### Monte Carlo variance reduction

Each estimator produced 2,000 independent price estimates (500 for the Asian option), each from exactly 10,000 simulated paths. The table gives the reduction in the variance of those estimates against plain sampling (99.8% means about 500 times smaller), and in brackets the efficiency gain: plain sampling's variance times time per estimate, divided by the estimator's. That counts the antithetic estimators' lower cost per estimate. The antithetic estimators draw 5,000 random vectors and use each one twice, as z and minus z, so they also run faster. The control variate for the European call is the discounted terminal spot, whose expected value is known. For the arithmetic-average Asian call, which has no closed form, it is the geometric-average Asian call on the same path, which has one.

| Option | Antithetic | Control variate | Both |
|---|---|---|---|
| European call, at the money (K = 100) | 41.8% (2.7x) | 86.5% (8.5x) | 96.7% (54x) |
| European call, out of the money (K = 130) | 14.0% (1.8x) | 58.3% (2.4x) | 97.7% (66x) |
| Arithmetic Asian call, 12 monthly dates | 48.2% (2.7x) | 99.8% (630x) | 99.9% (990x) |

All runs use S = 100, T = 1 year, r = 5%, dividend yield 1% and volatility 30%, and the Asian strike is 100. The mean of each estimator's estimates landed within 2 standard errors (of that mean) of the reference price. For the European calls the reference is Black-Scholes. For the Asian call it is a 20-million-path run of the antithetic plus control estimator, 8.15641 with a standard error of 0.00012. That reference is not independent of the control variate, but the plain estimator, which uses no control, also agrees with it (0.33 standard errors away).

Antithetic sampling alone is weak for an out-of-the-money call, where most paths finish worthless. For that call, neither technique alone comes close to the two combined: 14% and 58% separately, 97.7% together. The control coefficient is fitted on the pair averages, and averaging each path with its mirror makes the payoff track the terminal spot more closely, so the control fits much better. That explanation is my reading of the numbers, not something I tested separately.

### SIMD

Paths are simulated in batches of 512 or 1,024. The logarithms, square roots, sines and cosines for the normal draws (Box-Muller), and the exponentials for the spot prices, run as array calls into Apple's vForce library (`vvlog`, `vvsqrt`, `vvsincos`, `vvexp`). vForce uses the CPU's vector instructions. Of the remaining loops, clang vectorizes the ones that build log prices and path averages. It does not vectorize the random number loop or the loop that sums payoffs (`-Rpass=loop-vectorize`). A scalar mode runs the same algorithm with `std::log` and friends. Clang does not vectorize those calls on its own, even with `-fveclib=Accelerate`: the compiled loop still calls the scalar `exp` and `log` (checked in the object file's symbol table with `nm`). The speedup below is therefore vForce against the scalar math library, on macOS.

| Estimate (10,000 paths) | Scalar | SIMD | Speedup |
|---|---|---|---|
| European call (K = 100), plain | 128 µs | 46 µs | 2.8x |
| European call (K = 100), antithetic + control | 86 µs | 29 µs | 3.0x |
| Asian call, plain | 806 µs | 389 µs | 2.1x |
| Asian call, antithetic + control | 533 µs | 295 µs | 1.8x |

These timings move between runs on this machine, which was running other work: the plain European estimate took 61 µs in the October variance table, 46 µs in the October speed test and 38 µs in both on 2026-12-23. The ratios are steadier: 2.6x, 2.8x, 2.2x and 1.9x in the December run, in the order of the table.

## Design

`include/risk/portfolio.h` holds the object model. `Instrument` is an abstract base class with `value()` (price and Greeks) and `price()` (price only, which subclasses override when it is cheaper, as the binomial tree does). `Equity`, `EuropeanOption` and `AmericanOption` derive from it. A `Position` pairs a shared instrument with a signed quantity. `RiskEngine::run` splits the positions into contiguous slices, one per thread. Each thread sums into its own buffers, and the buffers are merged at the end, so there are no locks or atomics on the hot path.

`include/risk/black_scholes.h` has the closed-form price and analytic Greeks. Theta is per year as calendar time passes, and vega and rho are per unit change (1.00 = 100 volatility or rate points).

`include/risk/binomial.h` is a Cox-Ross-Rubinstein tree. Delta, gamma and theta come from the node values at the first two time steps, so they cost nothing beyond the pricing tree. That standard tree loses accuracy when volatility is small against the drift: its variance falls short by the square of (drift over one step / volatility over one step), and once that ratio passes 1 its up probability leaves [0, 1]. For a one-year at-the-forward call at 1% volatility and a 5% rate, 100 steps give 0.344 against a true 0.399, with a perfectly valid probability. So once the shortfall passes 1%, the tree is centred on the forward price instead of the spot, which gives 0.398. The choice is made in one place, before any bump, so `value()` and `price()` always agree and a bump never compares two different trees. None of the benchmark options reach that threshold.

`include/risk/monte_carlo.h` has the random number generator (xoshiro256\*\*), batched Box-Muller normals, and the European and Asian estimators. The control-variate coefficient is fitted on the same sample it corrects, which adds a bias of order 1/N. At 10,000 paths that bias is far below the standard error, as the bias column in `results/bench_mc.txt` shows.

## Testing

`tests/risk_test.cpp` is a GoogleTest suite of 68 tests. All pass, and also under AddressSanitizer with UBSan. It checks:

- Black-Scholes against a textbook example from Hull's Options, Futures and Other Derivatives (S = 42, K = 40, r = 10%, volatility 20%, half a year: call 4.76, put 0.81), and intrinsic value at expiry.
- Put-call parity, and every Greek against a central finite difference of the price, on 2,000 random contracts.
- The binomial tree converging to Black-Scholes for European calls and puts at four strikes: price within 0.002, delta within 0.002 and gamma within 0.0002 at 2,000 steps, and vega, theta and rho within 0.5%. The pricing error shrinks at each of 50, 200, 800 and 3,200 steps.
- That an American call without dividends equals the European call, that an American put carries an early-exercise premium, that its price moves by less than 0.001 when the steps double from 2,000 to 4,000, and that the 100-step tree's delta matches differences of its own price.
- American puts against ten finite-difference values published by Longstaff and Schwartz (2001, Table 1), all within 0.01 at 2,000 steps.
- That `value()` and `price()` return the same number at volatilities from 0 to 60%, and that American calls without dividends stay within 2% (plus one cent) of Black-Scholes across that range at 100 steps.
- That low-volatility American prices stay finite and inside their no-arbitrage bounds, that the forward-centred tree's delta, gamma and theta match the closed form, that a put exercised at once has delta -1, and that an expired American option is worth its exercise value.
- Every Monte Carlo estimator, scalar and SIMD, at three strikes, converging to within 4 standard errors of Black-Scholes at 400,000 paths (24 tests), and the scalar and SIMD normal draws agreeing to 1e-12.
- The geometric Asian closed form against its own simulation, and the Asian estimators agreeing with each other.
- The engine's per-underlying sums, zero P&L under a zero shock (also at volatilities from 0 to 5%), and a small spot shock matching a delta-gamma expansion, on 1, 3 and 8 threads.

## Limits

An option at or past its expiry is valued as if it expired now, at today's spot. Volatility is one number per underlying, not a smile or surface. Rates are flat and dividends are a continuous yield. There are no discrete dividends, no barrier or other exotic payoffs besides the Asian call, and no market data feed. The scenario grid applies the same relative shock to every underlying.
