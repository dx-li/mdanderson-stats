# Bayesian Chi Square TTE Fit: posterior diagnostic core

This implementation provides Johnson's posterior chi-square calculation for
complete continuous observations and an exponential workflow with an exact
Gamma posterior. A [fixed-shape Weibull workflow](weibull-bayesian-gof.md)
extends that exact posterior diagnostic using stable centered rate draws.
Both conjugate workflows also fit noninformative right-censored observations;
their goodness-of-fit diagnostic is restricted to complete data.
A [joint Weibull workflow](weibull-unknown-shape-gof.md) estimates unknown shape
and scale under an explicit Gaussian prior on their logarithms, also supporting
noninformative right censoring.
A [lognormal workflow](lognormal-bayesian-gof.md) jointly fits unknown log-location
and log-variance using an explicit proper Normal-Inverse-Gamma prior.
A [Gamma, inverse-Gamma and log-logistic workflow](tte-family-bayesian-gof.md)
jointly fits shape and scale under explicit Gaussian log-parameter priors,
with complete observations or explicitly identified right censoring. The
Johnson diagnostic is supplied only for complete data.
A [log-odds-rate workflow](log-odds-rate-bayesian-gof.md) jointly estimates
shape, scale and the odds-rate parameter under an explicit Gaussian prior on
their logarithms. All seven distribution families advertised by the guide now
have Python posterior-fitting workflows, with explicit prior choices and
right-censor likelihoods.
A [rounded-time workflow](rounded-tte-bayesian-gof.md) fits all seven families
from finite observation intervals using their probability masses and an explicit
proper transformed-Gaussian prior. It also evaluates the paired randomized
Johnson diagnostic; right censoring is not supported by this interval fitter.
The sources are the [BCS TTE guide](https://biostatistics.mdanderson.org/SoftwareDownload/SoftwareFiles/BCSTTE/BCSTTE_UsersGuide.pdf)
(August 15, 2006) and Johnson's
[A Bayesian chi-square test for goodness-of-fit](https://arxiv.org/abs/math/0508593),
*Annals of Statistics* 32:2361–2384 (2004), equations (2)–(3).
[Provenance](bayesian-chi-square-sources.json) records the retrieved documents.
Original programs and documents are not redistributed.

## Distribution and fitting coverage

| Distribution | Python fitting API | Prior used by the Python workflow | Observations |
| --- | --- | --- | --- |
| Exponential | `exponential_bayesian_gof` | Gamma(shape, rate) on the rate | Complete or right-censored |
| Weibull | Fixed shape: `weibull_fixed_shape_bayesian_gof`; unknown shape: `weibull_unknown_shape_bayesian_gof` | Fixed: Gamma(shape, rate) on `lambda = scale**(-shape)`; unknown: proper correlated Gaussian on (log shape, log scale) | Complete or right-censored |
| Lognormal | `lognormal_complete_data_bayesian_gof`; `lognormal_right_censored_bayesian_fit` | Proper Normal-Inverse-Gamma prior; censored-data posterior is sampled by Gibbs and is not conjugate after censor integration | Complete or right-censored |
| Gamma | `gamma_bayesian_gof` | Proper correlated Gaussian on (log shape, log scale) | Complete or right-censored |
| Inverse-Gamma | `inverse_gamma_bayesian_gof` | Proper correlated Gaussian on (log shape, log scale) | Complete or right-censored |
| Log-logistic | `log_logistic_bayesian_gof` | Proper correlated Gaussian on (log shape, log scale) | Complete or right-censored |
| Generalized log-odds-rate | `log_odds_rate_bayesian_gof` | Proper correlated Gaussian on (log shape, log scale, log c) | Complete or right-censored |

The Weibull distribution offers fixed-shape and unknown-shape workflows.
Censored likelihoods use the event density for exact events and the survival
function for right censors, under noninformative censoring; they do not model
the censoring mechanism. Workflows that return the Johnson diagnostic do so
only for complete observations; the dedicated [right-censored lognormal fitter](lognormal-right-censored-bayesian.md)
has no diagnostic.
Explicit proper-prior workflows permit all-censored samples when the posterior
is proper. This Python capability extends the guide's input rule requiring at
least one event; it does not claim native prior, fitter, or diagnostic parity.
All priors in this table are Python API conventions, not recovered BCSTTE
defaults.

## Generic posterior calculation

`bayesian_chi_square_cdf(cdf_samples, bins=None, critical_probability=.95)`
accepts a matrix with posterior draws as rows and observed data as columns.
Each row must evaluate the same observed dataset under one jointly sampled
parameter vector from its posterior. Covariate-specific distributions may vary
across observations, as in the paper's first corollary. Posterior-predictive
observations and repeated maximum-likelihood estimates are not substitutes.

For discrete observations or rounded continuous measurements, use
`bayesian_chi_square_discrete_cdf(left_cdf_samples, right_cdf_samples, rng=...)`.
Supply the posterior CDF immediately before and after each observed atom, or at
the lower and upper ends of each reported rounding interval. The two matrices
must preserve the same joint posterior draw in each row, and every supplied
interval must have positive representable probability mass. The function draws
an independent uniform position inside each interval, then uses the same
equal-probability bins and Pearson statistic as the continuous API. This is the
randomized discrete extension described by Johnson; the public BCSTTE guide's
rounded-integer survival example uses `(t - 1/2, t + 1/2)` intervals.

The generic diagnostic does not fit a discrete or rounded likelihood. The
[rounded-time fitter](rounded-tte-bayesian-gof.md) supplies jointly sampled
posterior parameters and paired CDF bounds for all seven continuous families.
For other discrete models, compute bounds
from posterior draws conditioned on the corresponding atom probability or
rounding-interval probability; passing point-density fits or a posterior
conditioned on the unrounded midpoint is not equivalent. This randomized CDF
transform does not cover right censoring. Input matrices are limited to one
million draw-observation cells and the result to two million draw-bin cells.
An explicit nonnegative uint64 seed or NumPy `Generator` is required; the
uniform randomization is a Python convention and is not claimed to reproduce
the native program's random stream. Intervals with no representable interior
float use their upper endpoint under the existing upper-inclusive bin rule;
this is a finite-precision convention. See the [discrete/rounded method audit](../research/bayesian-chi-square-discrete-audit.md).

Equal-probability intervals include their upper endpoints. Numerical CDF zero
belongs to the first interval. Counts produce the Pearson statistic with
expected count `n/K`, and the reference distribution has `K-1` degrees of freedom,
without subtracting fitted parameters. The default is nearest-integer `n**.4`,
with a minimum of two bins to keep positive degrees of freedom; the guide does
not specify this minimum. At least two observations are required.

The result retains bin counts, statistics, per-draw chi-square upper-tail
probabilities, the mean statistic, and the proportion exceeding a specified
reference critical value. `area_against_reference` is the posterior average of
the reference CDF, the paper's A diagnostic. `mean_reference_tail` is calculated
directly from upper tails. These averages are **not calibrated p-values** for the
posterior mean statistic. The chi-square reference is asymptotic under the paper's
regularity conditions; it does not make dependent posterior statistics independent.

## Dependent order-statistic bounds

`diagnostic.order_bounds(upper_trim=.005)` or
`chi_square_order_bounds(statistics, degrees_of_freedom, upper_trim=.005)`
returns bounds for ascending ranks r of J posterior statistics:

```text
P(D_(r) > t) <= min(1, J * chi_square_sf(t) / (J - r + 1)).
```

The calculation follows equation (6) in [Yuan and Johnson (2012)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3276744/).
It allows dependence between draws, provided their marginal reference holds.
The minimum across ranks is exposed as `minimum_diagnostic`; searching ranks
requires additional calibration. `search_adjusted_bound` conservatively multiplies
the minimum by the number of retained ranks, capped at one. Its validity also
requires the marginal reference, which is asymptotic for Johnson's chi-square
statistic. Exact pivotal arguments require the paper's prior assumptions;
an arbitrary improper prior does not establish them.

By default the largest `ceil(.005 * J)` observations are excluded from the search,
retaining at least one rank. Set `upper_trim=0` to retain all ranks. This follows
the later paper's tail-exclusion approach; BCSTTE's exact trimming and rank
conventions are unverified. Survival probabilities are floored at the smallest
positive normal float to avoid zero bounds from extreme-tail underflow.

## Exact exponential posterior

`exponential_bayesian_gof(times, prior_shape=..., prior_rate=..., event=None, ...)`
uses an explicit Gamma shape/rate prior on the exponential rate. Omitted
`event` means every observation is an exact event; otherwise supply an actual
Boolean vector (`True` for an event, `False` for a right censor). Posterior shape
is prior shape plus the number of events; posterior rate is prior rate plus the
sum of all observed follow-up times. Exact times must be positive, and zero-time
censors are allowed. Both prior parameters may be zero, denoting the improper
inverse-rate prior, only if the posterior has positive shape and rate.
These priors are explicit Python choices, not recovered
BCSTTE defaults. Parameter samples are retained as log rates. Time sums and CDF
evaluation use log-space calculations to preserve unit invariance.

```python
import numpy as np
from mdanderson_stats import (
    bayesian_chi_square_cdf,
    bayesian_chi_square_discrete_cdf,
    exponential_bayesian_gof,
)

result = bayesian_chi_square_cdf([[0, 0.25, 0.5, 0.75, 1]], bins=4)
np.testing.assert_array_equal(result.bin_counts, [[2, 1, 1, 1]])
np.testing.assert_allclose(result.statistic, [0.6])
fit = exponential_bayesian_gof([1, 2, 4, 8], prior_shape=2, prior_rate=3, samples=1000, rng=66)
assert fit.posterior_shape == 6
np.testing.assert_allclose(fit.log_posterior_rate, np.log(18))
assert fit.diagnostic.statistic.shape == (1000,)

censored = exponential_bayesian_gof(
    [1, 2, 4, 8],
    prior_shape=2,
    prior_rate=3,
    event=[True, False, True, False],
    rng=66,
)
assert censored.posterior_shape == 4
np.testing.assert_allclose(censored.log_posterior_rate, np.log(18))
assert censored.diagnostic is None
```

For a discrete example, suppose independent observations follow a geometric
model on `{0, 1, ...}` with event-count parameter `q`. With a `Beta(1, 1)` prior,
the posterior after observing the displayed values is
`Beta(1 + n, 1 + sum(y))`. The following draws are correctly conditioned on
that discrete likelihood; they illustrate the API and are not a native BCSTTE
fit or comparison.

```python
import numpy as np
from mdanderson_stats import bayesian_chi_square_discrete_cdf

observed = np.array([0, 1, 1, 2, 3])
draws = np.random.default_rng(11).beta(1 + observed.size, 1 + int(observed.sum()), size=512)
log_survival = np.log1p(-draws[:, None])
left = -np.expm1(observed[None, :] * log_survival)
right = -np.expm1((observed[None, :] + 1) * log_survival)
diagnostic = bayesian_chi_square_discrete_cdf(left, right, bins=3, rng=20261004)
assert diagnostic.bin_counts.shape == (512, 3)
```

The exponential fits above assume independent, noninformative right censoring. All-censored
inputs are permitted when the posterior is proper, a Python extension beyond
the guide's requirement of at least one event. The source does not define a
censored-data Johnson transform, so censored fits return `diagnostic=None`.
The [conjugate censoring audit](../research/bayesian-chi-square-conjugate-censoring-audit.md)
derives the exposure and event-count update.

Six focused tests cover independent Pearson calculations and endpoint bins,
reference summaries, exact Gamma posterior moments, seeded unit invariance over
400 orders of magnitude, repeated-data/posterior reference calibration, and a
clear nonexponential alternative. The repeated-data check uses independent
simulated datasets followed by one posterior draw per dataset; it does not treat
multiple posterior draws from a single dataset as independent calibration data.
The order-bound checks cover the published 20% tail example, strongly dependent
chi-square marginals, search correction, and extreme-tail underflow.

## Multi-family comparison and three-table reports

`mdanderson_stats.bcstte_report` orchestrates goodness-of-fit comparisons
across all seven BCSTTE families (`exponential`, `gamma`, `inverse_gamma`,
`weibull`, `lognormal`, `log_logistic`, and `log_odds_rate`) for **complete**
continuous observations (`compare_bcstte_complete`) and **rounded-time**
interval observations (`compare_bcstte_rounded`, with
`bcstte_integer_rounding_intervals` for the guide's `(max(0, t - 1/2), t + 1/2)`
integer-rounding convention). It also provides `parse_bcstte_data` for the
guide's two-column plain-text format with `#` comment lines and optional
`censor_indicator=True` (`--censor`).

Every requested family requires an explicit caller-supplied prior
(`ExponentialPrior`, `LognormalNIGPrior`, or `GaussianLogPrior`); no unrecovered
native prior or fallback-prior defaults are injected. Right-censored samples
are explicitly rejected by both comparison functions because the BCSTTE source
guide does not define a censored-data Johnson chi-square diagnostic.

The returned immutable `BCSTTEReport` matches the guide's three-table output
structure—(1) echoed input settings and comments, (2) families sorted in
ascending order of mean Bayesian chi-square statistic with Rychlik
order-statistic upper bounds, and (3) posterior parameter summaries in the
guide's Section 4 parameterizations—and exports via `save_json`,
`load_bcstte_report`, `to_html`, and `save_html`.

## Native BCSTTE workflow (recovered from `BCSTTE.exe`)

Native execution and binary verification of MD Anderson's `BCSTTE.exe` v1.0
(extracted from the official `BCSTTE_V1.0.exe` WinZip self-extractor) resolved
all previously undocumented native conventions:

- **Right-censored diagnostic (`bayesian_chi_square_censored_cdf`)**: For each
  posterior draw $\theta^{(j)}$ and right-censored observation $t_i$, native
  BCSTTE randomizes the probability integral transform uniformly over the
  remaining survival mass, $U_{j,i} = F(t_i \mid \theta^{(j)}) + (1 - F(t_i \mid \theta^{(j)})) V_{j,i}$
  with $V_{j,i} \sim \text{Uniform}(0, 1)$. All $n$ observations (events and
  randomized censors) are counted into $K$ equal-probability lower-inclusive
  bins (`bin = K - 1 if u >= 1 else floor(K * u)`). Under `--discrete`,
  uncensored events randomize over $(F(\max(0, t_i - 0.5)), F(t_i + 0.5))$
  while right-censored observations still use $(F(t_i), 1)$.
- **Laplace posterior and `Beta(5, 5)` fallback (`bcstte_native.run_bcstte_native`)**:
  `BCSTTE.exe` fits all seven families by continuous right-censored MLE in the
  guide's Section 4 parameterizations (confirmed to use the Shen–Thall
  survival function $S(t) = (1 + c(t/\lambda)^\phi)^{-1/c}$ for `LogOddsRate`)
  and draws $\theta^{(j)} \sim \mathcal{N}(\hat{\theta}, I(\hat{\theta})^{-1})$
  truncated to each family's valid parameter domain. When the observed Fisher
  information $I(\hat{\theta})$ is not positive definite (flagged with `*` in
  Table 2), it falls back to independent `Beta(5, 5)` perturbations
  $\theta_d^{(j)} = \hat{\theta}_d (0.9 + 0.2 B_d)$ (`bcstte_fallback_draws`).
- **Fixed-quantile Rychlik bound (`bcstte_rychlik_bound`)**: Rather than
  searching over ranks with an `upper_trim` cutoff, native `BCSTTE.exe`
  evaluates Rychlik's inequality at the fixed 95th percentile (`0.80` and `0.90`
  are also computed internally). Native binary indexing uses zero-based
  `k = floor(J * q + 0.5)` (`sorted[k]`) with denominator `J - k + 1`; Python
  exposes exact 1-based indexing by default (`native_indexing=False`) and exact
  binary parity via `native_indexing=True`.
- **BIC and DIC**: Native Table 2 emits `BIC = -2 * log L(mle) + p * log(n)`
  (with total sample size $n$), `DIC`, and `DIC # parameters`. In `BCSTTE.exe`,
  the 5,000-step independent-proposal MH chain for DIC omits the Gaussian
  proposal ratio, yielding effective parameter count $p_D \approx p / 2$.
  `run_bcstte_native` computes standard Spiegelhalter DIC by default
  (`dic_method="spiegelhalter"`) and provides `dic_method="native_independent_mh"`
  for exact native comparison.

```python
from mdanderson_stats.bcstte_native import run_bcstte_native

report = run_bcstte_native(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    event=[True, True, False, True, False, True],
    bins=3,
    numreps=500,
    seed=12345,
)
assert len(report.families) == 7
assert [f.mean_x2 for f in report.families] == sorted(f.mean_x2 for f in report.families)
```

## Coverage summary and source notes

**All advertised BCSTTE capabilities are now implemented and verified against
native `BCSTTE.exe` outputs** (`tests/fixtures/bcstte-native-reference.json`):
exact-prior complete and rounded multi-family reports (`bcstte_report`),
the generic continuous, discrete/rounded, and right-censored Johnson
diagnostics (`bayesian_chi_square`), fixed-quantile and searched Rychlik bounds,
and the native seven-family right-censored Laplace/fallback/BIC/DIC workflow
(`bcstte_native`).

Note on guide discrepancies confirmed against `BCSTTE.exe`: the guide's
`--censor` prose example conflicts with its option definition (`--censor` means
`0` = uncensored, `1` = censored in `BCSTTE.exe`), its log-logistic variance
omits subtraction of the squared mean, and its log-odds-rate survival typo
omits the factor of $c$ that `BCSTTE.exe` itself implements (matching the
Shen–Thall survival function to 6 significant digits on `sample2.txt`).
