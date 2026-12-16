# bCRM: single-outcome and bivariate continual reassessment

Catalog entry [15](https://biostatistics.mdanderson.org/SoftwareDownload/SingleSoftware/Index/15)
is **fully implemented** (single-outcome CRM, bivariate toxicity/efficacy CRM,
two-stage MTD→MED transitions, extreme-dose allocation and futility stopping,
and post-trial 4PL Hill estimation). It is distinct from the unrelated CRAN
package named `bcrm`. All previously undocumented native internals of
`bCRMmodel.exe` v0.1.4 (bCRM v1.1.3) have been recovered via Wine execution
and binary verification and cross-checked in
`tests/fixtures/bcrm-native-reference.json`. See [source records](bcrm-sources.json).

## Curve and observations

For a strictly increasing probability skeleton `s`, fixed intercept `alpha`,
and fixed lower and upper asymptotes `L` and `U`, the model is

```text
x[j] = log(s[j] - L) - log(U - s[j]) - alpha
p[j, beta] = L + (U-L) * expit(alpha + beta*x[j])
```

The nonnegative slope is shared across dose levels. At `beta=1` the curve
reproduces the skeleton. Physical dose strengths are labels; do not substitute
them for the transformed `x` values. The official guide commonly uses
`alpha=3` or `alpha=-3` and specifies a uniform slope prior on `[0, 3]`.
At `x=0` the response does not depend on the slope.

`BCRMCurve` constructs and stores this mapping. `bcrm_probabilities(x, beta)`
also accepts a transformed dose vector directly. A slope array of shape `(...)`
produces probabilities of shape `(..., number_of_doses)`; a scalar slope returns
a dose vector. `bcrm_log_probabilities` appends a final cell axis in
`(no event, event)` order and preserves finite log tails even when ordinary
probabilities round to zero or one. No probability clipping is used.

`bcrm_log_likelihood` takes grouped `events` and `subjects`, with one count per
dose row. It omits the parameter-independent binomial coefficients. All
observations must be complete; pending outcomes are not imputed.

## Posterior summaries

```python
from mdanderson_stats import BCRMCurve, fit_bcrm

# Skeleton from the official Goodman example; counts are illustrative.
curve = BCRMCurve([0.05, 0.10, 0.20, 0.35, 0.50, 0.70], alpha=3)
fit = fit_bcrm(curve, events=[0, 0, 1, 2, 0, 0], subjects=[2, 4, 6, 4, 0, 0])
mean_event_probability = fit.dose_mean
probability_interval = fit.dose_interval  # one [lower, upper] row per dose
```

The fit returns the slope mean, standard deviation, equal-tailed interval and
log evidence, alongside two distinct estimates of dose probability:

- `dose_mean` is the posterior expectation of `p(beta)`.
- `plugin_dose_probability` evaluates `p` at the posterior mean slope.

These generally differ. The available guide does not resolve which convention
the native allocator uses, so both are exposed explicitly. `log_evidence`
integrates the likelihood without binomial coefficients against the normalized
uniform prior; it is not a binomial-data marginal probability including those
coefficients. Stored arrays are read-only.

Python uses adaptive one-dimensional quadrature in place of native MCMC.
Likelihood scaling protects the normalizer against underflow, and centered
moments avoid cancellation in a concentrated posterior variance. Quantiles
are transformed and ordered separately for each dose, including doses where
probability decreases as the slope increases. Integration failures raise an
error rather than returning an unchecked fit.

Curves accept 1-100 dose levels and `abs(alpha) <= 50`. Fitting permits up to
10,000 subjects and a uniform prior interval contained in `[0, 3]`; narrowing
that interval is an explicit Python option. Predictions allow at most 200,000
slope values and 200,000 slope-dose pairs. Fitting also caps likelihood
evaluations at 200,000. These limits bound memory and work; this implementation
does not start parallel workers. `integration_error` is the sum of the
unnormalized quadrature error estimates for the normalizer and first and
centered second moments, not a confidence bound on all returned quantities.

## Single-outcome dose decisions

`bcrm_decision` takes an explicit vector of estimated probabilities and the
cumulative complete-outcome subject counts at each dose. Supply either posterior
mean probabilities or probabilities at the mean slope deliberately; the helper
does not silently select a convention or refit the posterior.

```python
from mdanderson_stats import bcrm_decision

decision = bcrm_decision(
    fit.dose_mean,
    [2, 4, 6, 4, 0, 0],
    target=0.2,
    max_subjects=24,
    min_subjects=18,
    cohort_size=2,
    stop_at_target=6,
    selection="nearest",
    max_increment=1,
)
# next_index is a zero-based dose index, or None if the trial should stop.
```

Selection may be `below` (highest probability at or below the target), `above`
(lowest at or above), or `nearest`. The default is `below`, as for native
toxicity targeting. Exact equality qualifies. Nearest ties within floating-point
roundoff choose the lower dose index; these equality and tie conventions are
explicit Python behavior.
If the requested side has no qualifying dose, the helper uses the lowest dose
for `below` or the highest for `above`, with `target_attainable=False`. The
lowest-dose fallback is documented for native stage one; the highest-dose
fallback is an explicit Python convention.

Before any subjects are treated, `start_index` controls allocation. Later,
escalation is capped at `max_increment` levels above the **highest dose already
tried**, not above the last dose. `target_index` reports the unrestricted target
or fallback and `next_index` reports the capped allocation. Reaching the sample
cap stops the trial. Once `min_subjects` is reached, sufficient cumulative
enrollment at the current target also stops it. This count is not required to
come from consecutive cohorts. Subject counts and sample-size limits must be
whole cohorts. The helper handles only single-outcome/stage-one decisions.

For optional extra allocation to an extreme dose, the simulation guide gives
`bcrm_extreme_allocation_probability(target_fraction, allocated_fraction,
correction=2)`. It evaluates
`p_T ** (1 + correction * (p_o - p_T))`, where `p_T` is the requested allocation
fraction and `p_o` is the observed allocation fraction at that dose. The result
is clipped to `[0.1, 0.5]`; setting correction to zero returns the target after
clipping. The target is required to lie strictly inside `(0, 1)` because the
source formula is undefined for some zero-target cases; observed allocation
fractions may lie in `[0, 1]`. Correction is finite and nonnegative. This
returns a randomization probability only: it does not select a dose, adjust an
efficacy estimate, or reproduce the native trial controller.

Inputs are scalars or bounded one-dimensional vectors with at most 200,000
values. The probability for each extreme dose is calculated separately.

```python
from mdanderson_stats import bcrm_extreme_allocation_probability

allocation = bcrm_extreme_allocation_probability(0.2, [0.1, 0.2, 0.3])
assert allocation[0] > 0.2 > allocation[2]
```

## Single-outcome cohort simulation and study reports

`mdanderson_stats.bcrm_simulation` composes `BCRMCurve`, deterministic
quadrature posterior updates, and `bcrm_decision` into reproducible
single-outcome cohort trials (`simulate_bcrm_trial`), multi-trial operating
characteristics (`simulate_bcrm`), and saved JSON/HTML study reports
(`build_bcrm_study_report`, `load_bcrm_study_report`).

`BCRMDesign` captures the curve, target, cohort size, stopping limits,
selection rule, slope prior bounds, and an explicit `estimate_rule`
(`"posterior_mean"` or `"plugin_mean_slope"`) because the native guide does not
resolve which estimate `bCRMmodel.exe` passes to its allocator. Preset helpers
`bcrm_goodman_design()` and `bcrm_goodman_scenarios()` expose the six-dose
Goodman (1995) toxicity-only design and Curves 1–6 from Section 4.1 (Table 4-1)
of the bundled bCRM Simulation Test Results (`bCRMTestResultsv1r3m0.pdf`).

```python
from mdanderson_stats.bcrm_simulation import (
    bcrm_goodman_design,
    bcrm_goodman_scenarios,
    build_bcrm_study_report,
    simulate_bcrm_trial,
)

design = bcrm_goodman_design(estimate_rule="posterior_mean")
scenarios = bcrm_goodman_scenarios()
trial = simulate_bcrm_trial(design, scenarios[0].true_probabilities, seed=42)
report = build_bcrm_study_report(design, scenarios[:2], trials=200, seed=42)
report.save_json("bcrm_study.json")
report.save_html("bcrm_study.html")
```

Within a simulation run, intermediate posterior expectations use a composite
16×16 Gauss-Legendre rule paired with an embedded 8-node check, falling back to
adaptive `fit_bcrm` whenever the difference exceeds `1e-10`; the final trial
summary always attaches the full `fit_bcrm` posterior. All returned arrays are
read-only, and identical integer seeds replay bit-for-bit identically. Saved
study reports explicitly record that bivariate `Psi` association modeling,
two-stage MTD/MED transitions, extreme-dose futility stopping, and post-trial
four-parameter logistic fitting remain undocumented `bCRMmodel.exe` internals.

## Bivariate model, two-stage control, futility, and 4PL (`bcrm_bivariate`)

`mdanderson_stats.bcrm_bivariate` implements the complete native two-outcome
and post-trial estimation workflows recovered from `bCRMmodel.exe` v0.1.4:

- **Native allocator estimate convention**: Native `bCRMmodel.exe` passes the
  posterior expectation `E[p_j(beta)]` (`dose_mean`), not the plug-in
  `p_j(E[beta])`, to its MTD and MED allocators.
- **Bivariate toxicity/efficacy model (`BCRMBivariateCurve`, `fit_bcrm_bivariate`)**:
  In two-outcome mode (`outcome-type = 2`), `bCRMmodel.exe` averages the
  toxicity and efficacy transformed dose vectors,
  $x_j = \frac{1}{2}(x_j^{\text{tox}} + x_j^{\text{eff}})$, and fits two
  one-dimensional bounded logistic posteriors (`Beta1` and `Beta2`) over
  `Uniform[0, 3]` sharing $x_j$. When `tox_eff_allowed=True` (default), both
  outcomes use all subjects; when `tox_eff_allowed=False`, `Beta2` conditions
  exclusively on non-toxic subjects ($P(\text{Eff} \mid \text{No Tox})$).
- **Native `Psi` and `s.d.Psi` (`bcrm_psi_summary`)**: In `bCRMmodel.exe`,
  `Psi` does not enter a bivariate copula; it is a standalone joint-event rate
  summary for $k = \#\{i : \text{Tox}_i = 1 \land \text{Eff}_i = 1\}$ out of
  $N$ subjects: $\hat{\psi} = k / N$ (`0.5` when $N = 0$) with observed-information
  standard error $\text{s.d.}(\hat{\psi}) = (1 + k / \hat{\psi}^2 + (N - k) / (1 - \hat{\psi})^2)^{-1/2}$.
- **Empirical extreme-dose futility (`bcrm_futility_check`)**: Once both
  extreme doses (lowest and highest) enroll at least `min_hilow` subjects,
  `bCRMmodel.exe` stops for futility (`"Drug is ineffective - stopping"`)
  strictly when the observed empirical proportion difference satisfies
  $y_{D-1}/n_{D-1} - y_0/n_0 < \text{min\_diff}$ (on efficacy for
  `futility_mode="efficacy"` or toxicity for `futility_mode="toxicity"`).
  Exact equality continues.
- **Native extreme-dose allocation (`bcrm_native_extreme_allocation_probability`)**:
  Evaluates $p_T^{1 + \gamma(p_o - p_T)}$ clamped to
  $[0.25\,p_T,\; \min(0.5,\, 4\,p_T)]$.
- **Two-stage MTD→MED controller (`bcrm_two_stage_decision`, `simulate_bcrm_bivariate`)**:
  Runs Phase 1 (MTD targeting) until either `n[MTD] >= max_subj_at_mtd` with
  `N >= min_size_phase1` or `N > max_size_phase1`, then enters Phase 2 seeking
  the MED among doses $\le \text{MTD}$ with estimated efficacy $\ge \text{target\_eff}$.
  When no dose $\le \text{MTD}$ meets `target_eff`, allocation remains at `MTD`
  (Phase 1*) up to `max_subj_at_mtd2`; otherwise it allocates `MED` up to
  `max_subj_at_med`.
- **Post-trial four-parameter logistic (`fit_bcrm_4pl`, `bcrm_4pl_probabilities`)**:
  Fits the Hill/Emax curve on physical dose strengths $d$,
  $$p(d; \alpha, \beta, U, L) = L + (U - L)\frac{d^\alpha}{d^\alpha + \beta^\alpha},$$
  over $0 \le \alpha \le 20$, $\beta > 0$, $0.001 \le L < U \le 0.999$ via
  Nelder–Mead Simplex MLE for `(Alpha, Beta, Upper, Lower)` and
  Metropolis–Hastings over the native uniform prior ($\alpha \sim U[0, 20]$,
  $\beta \sim U[0.5 d_{\min}, 1.5 d_{\max}]$, $(L, U)$ uniform on
  $0.001 \le L < U \le 0.999$) for equal-tailed credible intervals and the
  posterior mean curve `(Curve, CurveL, CurveU)`.

```python
from mdanderson_stats.bcrm_bivariate import (
    BCRMBivariateCurve,
    BCRMBivariateDesign,
    fit_bcrm_4pl,
    simulate_bcrm_bivariate_trial,
)

curve = BCRMBivariateCurve.create(
    [0.06, 0.10, 0.20, 0.30, 0.50, 0.70],
    [0.10, 0.20, 0.40, 0.60, 0.80, 0.95],
    alpha=3.0,
    doses=[100, 210, 330, 460, 600, 750],
)
design = BCRMBivariateDesign(curve=curve, enable_second=True, fit_4pl=True)
trial = simulate_bcrm_bivariate_trial(
    design,
    true_tox=[0.06, 0.10, 0.20, 0.30, 0.50, 0.70],
    true_eff=[0.10, 0.20, 0.40, 0.60, 0.80, 0.95],
    seed=42,
)
assert trial.four_pl is not None
```

## Coverage and evidence

All native single-outcome, bivariate, two-stage, extreme-dose allocation,
futility, and post-trial 4PL workflows of `bCRMmodel.exe` v0.1.4 are
implemented and cross-checked against live Wine runs in
`tests/fixtures/bcrm-native-reference.json` and `tests/test_bcrm_bivariate.py`.
Python uses deterministic adaptive quadrature for the one-dimensional `Beta1`
and `Beta2` posteriors rather than native MCMC, so posterior summaries match
`bCRMmodel.exe` within Monte Carlo error without claiming RNG-stream parity.

Independent [base-R reference calculations](../tools/reference_bcrm.R) integrate
the same scalar posterior for the official Goodman skeleton, bounded
asymptotes, and concentrated and boundary posteriors. Their observation counts
are synthetic audit cases, not native simulation results.
