# BMA-CRM skeleton calibration and JASA one-level conduct

`mdanderson_stats.bmacrm_calibration` implements the source-backed skeleton
generation, nonequivalence ranking, Monte Carlo skeleton calibration, and
one-level conduct workflows documented in Lee & Cheung (2009), Yin & Yuan
(2009 JASA), and Pan & Yuan (2017, *Statistics in Medicine*,
`10.1002/sim.6941`, PMC5026535).

## Indifference-interval skeleton generation

`crm_indifference_skeleton` implements Lee & Cheung's (2009) recursion with
exact parity against `dfcrm::getprior` (`research/raw/dfcrm/dfcrm.R`) for both
`"empiric"` (power) and `"logistic"` working models:

```python
from mdanderson_stats.bmacrm_calibration import crm_indifference_skeleton

# Matches dfcrm::getprior(0.05, 0.30, nu=5, nlevel=8, model="empiric")
# Note: prior_mtd is zero-based (4 corresponds to 1-based nu = 5).
skeleton = crm_indifference_skeleton(0.05, 0.30, prior_mtd=4, n_doses=8)
logistic = crm_indifference_skeleton(
    0.05, 0.30, prior_mtd=3, n_doses=8, model="logistic", intercept=3.0
)
```

Parameters:
- `halfwidth`: indifference half-width $\delta$ strictly inside
  `(0, min(target, 1 - target))`.
- `target`: target DLT probability $\phi \in (0, 1)$.
- `prior_mtd`: zero-based prior MTD index in `{0, ..., n_doses - 1}`
  (`nu = prior_mtd + 1` in `dfcrm::getprior`).
- `n_doses`: integer dose count in `[1, 20]`.
- `model`: `"empiric"` (default) or `"logistic"`.
- `intercept`: logistic intercept $a_0$ (default `3.0`); for `model="logistic"`,
  must exceed $\text{logit}(\text{target} + \text{halfwidth})$ so scaled doses
  remain strictly negative.

Returns a read-only `FloatArray`. Underflow or rounding to `0.0` or `1.0`
raises `ArithmeticError`.

## Skeleton nonequivalence measure `Q`

Two power-model skeletons $p$ and $p'$ are likelihood-equivalent if
$p'_j = p_j^c$ for a constant $c > 0$, i.e. $\log(p'_j) = c \log(p_j)$ for
all doses $j = 1, \dots, J$. Pan & Yuan (2017, Section 2.4) transform each
skeleton $p_k$ to $q_k = \log(p_k)$, regress each $q_k$ on the remaining
$K - 1$ log-skeletons to obtain $R_k^2$, and define:

$$
\bar{R}^2 = \frac{1}{K} \sum_{k=1}^K R_k^2, \qquad
Q = 1 - \bar{R}^2 = \frac{1}{K} \sum_{k=1}^K (1 - R_k^2).
$$

Note: the JATS XML of PMC5026535 (`FD11`) omits `1 -` in the rightmost sum;
the preceding prose and Sections 2.4, 3.1, and 3.2 unambiguously establish
$Q = 1 - \bar{R}^2$ ($Q = 0$ for equivalent skeletons; larger $Q$ indicates
more diverse skeletons).

```python
from mdanderson_stats.bmacrm_calibration import bmacrm_skeleton_nonequivalence

neq = bmacrm_skeleton_nonequivalence(
    [
        crm_indifference_skeleton(0.02, 0.30, 2, 8),
        crm_indifference_skeleton(0.14, 0.30, 4, 8),
        crm_indifference_skeleton(0.15, 0.30, 7, 8),
    ],
    include_intercept=True,
)
print(neq.r_squared, neq.mean_r_squared, neq.nonequivalence)
```

Explicit regression convention (`include_intercept`):
- `include_intercept=True` (default): ordinary least squares with an intercept,
  matching Weisberg (2005, pp. 214–216) cited in Eq. (5) and base R's
  `summary(lm(q[, k] ~ q[, -k]))$r.squared`. Saturated ($Q = 0$) whenever
  $J \le K$.
- `include_intercept=False`: through-the-origin OLS with uncentered
  $R_k^2 = 1 - \text{RSS}_k / \sum_j q_{kj}^2$, matching $\log(p'_j) = c \log(p_j)$
  directly and base R's `summary(lm(q[, k] ~ q[, -k] - 1))$r.squared`. Saturated
  only when $J < K$.

Source boundary note: Pan & Yuan (2017, Section 3.1) do not state whether their
R implementation included an intercept, and report `Q = 0.03` for their three
rounded empirical skeletons, whereas base-R `lm()` on those exact printed
vectors gives `Q = 0.00456` with intercept and `Q = 0.00399` without intercept.
Both confirm near-equivalence, and both conventions are exposed explicitly.

## Two-stage skeleton calibration and reports

`calibrate_bmacrm_skeletons` implements Pan & Yuan's (2017, Section 2.4)
two-stage procedure:

1. Build `K` pools of `crm_indifference_skeleton` candidates across
   `halfwidths` (defaulting to `[0.02, 0.03, ..., 0.15]` when `0.15 < target < 0.85`,
   otherwise requiring explicit `halfwidths`) using `prior_mtds` (defaulting to
   zero-based `round((k + 1) * n_doses / n_skeletons) - 1`).
2. Rank candidate `K`-skeleton sets by descending `Q`.
3. Evaluate the top `top_n` sets (default `20`) across `scenarios` using
   complete-outcome trials with common random numbers per scenario, reporting
   Monte Carlo standard errors (`scenario_pcs_mcse`, `average_pcs_mcse`),
   early-stop rates, mean patients at the true MTD, and mean toxicities.
4. Select the recommended skeleton set maximizing either `average_pcs`
   ("optimal", default) or `minimax_pcs` ("minimax").

```python
from mdanderson_stats.bmacrm_calibration import (
    calibrate_bmacrm_skeletons,
    load_bmacrm_calibration_json,
    save_bmacrm_calibration_report,
)

result = calibrate_bmacrm_skeletons(
    scenarios=[
        [0.06, 0.15, 0.30, 0.55, 0.60, 0.65, 0.68, 0.70],
        [0.02, 0.03, 0.05, 0.07, 0.30, 0.50, 0.70, 0.80],
    ],
    target=0.30,
    n_skeletons=3,
    top_n=5,
    cohorts=10,
    cohort_size=3,
    trials=50,
    rng=2026,
)
print(result.recommended.halfwidths, result.recommended.average_pcs)
save_bmacrm_calibration_report(result, "calibration.json")
save_bmacrm_calibration_report(result, "calibration.html")
reloaded = load_bmacrm_calibration_json("calibration.json")
```

Candidate-set safeguard (`candidate_mode`):
- `"distinct_combinations"` (default): strictly increasing half-width
  combinations $\binom{S}{K}$. By Theorem 3, any two skeletons sharing the same
  $\delta$ are likelihood-equivalent; allowing duplicates in a $K \ge 3$ set
  produces rank-deficient regressions that artificially inflate $Q = 1 - \bar{R}^2$
  above all genuinely distinct $K$-skeleton sets, and permutations create
  $K!$-way exact $Q$-ties.
- `"distinct_permutations"` and `"cartesian"`: explicitly available for
  ordered-pool or full-grid sensitivity analyses.

## Yin & Yuan (2009 JASA) one-level conduct policy

`bmacrm_jasa_decision` exposes the complete-outcome one-level escalation and
de-escalation algorithm from Yin & Yuan (2009 JASA) and Pan & Yuan (2017,
Section 2.1), distinct from the CRM Suite Appendix II rules in
`bmacrm_decision`:

- Starts at `starting_dose` (zero-based, default `0`) before outcomes accrue.
- Stops for safety (`action="stop"`, `dose=None`) when lowest-dose posterior
  overdose probability exceeds `safety_cutoff` (default `0.9`; `1.0` disables).
- For interim cohorts, computes $j^* = \arg\min_j |\bar{\pi}_j - \phi|$ (lower
  dose wins ties within floating-point roundoff) and moves at most one level
  from `current_dose` toward $j^*$ (`step_limited=True` when $|j^* - \text{current\_dose}| > 1$).
- For `final=True`, selects the dose closest to `target` across all doses
  (`allow_untried_final=True`, matching Section 2.1 of Pan & Yuan 2017) or
  across tried doses only (`allow_untried_final=False`).

Both `conduct_policy="jasa"` (default) and `conduct_policy="crm_suite"` are
supported in `calibrate_bmacrm_skeletons`, alongside `aggregation` in
`{"bma", "bms", "occam"}`.

## Validation and remaining scope

`tools/reference_bmacrm_calibration.R` generates
`tests/fixtures/bmacrm-calibration-reference.json` using pinned
`dfcrm::getprior` (`research/raw/dfcrm/dfcrm.R`), base-R `lm()`, and
independent base-R BMA-CRM scalar quadrature:

- 9 `dfcrm::getprior` cases (`empiric` and `logistic`, boundary `nu`, extreme
  `halfwidth=0.15` at `nu=8` down to `3.85e-224`, custom intercept): matched to
  `rtol=1e-13, atol=1e-15`.
- 12 base-R `lm()` nonequivalence cases (with and without intercept, including
  Theorem 3 equivalence, Pan & Yuan's empirical skeletons, non-power shift, and
  4-skeleton sets): matched to `rtol=1e-12, atol=1e-12`.
- Top-10 `Q`-ranked distinct combinations on Pan & Yuan's `[0.02..0.15]` grid
  under both intercept conventions: exact rank order and `Q` agreement within
  `1e-11`.
- 5 base-R JASA conduct cases (step-limited escalation/de-escalation, stay,
  safety stop, final MTD): exact action/dose match and safety probability
  within `1e-9`.
- Fast composite Gauss-Legendre posterior summaries verified against exact
  `fit_bmacrm` within `1e-11`, and Pan & Yuan (2017) Table 1 benchmark
  consistency checked within Monte Carlo uncertainty.

The online Shiny application (`https://biostatistics.mdanderson.org/shinyapps/BMACRM/`,
catalog entry 133) does not publish its server-side R source, so its hidden
default `prior_sd`, conduct rules, regression intercept choice, and exact
random-sequence outputs remain unverified.
