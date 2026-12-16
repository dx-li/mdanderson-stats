# rBOP2 paired endpoints (co-primary efficacy and efficacy-toxicity)

Two-arm BOP2 (`rBOP2`, catalog 150) supports two bivariate binary endpoint
structures modeled by independent arm-specific Dirichlet-multinomial models
over the four elementary outcomes `[(1,1), (1,0), (0,1), (0,0)]`:

1. **`co_primary_efficacy`** (R `Coprimary`; Zhao et al. 2022 *multiple efficacy
   endpoints*, e.g. ORR and PFS6):
   - Marginal posteriors:
     `q1 = P(p_{1,E} > p_{1,C} + margin_1 | data)` and
     `q2 = P(p_{2,E} > p_{2,C} + margin_2 | data)`.
   - Interim stopping (`l < L`):
     - Under `superiority_and_futility`: stop for superiority (select
       experimental) if `q1 >= P_U(n_l)` **or** `q2 >= P_U(n_l)`; otherwise
       stop for futility (select control) if `q1 < P_L(n_l)` **and**
       `q2 < P_L(n_l)`; otherwise continue.
     - Under `futility`: stop for futility if `q1 < P_L(n_l)` **and**
       `q2 < P_L(n_l)`; otherwise continue.
   - Final analysis (`l = L`, cutoff `lambda`): select experimental if
     `q1 >= lambda` **or** `q2 >= lambda`; otherwise select control.

2. **`efficacy_toxicity`** (R `Efftox`; Zhao et al. 2022 *co-primary efficacy
   and toxicity endpoints*, e.g. ORR and TR):
   - Marginal posteriors:
     `q1 = P(p_{eff,E} > p_{eff,C} + margin_eff | data)` and
     `q2 = P(p_{tox,E} < p_{tox,C} - margin_tox | data)`.
   - Toxicity has **no early superiority boundary**.
   - Interim stopping (`l < L`):
     - Stop for futility/toxicity (select control) if `q1 < P_L(n_l)` **or**
       `q2 < P_L(n_l)`.
     - Under `superiority_and_futility`: if neither endpoint crosses `P_L(n_l)`
       and `q1 >= P_U(n_l)`, stop for superiority (select experimental).
     - Otherwise continue.
   - Final analysis (`l = L`, cutoff `lambda`): select experimental if
     `q1 >= lambda` **and** `q2 >= lambda`; otherwise select control.

Note on upstream display discrepancy: `Boundary.R`'s `dect("Efftox")` helper
table prints `experimental` in the `(tox=control, eff=experimental)` cell,
contradicting both `calculation.cpp` (lines 475–484) and `EffToxMoni.Rmd`
(lines 42–47), where crossing the toxicity stopping boundary overrides efficacy
superiority. Python follows `calculation.cpp` and `EffToxMoni.Rmd`.

## Constructing probabilities, priors, and null scenarios

Use `rbop2_paired_probabilities(p1, p2, p12)` to convert marginal and joint
probabilities into the 4-cell multinomial `[p12, p1 - p12, p2 - p12, 1 - p1 - p2 + p12]`
subject to Frechet bounds `max(0, p1 + p2 - 1) <= p12 <= min(p1, p2)`.
Pass those vectors to `rbop2_dirichlet_prior` with effective sample sizes
`experimental_ess` and `control_ess` to build the `(2, 4)` Dirichlet prior
`[experimental, control]`.

When margins are nonzero, `rbop2_paired_null_experimental` constructs the
boundary-null experimental multinomial matching `calculation.cpp` lines
775–808: marginal rates shift by `(margin_1, margin_2)` for
`co_primary_efficacy` and `(margin_eff, -margin_tox)` for `efficacy_toxicity`,
preserving the control dependence ratio `P_{11,C} / (p_{1,C} p_{2,C})`.

## Calibration, monitoring, and operating characteristics

```python
from mdanderson_stats.rbop2_paired import (
    calibrate_rbop2_paired,
    rbop2_dirichlet_prior,
    rbop2_paired_probabilities,
)
from mdanderson_stats.rbop2_parametric import rbop2_arm_looks

looks = rbop2_arm_looks([20, 40, 60, 80], allocation_ratio=1.0)
pc = rbop2_paired_probabilities(0.20, 0.30, 0.10)
pe_alt = rbop2_paired_probabilities(0.40, 0.15, 0.10)
prior = rbop2_dirichlet_prior(pc, pc, experimental_ess=1.0, control_ess=1.0)

cal = calibrate_rbop2_paired(
    looks,
    calibration_prior=prior,
    endpoint="efficacy_toxicity",
    control_probs=pc,
    alternative_experimental_probs=pe_alt,
    alpha=0.10,
    monitoring="superiority_and_futility",
    method="monte_carlo",
    repetitions=10_000,
    seed=1024,
)
assert cal.selected_design is not None
oc = cal.selected_design.simulate_operating_characteristics(
    [pc, pe_alt], [pc, pc], repetitions=10_000, seed=1024
)
print(cal.selected_lam, cal.selected_gamma, oc.overall_positive)
```

- `monitor(experimental_counts, control_counts, sample_size)` accepts either
  marginal count pairs `(x1, x2)` or 4-cell multinomial counts
  `(x11, x10, x01, x00)` for each arm.
- `boundary_table()` returns both marginal boundary tables, compact
  `experimental - control` tables matching `tablebd()`, and the explicit
  `combination_rule` mapping.
- `exact_operating_characteristics` computes deterministic exact 4D multinomial
  dynamic programming for small trials (bounded by `max_work` and a 2,000,000-element
  state tensor limit).
- `simulate_operating_characteristics` uses vectorized NumPy multinomial draws
  with an explicit `seed` (applied independently per scenario so reordering
  scenarios never perturbs estimates) and reports binomial / sample-mean MCSEs.
- `rbop2_paired_report` and `replay_rbop2_report` generate self-contained HTML
  reports and canonical JSON inputs that replay deterministically.

## Validation

`tools/reference_rbop2_recovered.R` independently enumerates all `4^6 = 4,096`
complete 6-patient paired outcome paths on unequal arm sizes `[[2, 1], [4, 2]]`
for all four `(endpoint, monitoring)` combinations with fractional Dirichlet
priors and signed margins `(-0.05, +0.05)`, and all `4^4 = 256` paths for
exact paired calibration on `[[1, 1], [2, 2]]`. All Python exact operating
characteristics and calibrations match the base-R reference within `1e-11`,
and vectorized Monte Carlo simulations agree with exact DP within Monte Carlo
uncertainty.
