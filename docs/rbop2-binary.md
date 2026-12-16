# rBOP2 binary efficacy and toxicity

Catalog 150 supports binary efficacy and toxicity two-arm BOP2 designs with
both explicit cutoffs (`rbop2_binary_design`) and recovered parametric
`(lambda, gamma)` cutoff rules (`rbop2_parametric_cutoffs`,
`calibrate_rbop2_binary_parametric`), allocation-ratio look splitting
(`rbop2_arm_looks`), compact stopping-boundary tables
(`rbop2_compact_boundary_table`), paired-endpoint designs
([`rbop2-paired.md`](rbop2-paired.md)), and captured-input JSON/HTML reports
(`rbop2_binary_report`, `rbop2_paired_report`, `replay_rbop2_report`).
The [source review](rbop2-binary-source.md) records the recovered official
source archive, hashes, and resolved discrepancies.

## Explicit-cutoff binary design

```python
from mdanderson_stats import rbop2_binary_design

# Small illustrative design, not a calibrated clinical recommendation.
design = rbop2_binary_design(
    [[1, 1], [2, 2]],  # experimental/control sizes at each look
    prior=[[1, 1], [1, 1]],  # beta shapes, experimental then control
    endpoint="efficacy",
    margin=0,
    lower_cutoffs=[0.25, 0.8],
    upper_cutoffs=[0.8, 0.8],
)
state = design.monitor(2, 1, sample_size=[2, 2])
print(state.probability, state.superior)  # probability is exactly 4/5
table = design.boundary_table()
oc = design.operating_characteristics([0.3, 0.6], control_rate=0.3)
print(oc.overall_positive, oc.expected_total_sample_size)
```

## Automatic parametric `(lambda, gamma)` calibration and reporting

```python
from mdanderson_stats.rbop2_parametric import (
    calibrate_rbop2_binary_parametric,
    rbop2_arm_looks,
    rbop2_beta_prior,
    rbop2_compact_boundary_table,
)

looks = rbop2_arm_looks([20, 40, 60, 80], allocation_ratio=1.0)
prior = rbop2_beta_prior(0.20, 0.20, experimental_ess=1.0, control_ess=1.0)
cal = calibrate_rbop2_binary_parametric(
    looks,
    calibration_prior=prior,
    endpoint="efficacy",
    control_rate=0.20,
    alternative_experimental_rate=0.40,
    margin=-0.05,  # non-inferiority margin
    alpha=0.10,
    monitoring="superiority_and_futility",
)
assert cal.selected_design is not None
compact_rows = rbop2_compact_boundary_table(
    cal.selected_design, monitoring="superiority_and_futility"
)
```

## Model, rules, and constraints

For efficacy, the posterior probability is `P(p_experimental > p_control + margin)`.
For toxicity, it is `P(p_experimental < p_control - margin)`. A positive margin
requires improvement; negative margins support non-inferiority testing. Each
arm's events and non-events update its independent beta prior. `rbop2_beta_prior`
converts prior means `p` and effective sample sizes `n0` to `[p*n0, (1-p)*n0]`.

Parametric cutoffs follow Zhao et al. (2022) and `rBOP2 v1.1.1.0`:
- Lower (futility/toxicity) cutoff: `P_L(n_l) = lam * (n_l / N) ** gamma`.
- Upper (superiority) cutoff under `monitoring="superiority_and_futility"`:
  `P_U(n_l) = 2 * Phi(Z_{(1 + lam) / 2} / sqrt(n_l / N)) - 1`, which equals
  `lam` at the final look `n_L = N`.
- Under `monitoring="futility"`, interim superiority stopping is disabled
  (`P_U(n_l) = 1.0` for `l < L`, `P_U(N) = lam`).

Futility/toxicity stopping uses a strict comparison below the lower cutoff.
Superiority uses an inclusive comparison at or above the upper cutoff (for
`margin > -1`, an upper cutoff of `1.0` never triggers because the continuous
beta-difference probability is strictly below `1.0`). At interim looks a
probability between the cutoffs continues. The final cutoffs must coincide,
making every final state positive or negative. A monitor call at an unscheduled
pair of sample sizes returns `continue`.

`rbop2_arm_looks(total_looks, allocation_ratio)` enforces the exact native
Shiny validation rule (`server.R`): every cumulative look size `n` must divide
into exact positive integers `n_control = n / (1 + r)` and
`n_experimental = n - n_control` in `[1, 200]` with no implicit rounding.
All endpoint observations at a look must be complete; calendar accrual, delayed
outcomes, and random arm-size variation are outside this conditional count model.

Numerical posterior calculations reuse stable beta-difference quadrature and
report estimated absolute errors. Integer-shape, zero-margin comparisons near
a cutoff are resolved by exact rational beta integrals. Returned arrays are
read-only, and deterministic state/work budgets are enforced before evaluation.
