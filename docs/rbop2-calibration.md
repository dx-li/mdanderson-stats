# Binary rBOP2 calibration (caller-grid and automatic parametric)

Two calibration interfaces are provided for binary rBOP2 designs:

1. **`calibrate_rbop2_binary`** (`mdanderson_stats.rbop2_calibration`):
   evaluates an arbitrary caller-supplied finite array of lower/upper cutoff
   curves `(candidate, look, 2)`.
2. **`calibrate_rbop2_binary_parametric`** (`mdanderson_stats.rbop2_parametric`):
   automatically searches the recovered Zhao et al. (2022) / `rBOP2 v1.1.1.0`
   parametric `(lam, gamma)` family
   `P_L(n_l) = lam * (n_l / N) ** gamma` and
   `P_U(n_l) = 2 * Phi(Z_{(1 + lam) / 2} / sqrt(n_l / N)) - 1` (or futility-only
   with no early superiority stopping) over either the recovered native grids
   (`rbop2_native_grid(preset="shiny" | "script")`) or caller-supplied 1D grids.

Both methods follow the same statistical objective: among candidates whose
exact overall positive probability under the calibration null is `<= alpha`,
select the one maximizing exact overall positive probability under the
alternative. Ties choose smaller expected total enrollment under the
calibration null, then earlier grid order. No simulation or randomness is used
for binary calibration.

## Boundary-null convention

In `calibrate_rbop2_binary_parametric`, if `null_experimental_rate` is omitted,
it defaults to:
- `control_rate + margin` for `endpoint="efficacy"`
- `control_rate - margin` for `endpoint="toxicity"`

This corrects a missing sign flip in upstream `calculation.cpp` lines 770 and
860, which used `pcon + phi0` for both `Bineff` and `Bintox`. Callers may also
pass an explicit `null_experimental_rate`. Feasibility covers only the declared
null scenario, not a composite null over unknown control rates.

## Native grid presets

`rbop2_native_grid(alpha=0.1, preset="shiny" | "script")` reproduces both
grids present in `rBOP2 v1.1.1.0`:
- `preset="shiny"` (`EndPt_*.R`): 44 `lambda` values from the sorted unique
  union of `seq(0.5, 0.975, 0.025)`, `seq(0.90, 0.99, 0.01)`, and
  `seq(0.80, 0.90, 0.005)`, paired with 21 `gamma` values
  `log(seq(0.70, 0.50, -0.01)) / log(0.5)`.
- `preset="script"` (`Boundary.R` `rBOP2()`): `alpha`-adaptive `lambda` grid
  combining `seq(0.5, 0.95, 0.025)`, `seq(0.90, 0.99, 0.01)`, and
  `seq(0.9 - alpha, 1 - alpha, 0.005)`, paired with 5 `gamma` values
  `log(seq(0.70, 0.50, -0.05)) / log(0.5)`.

## Calibration vs. analysis priors

Both `calibrate_rbop2_binary` and `calibrate_rbop2_binary_parametric` keep
`calibration_prior` and optional `analysis_prior` separate. Feasibility and
selection use `calibration_prior`; when `analysis_prior` differs, operating
characteristics under `analysis_prior` are computed and returned separately
(and `selected_design` uses `analysis_prior`), without promising that the
analysis-prior type-I error stays at `alpha`. If no candidate is feasible,
`selected_design` is `None` while full candidate diagnostics remain available.

```python
from mdanderson_stats.rbop2_calibration import calibrate_rbop2_binary

fit = calibrate_rbop2_binary(
    [[1, 1], [2, 2]],
    calibration_prior=[[1, 1], [1, 1]],
    analysis_prior=[[2, 1], [1, 2]],
    endpoint="efficacy",
    margin=0,
    null_rates=(0.3, 0.3),
    alternative_rates=(0.6, 0.3),
    cutoff_candidates=[
        [[0.25, 0.8], [0.8, 0.8]],
        [[0.25, 0.9], [0.9, 0.9]],
        [[0.05, 0.95], [0.8, 0.8]],
        [[0.6, 0.9], [0.8, 0.8]],
        [[0.25, 0.9], [0.9, 0.9]],
    ],
    alpha=0.2,
)
assert fit.selected_index == 3
```
