# Non-WFMM Performance Profiling & Optimization Report

This document summarizes the profiling-driven optimizations applied to the hottest non-WFMM computational paths in `mdanderson_stats`, together with repeatable benchmark results, numerical equivalence bounds, and deterministic RNG invariance guarantees.

## Benchmark Summary

Measured with `uv run python tools/benchmark_performance.py --repeats 3` (median of 3 runs on Apple Silicon, Python 3.13, NumPy/SciPy float64).

| Workload | Before (ms) | After (ms) | Speedup | Primary Modules Optimized |
| --- | ---: | ---: | ---: | --- |
| `fit_bmacrm` (3 models, 5 doses, 100 calls) | 15,825.6 | 239.7 | **66.03x** | `bmacrm.py` |
| `calibrate_bmacrm_skeletons` (top 10, 100 trials) | 7,660.5 | 1,985.8 | **3.86x** | `bmacrm_calibration.py`, `bmacrm_decision.py` |
| `rounded_tte_bayesian_gof` (gamma, 400×2 draws) | 3,857.9 | 1,311.2 | **2.94x** | `tte_family_bayesian_gof.py`, `_rounded_tte_likelihood.py`, `rounded_tte_bayesian_gof.py` |
| `simulate_tite_boin` (1000 trials, 5 doses, 12 cohorts) | 3,299.8 | 519.4 | **6.35x** | `tite_boin.py`, `tite_boin_trial.py`, `tite_boin_simulation.py`, `_tite_calendar.py`, `boin.py`, `_validation.py` |
| `calibrate_rbop2_binary_parametric` (shiny 44×21, 3 looks) | 2,992.6 | 260.2 | **11.50x** | `beta_comparison.py`, `rbop2_binary.py`, `rbop2_calibration.py`, `rbop2_parametric.py` |
| `simulate_tite_boin12` AL (500 trials, 4 doses, 10 cohorts) | 2,685.0 | 957.0 | **2.81x** | `tite_boin12.py`, `tite_boin12_calendar.py`, `tite_boin12_simulation.py` |
| `calibrate_rbop2_paired` MC (script grid, 5000 reps) | 2,316.4 | 280.2 | **8.27x** | `beta_comparison.py`, `rbop2_binary.py`, `rbop2_paired.py` |
| `simulate_boin_combination` (1000 trials, 3×4, 15 cohorts) | 1,754.7 | 153.0 | **11.47x** | `boin.py`, `boin_combination.py`, `boin_combination_simulation.py`, `keyboard_combination.py` |
| `rounded_tte_bayesian_gof` (weibull, 400×2 draws) | 1,215.6 | 637.0 | **1.91x** | `_rounded_tte_likelihood.py`, `rounded_tte_bayesian_gof.py` |
| `simulate_keyboard_combination` (1000 trials, 3×4, 15 cohorts) | 1,067.8 | 220.5 | **4.84x** | `keyboard_combination.py`, `keyboard_combination_simulation.py` |
| `Rbop2PairedDesign.exact_operating_characteristics` (2 looks) | 318.8 | 30.4 | **10.48x** | `beta_comparison.py`, `rbop2_binary.py`, `rbop2_paired.py` |
| `calibrate_imom_shape` (20 calls) | 147.9 | 54.9 | **2.70x** | `bfmonitor_calibration.py` |
| **TOTAL (12 flagship workloads)** | **43,142.6** | **6,649.3** | **6.49x** | |

---

## Optimization Breakdown

### 1. Vectorized Adaptive Gauss–Kronrod Quadrature for BMA-CRM (`bmacrm.py`, `bmacrm_calibration.py`, `bmacrm_decision.py`)
- **Hotspot**: `cProfile` showed `fit_bmacrm` spent >95% of time in scalar Python callbacks from `scipy.integrate.quad_vec`, evaluating `_logistic_terms` twice per quadrature point and entering `np.errstate` over 260,000 times per 20 fits. In `calibrate_bmacrm_skeletons`, `_fast_model_summary` spent ~70% of time allocating tiny NumPy arrays in the Newton loop and calling `scipy.special.logsumexp` and `np.isclose` on 3–5 element arrays.
- **Optimization**:
  - Replaced scalar `quad_vec` in `bmacrm._fit_model` with a vectorized adaptive 21-point Gauss–Kronrod (QUADPACK G10–K21) integrator that evaluates all initial segments (`n_segments × 21` points) in a single batched NumPy pass and bisects only segments exceeding `max(1e-11, 2e-9 * |I|)` with identical QUADPACK error estimation and `_Budget` evaluation accounting.
  - Split `_logistic_terms` into specialized `_logistic_t_log_failure` (for likelihood/quadrature) and `_logistic_t_r_curv` (for mode/curvature) to skip unused derivatives and avoid unnecessary `np.errstate` context managers.
  - Replaced NumPy-per-iteration Newton updates in `bmacrm_calibration._fast_model_summary` with a pure-Python scalar loop over active dose entries, precomputed base 40-point Gauss–Legendre nodes/weights (`_FAST_BASE_XS`, `_FAST_BASE_WS`), replaced `scipy.special.logsumexp` on 2–5 model weights with direct max-shifted normalization, and replaced `np.isclose` in `bmacrm_decision._nearest_dose` with the exact equivalent algebraic tie tolerance `8 * eps * (1 + minimum)`.

### 2. Batched 4-Panel GK21 Beta Comparison & rBOP2 Calibration / 4D DP (`beta_comparison.py`, `rbop2_binary.py`, `rbop2_calibration.py`, `rbop2_parametric.py`, `rbop2_paired.py`)
- **Hotspot**: In `calibrate_rbop2_binary_parametric` and `calibrate_rbop2_paired`, ~85% of runtime was spent inside `beta_comparison._ordering` calling scalar `scipy.integrate.quad` (~950,000 Python integrand calls per calibration). Secondary hotspots included re-instantiating/validating `Rbop2BinaryDesign`/`Rbop2PairedDesign` inside the `(lam, gamma)` grid loops and element-by-element Python loops for `_kernel` and 4D paired-state convolution.
- **Optimization**:
  - Implemented chunked 4-panel vectorized adaptive GK21 in `beta_comparison._ordering_batch` and `_shifted_ordering_batch`, evaluating `scipy.special.betainc`/`betaincc` in C across `(chunk × 4 × 21)` nodes at once and seeding a QUADPACK adaptive heap only for rare panels exceeding `tolerance / 4`.
  - Vectorized `rbop2_binary._look_surface` (calling `compare_beta_difference` once per look instead of per `(e, c)` cell, and exploiting exact upper/lower-triangle antisymmetry when `margin == 0`, `ne == nc`, and `prior[0] == prior[1]`), vectorized `_kernel`, and precomputed transition kernels once in `rbop2_calibration.calibrate_rbop2_binary`.
  - Hoisted `info`, `sqrt(info)`, and `norm.ppf` outside the `(lam, gamma)` calibration loops in `rbop2_parametric.py` and `rbop2_paired.py`, avoiding redundant design re-validation.
  - Accelerated `rbop2_paired._convolve_paired_state` via BLAS `T_e @ alive_2d @ T_c.T` dense 2D-convolution matrices when within the 2M-element work cap (falling back to nonzero-only slicing otherwise).

### 3. Per-Design Lookup Caches & Zero-Allocation Bivariate Isotonic Regression (`boin.py`, `boin_combination.py`, `boin_combination_simulation.py`, `keyboard_combination.py`, `keyboard_combination_simulation.py`)
- **Hotspot**: In `simulate_boin_combination`, `BOINDesign.boundary_table` was recomputed 7,500+ times (34% of runtime), and `keyboard_combination._biviso` consumed 41% of BOIN-comb and 58% of Keyboard-comb simulation time due to NumPy slicing and array creation inside Dykstra–Robertson iterations.
- **Optimization**:
  - Added lazy per-instance caches on frozen `BOINDesign` (`_boundary_cache`, `_overdose_cache`), `BOINCombDesign` (`_interval_cache`), and `KeyboardCombDesign` (`_overdose_cache`, `_report_overdose_cache`, `_neighbor_score_cache`, `_paper_mass_cache`). Public boundary tables still return read-only copies (`_owned`).
  - Rewrote `keyboard_combination._biviso` using flat Python lists and monotone-skipping in-place `_pava_list`, eliminating all NumPy allocations inside the Dykstra–Robertson convergence loop while preserving the exact `2e-12` stopping criterion.
  - Added fast internal simulation paths for exact `BOINCombDesign` and `KeyboardCombDesign` instances in `simulate_boin_combination` and `simulate_keyboard_combination` that use precomputed integer elimination cutoffs, update the sticky elimination mask incrementally at the newly enrolled cell `(i, j)`, and preserve the exact RNG call sequence (including `key1`–`key4` tie-breaking and titration).

### 4. TITE-BOIN & TITE-BOIN12 Calendar Simulation Loops (`_validation.py`, `tite_boin.py`, `tite_boin_trial.py`, `tite_boin_simulation.py`, `_tite_calendar.py`, `tite_boin12.py`, `tite_boin12_calendar.py`, `tite_boin12_simulation.py`)
- **Hotspot**: `cProfile` showed `simulate_tite_boin` spent >70% of time in `_validation.finite`/`count`/`scalar`, `np.broadcast_arrays` inside scalar `tite_boin_estimate` calls, redundant `toxicity_followup_weights` calls on empty pending vectors, and discarded `BOINSelection` quantile/interval fits. `simulate_tite_boin12` spent >60% of time in `np.isin` validation, calling `_inputs`/`_endpoint` twice per look inside `tite_boin12_decision`, per-patient Python loops in `_histories`, and discarded `TITEBOIN12CalendarStep` snapshots.
- **Optimization**:
  - Added fast paths in `_validation.scalar`, `finite`, and `count` for native Python `int`/`float` scalars and already-typed NumPy arrays.
  - Added a scalar fast path in `tite_boin_estimate`, hoisted trimester validation out of the per-dose loop in `tite_boin_decision`, added `BOINDesign._select_mtd_dose_only`, and added a `record_steps=False` fast replay path for `simulate_tite_boin`.
  - Replaced `np.isin` in `tite_boin12._inputs` with direct integer/float range checks, refactored `_posterior_from_endpoints` / `_tite_boin12_decision_core` so `_inputs` and `_endpoint` run once per look, vectorized `tite_boin12_calendar._histories_vec` and `_pending_next_look` using precomputed patient deadline arrays, and disabled unused step-snapshot construction during `simulate_tite_boin12`.

### 5. Vectorized Rounded-TTE Likelihood & Gamma Tail (`tte_family_bayesian_gof.py`, `_rounded_tte_likelihood.py`, `rounded_tte_bayesian_gof.py`)
- **Hotspot**: `_log_regularized_gamma_tail` looped element-by-element over `log_x` calling scalar `gammainc`/`gammaincc` (66% of Gamma rounded-TTE runtime), while `rounded_tte_log_probabilities` looped element-by-element calling `_log_difference` (instantiating `np.finfo(float)` >320,000 times per fit) and re-validated constant interval arrays on every elliptical-slice proposal.
- **Optimization**:
  - Vectorized `_log_regularized_gamma_tail` over all ordinary entries in one C `gammainc`/`gammaincc` call, invoking the scalar series / continued-fraction / asymptotic tail fallback only for rare underflow or out-of-range entries (preserving identical `work_counter` increments).
  - Hoisted `_PRECISION_EPS32` and `_NEG_LOG_2` constants, vectorized interval log-differences (`_log_difference_vec`), and routed pre-validated calls in `rounded_tte_bayesian_gof` through `_rounded_tte_log_probabilities_unchecked`.

### 6. Vectorized iMOM Morita ESS Grid Calibration (`bfmonitor_calibration.py`)
- **Hotspot**: `calibrate_imom_shape` evaluated 48 `geomspace(lo, hi, 48)` shape candidates sequentially using scalar `scipy.integrate.quad` on NumPy scalar closures.
- **Optimization**:
  - Replaced NumPy scalar math inside `_imom_mean_gap`'s `quad` integrands with `math.exp`/`math.log`/`math.log1p` and added `_imom_ess_batch` to evaluate all 48 bracketing grid points in a single vectorized GK21 batch (with automatic fallback to `_imom_mean_gap` on any extreme point).

---

## Numerical Equivalence & RNG Invariance Guarantees

All optimizations preserve:

1. **Exact mathematical semantics**:
   - Cached lookup paths (`BOINDesign`, `BOINCombDesign`, `KeyboardCombDesign`, `tite_boin_estimate`, `tite_boin12`, `_logistic_t_log_failure`, `_logistic_t_r_curv`, `_log_regularized_gamma_tail`, `rounded_tte_log_probabilities`) agree with uncached/scalar evaluations to `<= 1e-14` (bit-for-bit on integer/discrete decisions).
   - Vectorized quadrature and linear-operator paths (`fit_bmacrm`, `compare_beta_binomial`, `compare_beta_difference`, `_convolve_paired_state`, `_biviso`, `_imom_ess_batch`) match independent `scipy.integrate.quad` and naive references within float64 tolerances (`<= 1e-11` to `<= 1e-14`, bounded by each API's declared quadrature tolerance).
2. **Exact deterministic RNG stream invariance**:
   - Every simulation routine (`simulate_boin_combination`, `simulate_keyboard_combination`, `simulate_tite_boin`, `simulate_tite_boin12`, `calibrate_bmacrm_skeletons`, `calibrate_rbop2_paired`, `rounded_tte_bayesian_gof`) draws from the supplied `np.random.Generator` in the exact same order and count, producing bit-for-bit identical trajectories and identical post-simulation generator states.
3. **Immutability & API safety**:
   - All public output arrays remain read-only (`writeable=False`), all input validation errors and work/memory budgets are unchanged, and simulation fast paths activate only on exact design classes (`type(design) is ...`) so custom subclasses continue using overridden methods.

## Reproducing Benchmarks & Equivalence Checks

```bash
# Run numerical equivalence and RNG invariance suite
uv run --extra plot pytest -W error tests/test_performance_equivalence.py

# Run repeatable wall-clock benchmarks (median of 3 runs)
uv run python tools/benchmark_performance.py --repeats 3
```
