# Lean 4 Formalizations (`lean/`)

This repository includes a self-contained Lean 4 (`leanprover/lean4:v4.36.0`) formal verification package under `lean/` that proves core mathematical, decision-theoretic, and architectural invariants of the Python biostatistics implementations in `src/mdanderson_stats/`.

## Design Principles

- **Core Lean 4 only (`Init` / `Std`)**: zero Mathlib dependency, zero network downloads at build time, fast incremental builds.
- **Zero `sorry`, zero `admit`, zero custom `axiom`**: every theorem is machine-checked end-to-end by the Lean 4 kernel.
- **Exact rational (`Rat`) and structural modeling**: proofs certify exact boundary logic, probability simplex conservation, monotonicity, shrinkage, and train/test leakage isolation—complementing numerical reference and property tests in `tests/`.

## Building and Verifying

Ensure Lean 4 / `lake` (from `elan`, toolchain `leanprover/lean4:v4.36.0` pinned in `lean/lean-toolchain`) is on your `PATH`:

```bash
export PATH="$HOME/.elan/bin:$PATH"
cd lean
lake build
```

You can also build individual verification modules:

```bash
cd lean
lake build MDAndersonStats.RBOP2 MDAndersonStats.CondiS MDAndersonStats.ConjugateESS
```

To run the Python↔Lean verification bridge (which audits every `lean/MDAndersonStats/*.lean` source file for zero `sorry`/`admit`/custom `axiom`, checks theorem coverage, validates Python↔Lean numerical agreement on key invariants, and runs `lake build` when `lake` is installed):

```bash
uv run pytest -W error tests/test_lean_formalizations.py
```

## Module & Theorem Traceability

### `MDAndersonStats.Core` (`lean/MDAndersonStats/Core.lean`)

Shared exact-rational probability predicates (`IsProb`, `IsStrictProb`, `IsSimplex`), exact empirical proportions (`empiricalRate`), and `Nat → Rat` positivity/non-negativity lemmas used across all verification modules.

| Lean Symbol / Theorem | Certified Invariant | Python Modules |
| --- | --- | --- |
| `IsProb`, `IsStrictProb`, `IsSimplex` | `[0, 1]`, `(0, 1)`, and simplex probability predicates | All trial-design and inference modules |
| `isProb_of_strict`, `isProb_zero`, `isProb_one` | Strict probabilities and endpoints `0, 1` lie in `[0, 1]` | `beta_binomial.py`, `rbop2_binary.py`, `condis.py` |
| `natCast_pos_of_pos`, `natCast_nonneg`, `natCast_ne_zero_of_pos` | Exact cast positivity/non-negativity for sample-size denominators | `boin.py`, `conjugate_ess.py`, `condis.py` |

### `MDAndersonStats.RBOP2` (`lean/MDAndersonStats/RBOP2.lean`)

Certifies two-arm randomized BOP2 and sequential Phase II Bayesian monitoring rules.

| Lean Theorem | Certified Invariant | Python Modules |
| --- | --- | --- |
| `upper_one_never_triggers_superiority` | Open-support upper endpoint: when `pU = 1` and `p < 1`, neither `p ≥ pU` nor `p > pU` triggers superiority | `src/mdanderson_stats/rbop2_binary.py`, `src/mdanderson_stats/rbop2_parametric.py` |
| `lower_zero_never_triggers_futility` | Open-support lower endpoint: when `pL = 0` and `p > 0`, `p ≤ pL` never triggers futility | `src/mdanderson_stats/rbop2_binary.py`, `src/mdanderson_stats/rbop2_paired.py` |
| `open_support_unit_cutoffs_continue` | Under `0 < p < 1`, cutoffs `(0, 1)` always yield `continue` | `src/mdanderson_stats/rbop2_binary.py` |
| `futility_superiority_exclusive` | Under `pL < pU`, no single posterior `p` can satisfy both `p ≤ pL` and `p ≥ pU` | `src/mdanderson_stats/rbop2_binary.py`, `src/mdanderson_stats/bop2_binary.py` |
| `decideLook_continue_between` | Any posterior strictly between `pL` and `pU` yields `continue` | `src/mdanderson_stats/rbop2_binary.py`, `src/mdanderson_stats/bop2_binary.py` |
| `evalSequentialLooks_early_stop_absorbs` | Once an interim look stops (`futility` or `superiority`), trailing looks cannot alter the outcome | `src/mdanderson_stats/rbop2_binary.py`, `src/mdanderson_stats/bop2_binary.py` |
| `futility_cutoff_monotone`, `superiority_cutoff_antitone` | Raising `pL₁ ≤ pL₂` expands futility stopping; lowering `pU₂ ≤ pU₁` expands superiority stopping | `src/mdanderson_stats/rbop2_binary.py`, `src/mdanderson_stats/rbop2_calibration.py` |
| `stoppingDistribution_isSimplex`, `stoppingDistribution_bounds` | Path probabilities `(pFut, pSup, pInc)` form a simplex with `pFut + pSup ≤ 1` and `0 ≤ pInc ≤ 1` | `src/mdanderson_stats/rbop2_binary.py`, `src/mdanderson_stats/bfmonitor_report.py` |
| `futility_only_complement_efficacy` | In `futility_only` mode (`pSup = 0`), `1 - pFut = pInc` identically (`complement_efficacy` policy) | `src/mdanderson_stats/bfmonitor_report.py` |
| `superiority_only_complement_inconclusive` | In `superiority_only` mode (`pFut = 0`), `1 - pSup = pInc` | `src/mdanderson_stats/bfmonitor_report.py` |
| `armSplit_experimental_le`, `armSplit_conservation` | Integer allocation splitting `nE = (r * n) / (r + 1)`, `nC = n - nE` satisfies `nE ≤ n` and `nE + nC = n` | `src/mdanderson_stats/rbop2_parametric.py`, `src/mdanderson_stats/rbop2_paired.py` |

### `MDAndersonStats.CondiS` (`lean/MDAndersonStats/CondiS.lean`)

Certifies conditional-survival restricted-mean imputation, Kaplan-Meier survival monotonicity, and train/test leakage isolation.

| Lean Theorem | Certified Invariant | Python Modules |
| --- | --- | --- |
| `condis_preserves_observed_events` | Observed events (`event = true`) retain their exact input time | `src/mdanderson_stats/condis.py` |
| `condis_censoring_lower_bound` | For `r ≥ 0`, `obsTime ≤ condisImpute obs r` unconditionally | `src/mdanderson_stats/condis.py`, `src/mdanderson_stats/condis_study.py` |
| `condis_nonneg` | Non-negative observed times with non-negative residuals remain non-negative | `src/mdanderson_stats/condis.py` |
| `condis_horizon_bound` | Clamped residual `r ≤ horizon - obsTime` guarantees `condisImpute obs r ≤ horizon` | `src/mdanderson_stats/condis.py` |
| `kmFactor_isProb`, `kmUpdate_monotone` | Each valid Kaplan-Meier step `s * (1 - d / n)` (`d ≤ n, n > 0`) stays in `[0, 1]` and is `≤ s` | `src/mdanderson_stats/condis.py`, `src/mdanderson_stats/expsurv.py` |
| `kmCurveFrom_all_isProb`, `kmCurveFrom_antitone`, `kmCurve_antitone` | Iterating `kmUpdate` from `S(0) = 1` produces a non-increasing curve in `[0, 1]` | `src/mdanderson_stats/condis.py`, `src/mdanderson_stats/expsurv.py` |
| `train_only_leakage_free`, `train_only_pipeline_leakage_free` | Fitting preprocessing + predictor solely on `train` makes predictions strictly invariant to held-out test-set replacement `(test1, test2)` | `src/mdanderson_stats/condis_study.py` (`fit_condis_prediction_model`, `predict_condis_survival_time`) |

### `MDAndersonStats.ConjugateESS` (`lean/MDAndersonStats/ConjugateESS.lean`)

Certifies conjugate Beta-Binomial and Dirichlet-Multinomial prior/posterior effective sample size (ESS), posterior-mean shrinkage, monotonicity, and simplex conservation.

| Lean Theorem | Certified Invariant | Python Modules |
| --- | --- | --- |
| `betaMean_is_strict_prob`, `betaPosteriorMean_is_strict_prob` | Beta prior and conjugate posterior means lie strictly in `(0, 1)` for `a, b > 0` | `src/mdanderson_stats/beta_binomial.py`, `src/mdanderson_stats/boin12.py`, `src/mdanderson_stats/uboin.py` |
| `betaESS_pos`, `betaESS_additive` | `Beta(a, b)` ESS `a + b > 0` and updating with `(y, n)` adds exactly `n` | `src/mdanderson_stats/conjugate_ess.py`, `src/mdanderson_stats/bayes_ess_study.py` |
| `betaPosteriorMean_convex_combination` | Posterior mean equals `(ESS/(ESS+n)) * priorMean + (n/(ESS+n)) * (y/n)` | `src/mdanderson_stats/beta_binomial.py`, `src/mdanderson_stats/conjugate_ess.py` |
| `betaPosteriorMean_monotone_in_successes`, `betaPosteriorMean_strict_monotone_in_successes` | Posterior mean is (strictly) increasing in observed successes `y` for fixed `n` | `src/mdanderson_stats/beta_binomial.py`, `src/mdanderson_stats/boin12.py`, `src/mdanderson_stats/uboin.py` |
| `betaPosteriorMean_bounds` | Posterior mean lies between `min(priorMean, y/n)` and `max(priorMean, y/n)` | `src/mdanderson_stats/beta_binomial.py`, `src/mdanderson_stats/bayes_ess_study.py` |
| `dirichletESS_pos`, `dirichletESS_additive` | Dirichlet prior ESS `∑ α_k > 0` and elementwise count updates add total count mass | `src/mdanderson_stats/conjugate_ess.py`, `src/mdanderson_stats/bayes_ess_study.py` |
| `dirichletMeans_isSimplex` | Dirichlet-Multinomial posterior means are strictly positive and sum to `1` | `src/mdanderson_stats/conjugate_ess.py`, `src/mdanderson_stats/uboin.py` |

### `MDAndersonStats.BOIN` (`lean/MDAndersonStats/BOIN.lean`)

Certifies BOIN dose-escalation decision partitioning, antitonicity in toxicity counts, step-size bounds, and permanent dose elimination.

| Lean Theorem | Certified Invariant | Python Modules |
| --- | --- | --- |
| `boinDecision_complete_exclusive` | Escalate / stay / de-escalate rules partition all toxicity outcomes | `src/mdanderson_stats/boin.py` |
| `boinDecision_antitone_in_tox` | Higher DLT counts never produce a more aggressive dose action | `src/mdanderson_stats/boin.py` |
| `nextDose_step_bound`, `nextDose_in_bounds`, `nextDose_respects_elimination` | Next dose moves by at most 1 level, remains in bounds, and never enters eliminated doses | `src/mdanderson_stats/boin.py`, `src/mdanderson_stats/boin_conduct.py` |
| `elimination_monotone_in_tox`, `updateElimination_permanent` | Elimination triggers monotonically in DLT count and is irreversible once triggered | `src/mdanderson_stats/boin.py`, `src/mdanderson_stats/boin_simulation.py` |

## Scope and Limitations

- Lean proofs verify **exact mathematical and structural contracts** over `Rat`, `Nat`, and polymorphic data types.
- Floating-point tolerances, numerical quadrature error bounds, and pseudo-random simulation streams remain verified by the Python test suite in `tests/`.
