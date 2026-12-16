# BOIN12 utility-based dose finding

BOIN12 jointly considers binary toxicity and efficacy to choose an optimal
biological dose (OBD). This port covers the single-stage method behind
[MD Anderson's BOIN12 app](https://biostatistics.mdanderson.org/shinyapps/BOIN12/),
catalog entry 148. It provides posterior calculations, rank-based desirability
tables, dose decisions, final selection and complete-outcome simulation.

The [reference audit](boin12-reference.md) records source versions and numerical
fixtures. The executable comparator is the independent CRAN `escalation`
implementation; it is not the MD Anderson application's private backend.

```python
from mdanderson_stats import BOIN12Design, boin12_rank_desirability

design = BOIN12Design(toxicity_limit=0.35, efficacy_limit=0.25)
patients = [3, 6, 3, 0, 0]
toxicities = [0, 1, 2, 0, 0]
efficacies = [0, 3, 1, 0, 0]
decision = design.next_dose(patients, toxicities, efficacies, current_dose=2)
assert decision.next_dose == 2

table = boin12_rank_desirability([0, 3, 6, 9], toxicity_limit=0.35, efficacy_limit=0.25)
selection = design.select_obd(patients, toxicities, efficacies)
assert selection.obd == 2
```

## Outcomes and utilities

Counts are one-dimensional vectors indexed by dose; returned dose labels are
one-based. The four utility entries have this order:

| Outcome | Default utility |
| --- | ---: |
| Efficacy without toxicity | 100 |
| Neither efficacy nor toxicity | 40 |
| Both efficacy and toxicity | 60 |
| Toxicity without efficacy | 0 |

The default utilities are additive, so marginal toxicity and efficacy counts
suffice to calculate utility. For non-additive scores, also supply
`efficacy_without_toxicity`: this identifies the joint outcome counts without
assuming that toxicity and efficacy are independent.

Posterior utility calculations use fractional utility-weighted event counts
in a quasi-beta-binomial model. Separate Beta(1,1) marginal posteriors supply
toxicity and futility probabilities. `toxicity_limit` also supplies the BOIN
boundary target; it is not a second parameter distinct from that target.
All returned probabilities use the interval `[0,1]`, including
`utility_probability`; the R comparator displays the latter as a percentage.
`utility_mean` retains the 0–100 utility scale.

Desirability tables rank all admissible outcomes across the requested sample
sizes together. Exact ties receive average ranks, so ranks may be fractional.
Inadmissible rows have NaN ranks. `rank_desirability` is limited to 100,000 rows
and requires additive utilities (marginal `(n, t, e)` enumeration). For
nonadditive utilities (or explicit four-cell tables), use `rank_desirability_joint`
(`BOIN12JointRDSTable`), which enumerates all `(n+1)(n+2)(n+3)/6` multinomial
compositions `(n01, n00, n11, n10)` per sample size (up to `max_rows <= 100,000`),
evaluates exact joint quasi-Beta utility probabilities and `Beta(1,1)` marginal
admissibility, and ranks all admissible four-cell rows globally with average ties.
For additive utilities, `rank_desirability_joint` matches `rank_desirability`
pointwise on `utility_events`, `utility_probability` and `admissible`, while its
ranks count four-cell simplex compositions rather than marginal `(t, e)` pairs.

## Efficacy–toxicity tradeoff

The app's alternative score is `U = pi_E - w*pi_T`, with `w` in `[0,1]`.
Its [utility help](https://biostatistics.mdanderson.org/shinyapps/BOIN12/BOIN12Utility.pdf)
identifies this as a special case of the four-outcome utility model. The exact
mapping is `(100, 100*w/(1+w), 100/(1+w), 0)` in the outcome order above. It
gives `E[utility]/100 = (w + U)/(1+w)`, so it preserves the preference ordering
for any joint outcome probabilities, without assuming endpoint independence.

```python
from mdanderson_stats import BOIN12Design, boin12_tradeoff_utilities

tradeoff_design = BOIN12Design.from_tradeoff(0.35, 0.25, weight=0.5)
assert tradeoff_design.utilities == boin12_tradeoff_utilities(0.5)
tradeoff_decision = tradeoff_design.next_dose([3, 6, 3], [0, 1, 2], [0, 3, 1], current_dose=2)
print(tradeoff_decision.next_dose)
```

The factory accepts the usual safety, efficacy, exploration, stay and early
stopping options. Its result works with `posterior`, `next_dose`, `select_obd`
and `simulate_boin12`. The mapping helper also supplies utility scores for
desirability tables. At `w=0`, utility depends only on efficacy; admissibility
still applies the safety screen. At `w=1`, the two intermediate outcome scores
are both 50.

Mapped designs retain the package's quasi-beta posterior-desirability ranking,
candidate restrictions and tie rules. The mathematical mapping is exact;
the private application's tradeoff estimator and random streams remain
unverified.

## Decisions and final selection

The design compares posterior desirability among nearby admissible doses.
`stay_patients` controls when a toxicity rate inside the stay interval removes
the higher neighbor from consideration. `exploration_patients` controls
exploration of an untreated higher dose, subject to admissibility. Toxicity
above the de-escalation boundary directs the trial toward the lower dose.
An unavailable recommendation is represented by `None`.
`early_stop_patients=None` disables the enrollment stop; use 12 to match the
current app default. The exploration and stay thresholds default to 9 and 6.
Pass retained exclusions through `eliminated` to later decisions and final
selection. `decision.admissible` describes local candidate eligibility, not a
global elimination mask. A dose excluded for toxicity may be left for a safe
lower neighbor; exclusions prohibit assigning patients to it again.

Final selection applies unweighted isotonic regression to observed toxicity
rates at treated doses. Exact distance ties for the toxicity-limit MTD favor
the higher dose. The OBD maximizes posterior desirability among eligible doses
at or below that MTD. Returned fitted values retain full precision; untreated
positions are NaN.

## Joint-outcome simulation

```python
from mdanderson_stats import simulate_boin12

# Each row gives probabilities in the four-outcome order above.
simulation = simulate_boin12(
    BOIN12Design(0.35, 0.25, early_stop_patients=12),
    [[0.30, 0.60, 0.05, 0.05], [0.45, 0.35, 0.10, 0.10], [0.40, 0.20, 0.20, 0.20]],
    cohorts=12,
    cohort_size=3,
    trials=1000,
    rng=148,
)
print(simulation.obd_probability)
print(simulation.obd_mcse)
```

The simulator draws a multinomial outcome vector for each complete cohort,
preserving the specified dependence between efficacy and toxicity. Results
include per-trial marginal and joint counts, exclusions, final OBD/MTD labels,
stopping reasons, selection frequencies and Monte Carlo standard errors.
Index zero in selection summaries means no selected dose.

The focused reference checks cover 15 posterior cases (maximum absolute
probability difference `4.45e-16`), all 166 desirability-table rows for sample
sizes 0, 3, 6 and 9, and complete-data dose/OBD examples. A local 1,000-trial
run of the example took about 1.91 seconds; a 6,331-row desirability table
through 36 patients took about 0.019 seconds. These timings are observations
on the development machine, not performance guarantees. Source differences,
including the Python restriction to admissible final choices, are documented
in the reference audit.

## 3+3 run-in (`toxicity_limit = 0.25`)

Set `three_plus_three_run_in=True` on `BOIN12Design` (validated to require
`toxicity_limit == 0.25`, default `False`) to enable the live V2.2.0.0
(PID 1048, verified December 16, 2026) 3+3 run-in rule:

- At `n = 3, y = 1` (`1/3 = 0.333 > lambda_d = 0.298`), 3+3 run-in suppresses
  toxicity de-escalation (only `>= 2/3` or `>= 2/6` de-escalates) and runs
  the normal BOIN12 RDS utility comparison over `{current dose d, next higher
  dose d + 1}` (low efficacy `0/3` at dose 2 escalates to dose 3; high
  efficacy `3/3` at dose 2 stays at dose 2).
- Verified quantitatively against live V2.2.0.0 `Simulation`
  (`ncohort=3, stop=9, ntrial=1000, DLT=[1e-4, 1/3, 1/3, 1/3, 1/3]`):
  Scenario 1 (low efficacy) shifts mean patients at dose 1 from `5.1` to `3.8`
  and at dose 3 from `0.9` to `2.2` while dose 2 stays `3.0`; Scenario 3
  (high efficacy at dose 2 only) shifts dose 1 from `5.1` to `3.8` and dose 2
  from `3.9` to `5.2`.
- **Native UI quirk**: live V2.2.0.0's `Trial Conduct` tab ignores the
  `#RunIn` checkbox (only `Simulation` applies it). Python implements the
  verified `Simulation` rule consistently across both `next_dose` and
  `simulate_boin12`.

## Remaining coverage

The optional two-stage toxicity-only-to-utility workflow is implemented with
explicit Python conduct policies in [boin12-two-stage.md](boin12-two-stage.md).
The [saved design report](boin12-report.md) captures the complete design,
joint scenarios, seed and compact simulation summaries in portable HTML.
Multilevel endpoints are labeled under development in the inspected app, rather
than an established implemented native feature. Explicit-policy nonadditive
joint-outcome `(n01, n00, n11, n10)` desirability tables are provided via
`rank_desirability_joint`; native app formatting for nonadditive RDS tables
remains unverified.
Late-onset outcomes belong to the separately cataloged TITE-BOIN12 design.
