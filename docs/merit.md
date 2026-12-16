# MERIT dose optimization

The Python implementation covers fixed-size MERIT dose selection, simulation,
sample-size/boundary search, Bayesian interim decisions, and trial replay/simulation
with persistent arm-specific stopping.
The [MD Anderson application](https://biostatistics.mdanderson.org/shinyapps/MERIT/)
is catalog entry 160, version 1.1.3.0 (displayed update 01/06/2026).
The algorithm source is Yang et al.'s [author manuscript, version 2](https://arxiv.org/abs/2302.09612v2),
sections 2.2–2.5 and Table 2. The published article is *Statistics in Medicine*
43:2972–2986 (2024), [doi:10.1002/sim.10093](https://doi.org/10.1002/sim.10093).
[Source provenance](merit-sources.json) records the retrieved files; those files
are not redistributed with the package.

## Decisions and monitoring

`MERITDesign(patients_per_arm, toxicity_max, efficacy_min, doses=2)` accepts
2–4 ordered doses. `select(toxicity, efficacy)` selects every dose with toxicity
count at most `toxicity_max` and efficacy count at least `efficacy_min`.
Inputs can be individual dose vectors or batches with doses on the last axis.
Patients per arm must be equal, and both endpoints must be completely assessed.

By default, both sets of counts undergo equal-weight increasing isotonic pooling.
The fitted counts can be fractional and are compared directly to the boundaries.
Either endpoint's pooling can be disabled explicitly. The output is an admissible
dose set; final optimal biological dose selection requires the additional
benefit-risk information described in the paper.

`merit_monitor(n, toxicity, efficacy, toxicity_target=..., efficacy_target=...)`
uses the acceptable **alternative** rates as its targets. It returns upper-tail
toxicity and lower-tail efficacy posterior probabilities and separate strict
stopping flags. Defaults are Beta(.1,.1) priors and .95 probability cutoffs.
Pooling is on counts before computing these probabilities; this convention is
explicit and does not establish parity with the current app's interim internals.
The function operates on one equal-size interim and does not infer previous stops.

## Simulation and optimization

`simulate_merit` generates correlated binary endpoints through the paper's latent
Gaussian model. `correlation` is the latent normal correlation, not the binary
Pearson correlation. Arms and patients are independent before optional isotonic
pooling. Rates zero/one and latent correlation -1/1 are supported.
An optional boolean `truly_admissible` dose vector enables estimation of:

- Power I: the selected set is nonempty and contains no unacceptable dose.
- Power II: at least one acceptable dose is selected.

`merit_sample_size` searches sample sizes starting at one and all integer boundary
pairs. It evaluates all `(J+1)(J+2)/2` null corner configurations and all
`J(J+1)/2` alternative configurations, retaining per-configuration results.
It uses the event definitions of both powers directly, including the dependence
introduced by pooling, rather than multiplying marginal rejection probabilities.

The search stops at the first sample size meeting the **estimated** constraints.
Among feasible boundary pairs it prefers greater chosen global power, then smaller
global type I error, smaller toxicity maximum, and greater efficacy minimum.
These tie conventions and common random numbers are Python implementation choices;
exact native RNG/search parity is not claimed.

Simulation error and selection over candidate designs affect the result. Validate
selected designs with fresh simulations and sufficient precision for the intended
use. The maximum error is over the paper's enumerated corners; it is not a proof
of uniform control across the entire continuous composite null. Returned scenario
rates have axes `(scenario, dose, endpoint)`, with toxicity before efficacy.

The search supports up to 200 patients per arm and 100,000 replicates per scenario.
It stores running counts, not every patient's outcomes. Inclusion-exclusion and
integer cumulative histograms evaluate all boundary pairs without allocating a
trial-by-boundary tensor. For 2–4 doses, a batched min-max isotonic calculation
avoids invoking a separate solver for each simulated trial.

```python
from mdanderson_stats import merit_sample_size, simulate_merit

result = merit_sample_size(
    toxicity_null=0.4,
    toxicity_alternative=0.2,
    efficacy_null=0.2,
    efficacy_alternative=0.4,
    doses=2,
    alpha=0.1,
    power=0.6,
    power_definition=2,
    trials=5000,
    rng=160,
)
# This seeded run reproduces Table 2's (n, mT, mE) = (26, 7, 9).
assert result.design.patients_per_arm == 26
assert (result.design.toxicity_max, result.design.efficacy_min) == (7, 9)
validation = simulate_merit(
    result.design,
    [0.2, 0.4],
    [0.4, 0.4],
    truly_admissible=[True, False],
    trials=50000,
    rng=2026,
)
```

That search took approximately 0.11 seconds in the development environment,
with estimated maximum corner error .0988 and minimum power II .6156.
Timing is illustrative, not a general performance guarantee. Changing the seed
or simulation size can change the selected boundary or sample size.

Seven focused tests compare isotonic pooling with SciPy's solver, every boundary
against exhaustive three-dose count enumeration, monitoring probabilities with
Beta distribution calculations, independent endpoint simulation with exact
binomial probabilities, correlated endpoints with an analytic Gaussian orthant
probability, and searched designs with independent scenario simulations. Interim tests also
compare boundary events with direct Beta probabilities, enumerate complete
small-trial stopping paths, verify stopped-arm data are frozen, and reproduce
the fixed-size simulator exactly when interims are disabled.

## Trials with interim stopping

The app's [interim help](https://biostatistics.mdanderson.org/shinyapps/MERIT/InterimsHelp.pdf)
describes arm-specific monitoring and separate endpoint schedules.
Direct probing of the live V1.1.3.0 MERIT Shiny app (PID 1126, verified
December 16, 2026) resolved both the fractional interim-look rounding and the
unequal-arm isotonic pooling convention:

- **Fractional interim-look rounding**: `merit_interim_looks(n_per_arm, fractions)`
  converts information fractions in `(0, 1)` to integer look counts using
  `math.ceil(n_per_arm * fraction)` (verified on `fractions=[1/3, 1/2, 2/3]`
  for `n=44 -> 15, 22, 30`, `n=35 -> 12, 18, 24`, `n=32 -> 11, 16, 22`,
  `n=25 -> 9, 13, 17`, and `n=18 -> 6, 9, 12`).
- **Unequal-arm / stopped-arm pooling**: live `Trial Conduct` (`Run Isotonic
  Transformaion`) on unequal arm sizes (`Dose 1: n=15, tox=6, eff=3`;
  `Dose 2: n=44, tox=8, eff=20`) yields isotonically transformed toxicities
  `3.6` and `10.4` (`(6 + 8) / (15 + 44) * 15` and `* 44`), confirming that
  early-stopped/suspended arms remain included via **sample-size-weighted PAVA**
  (`merit_weighted_isotonic_counts`, corresponding to
  `stopped_arm_pooling="weighted_pava"`).

`MERITInterims` accepts integer patient counts (either directly or from
`merit_interim_looks`). An empty schedule disables that
endpoint. Every interim must precede the final per-arm sample size.
`boundaries(n)` returns integer toxicity stopping minima and efficacy stopping
maxima, alongside flags indicating which endpoint is assessed. A toxicity
boundary of `n+1` or efficacy boundary of `-1` cannot trigger a stop.
These integer boundaries apply to raw counts, not fractional pooled counts.

`simulate_merit_interims` stops each arm permanently when either criterion is
met, and retains the actual patients and event counts at that stop. Endpoint
assessments are complete when the corresponding monitoring look is reached.
It supports different toxicity and efficacy monitoring schedules, but does not
model pending outcomes or calendar-time accrual. Surviving arms continue to the
original per-arm maximum; unused enrollment is not reallocated.

The runner uses **unpooled arm-specific interim monitoring** and exposes
`stopped_arm_pooling` on `run_merit_trial`, `simulate_merit_interims`, and
`merit_interim_sample_size`:

- `"weighted_pava"` (live V1.1.3.0 verified): keeps stopped arms permanently
  ineligible for selection and freezes their post-stop potential outcomes, while
  including every arm's observed rate weighted by its actual enrolled sample
  size in final weighted PAVA scaled to `patients_per_arm` (computed with exact
  integer ceil/floor rational arithmetic at integer decision boundaries).
- `"exclude"` (default for backwards compatibility): applies final isotonic
  pooling to surviving arms only; all survivors have the same final sample size
  and stopped arms are excluded from both selection and pooling.

```python
from mdanderson_stats import MERITDesign, MERITInterims, simulate_merit_interims

policy = MERITInterims(
    toxicity_target=0.2,
    efficacy_target=0.4,
    toxicity_looks=[8, 17],
    efficacy_looks=[13],
)
trial = simulate_merit_interims(
    MERITDesign(26, 7, 9),
    policy,
    [0.2, 0.4],
    [0.4, 0.4],
    trials=10000,
    truly_admissible=[True, False],
    rng=160,
)
assert (trial.patients <= 26).all()
assert not (trial.admissible & (trial.stopped_toxicity | trial.stopped_futility)).any()
```

`run_merit_trial(design, policy, toxicity_outcomes, efficacy_outcomes)` replays
binary matrices with patient positions as rows and doses as columns. Rows may
end early once every arm has stopped; missing outcomes while an arm remains
active raise an error. Entries after a particular arm has stopped are ignored
and may be zero placeholders, never counted as observations. Returned arrays
retain a trial axis, with one row for replay and one row per simulation replicate.
They include actual enrollment, event counts, separate stopping reasons,
admissible sets, selection probabilities/Monte Carlo errors, and optional powers.

## Protocol and scenario reports

`mdanderson_stats.merit_report` builds captured-input protocol and scenario
reports (`MERITProtocolReport`, `build_merit_report`, `load_merit_report`)
wrapping `MERITDesign`, optional `MERITInterims` (rendered with its unpooled
per-arm boundary table), optional `MERITSearch` or `MERITInterimSearch`
calibration summaries (`summarize_merit_search`), and one or more
`MERITReportScenario` operating-characteristic runs. Reports export strictly
validated versioned JSON (`save_json`) and escaped self-contained HTML
(`to_html`, `save_html`) documenting the chosen `stopped_arm_pooling` policy
and unresolved native interim internals.

## Remaining coverage

Fractional interim-look rounding (`math.ceil(n * fraction)` via
`merit_interim_looks`) and unequal-arm/stopped-arm weighted PAVA
(`merit_weighted_isotonic_counts` / `stopped_arm_pooling="weighted_pava"`) are
now verified against live MERIT V1.1.3.0 (PID 1126).
[Interim sample-size search](merit-interim-search.md) calibrates maximum
enrollment and final integer boundaries while supporting both
`stopped_arm_pooling="weighted_pava"` and `"exclude"`, and `merit_report`
provides saved JSON and HTML protocol/scenario reports. Exact native RNG stream
parity and Word/Excel report template formatting are outside Python scope.
