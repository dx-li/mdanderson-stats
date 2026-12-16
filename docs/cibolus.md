# CiBolus

CiBolus studies a drug given as an initial bolus followed by continuous infusion.
This is an independent Python implementation of the model in
[Thall et al. (2011)](https://odin.mdacc.tmc.edu/~pfthall/main/Biometrics_IAtPA_2011.pdf),
associated with [catalog entry 86](https://biostatistics.mdanderson.org/SoftwareDownload/SingleSoftware/Index/86).

## Observation conventions

Time is standardized by the maximum infusion duration, so one means the end
of the planned infusion. Concentrations are positive and bolus fractions lie
between zero and one. Response can occur immediately after the bolus, at an
exact later time, or within an observed interval. If there is no response by
one, the observation records that failure separately. Toxicity is a completed
binary outcome.

Intervals are open on the left and closed on the right. An interval starting
at zero excludes the separately observed bolus response. Its toxicity
calculation uses the upper endpoint, when response is detected and infusion
stops. Irregular observation intervals are allowed. These conventions preserve
the treatment actually delivered instead of treating response time as an
independent efficacy measurement.

## Model and priors

The response model combines immediate-response probability with a continuous
hazard depending on the accumulated effective dose. A separate conditional
toxicity model depends on concentration, bolus fraction, time of stopping
infusion, and whether response failed to occur. Eleven positive parameters
are represented by independent normal priors on their logarithms. Their
ordering is `alpha0` through `alpha5`, then `beta0` through `beta4`.

Use an explicit prior for fitting. The published prior is available for
reproducibility, but its study-specific elicitation does not calibrate a new
study. Its standard deviations are nine on the log scale, so it spans very
different response curves. A zero prior standard deviation fixes a parameter
as a Python extension useful for reduced models and reference checks.

There is an ambiguity in the printed article: the likelihood uses time one
as shorthand for the no-response category, while the explicit toxicity model
adds a separate failure effect (`beta4`). Verification against the official
`CiBolus.exe` v1.1 binary (archive `CIBOLUS_V1.1.zip`, SHA-256
`fc6d32fd68f96e5d73d0ae6ac9079c93d3497203a5ae2a34a838dc44cb63e225`) confirmed
that `BACI_Likelihood::ComputeAllMarginalCDF` adds `beta4` **exclusively** on
the no-response (`> 120 min`) category and omits it on all response intervals
`t <= 1.0`, matching this implementation identically.

## Prediction and allocation

For an observation schedule ending at one, response categories are immediate
bolus response, each detection interval, and no response. The joint prediction
crosses these categories with toxicity absent/present. Utilities must use the
same category order, with columns for toxicity absent and present. Expected
utility averages those supplied utilities over the joint distribution.

The decision rule screens conditional toxicity for a response at time one and
the probability of response by one. Conditional toxicity at one, toxicity
following failure, and marginal toxicity are distinct quantities. Using the
marginal value in the published safety rule would change the design.

A pair is excluded if its posterior probability of exceeding the toxicity
limit is greater than the toxicity cutoff, or its posterior probability of
falling below the efficacy limit is greater than the efficacy cutoff. Both
tail events and exclusions are strict; equality at a cutoff is acceptable.
The next assignment maximizes posterior mean utility among eligible pairs.
Escalation cannot skip an untried concentration, while bolus fraction is not
subject to that restriction. Initial assignment uses the configured starting
pair. Final selection removes the concentration restriction. Exact utility
ties use lowest concentration, then lowest bolus fraction as an explicit
Python convention.

## Python example

This synthetic example uses four detection intervals. It is an interface
demonstration, not the paper's calibrated study configuration.

```python
import numpy as np
from mdanderson_stats import cibolus_predict

log_parameters = np.log(
    [
        0.5,
        0.7,
        0.8,
        0.08,
        1.4,
        1.6,  # response parameters
        0.135,
        0.9,
        0.12,
        0.25,
        0.2,  # toxicity parameters
    ]
)
concentrations = [0.2, 0.4]
bolus_fractions = [0.1, 0.2]
endpoints = [0.25, 0.5, 0.75, 1.0]
utility = [[100, 10], [90, 8], [70, 6], [50, 4], [30, 2], [0, 0]]
prediction = cibolus_predict(
    log_parameters,
    concentrations,
    bolus_fractions,
    endpoints,
    utility=utility,
)
print(prediction.expected_utility)
print(prediction.joint.sum(axis=(-2, -1)))
```

The joint prediction axes are concentration, bolus fraction, response category
and toxicity. Keep the same concentration/bolus ordering when supplying counts
of previously treated patients.

```python
from mdanderson_stats import (
    CiBolusObservation,
    CiBolusPrior,
    fit_cibolus,
    cibolus_decision,
)

observations = [
    CiBolusObservation(0.2, 0.1, "bolus", False),
    CiBolusObservation(0.4, 0.1, "exact", False, time=0.4),
    CiBolusObservation(0.2, 0.2, "interval", True, lower=0.25, upper=0.5),
    CiBolusObservation(0.4, 0.2, "failure", True),
]
prior = CiBolusPrior(log_parameters, np.full(11, 0.4))
fit = fit_cibolus(
    observations,
    prior,
    concentrations,
    bolus_fractions,
    endpoints,
    utility=utility,
    draws=128,
    warmup=64,
    chains=2,
    rng=np.random.default_rng(86),
)
decision = cibolus_decision(
    fit,
    treated=[[1, 1], [1, 1]],
    toxicity_limit=0.4,
    toxicity_cutoff=0.9,
    efficacy_limit=0.3,
    efficacy_cutoff=0.9,
)
print(decision)
```

These short chains demonstrate the interface. Check posterior risk precision
and sampling diagnostics before interpreting an analysis. A completed sampler
run alone does not establish convergence or adequate tail-probability precision.

`fit.log_parameters` has axes chain, retained draw and parameter. Grid results
have axes chain, retained draw, concentration and bolus fraction; `fit.joint`
also has response-category and toxicity axes. Parameter and utility summaries
include intervals, classical split R-hat and batch-means Monte Carlo errors.
R-hat is undefined for fixed coordinates. Empty observations produce independent
prior draws and do not use warmup. With observations, fitting uses serial
elliptical slice sampling, an explicit Python alternative to the paper's
coordinate-wise sampling scheme.

The fitter accepts at most 400 observations, 20 concentration levels, 20 bolus
levels and 20 detection endpoints. The combined retained parameter, likelihood,
joint-probability and grid-summary arrays cannot exceed two million cells.
Likelihood evaluation and patient/prediction work budgets are also enforced;
`max_evaluations` and `max_work` control these limits. Impossible minimum budgets
are rejected before sampling. Chains run sequentially. These bounds limit
allocations but are not a total process-memory guarantee.

Response calculations retain small interval probabilities on the log scale.
Known saturated exposure limits return zero survival; the instantaneous hazard
can be infinite at the origin without a bolus or at extreme parameter values.
Parameters outside floating-point range and other unrepresentable calculations
raise errors rather than being silently treated as posterior rejections.

## Numerical evidence and coverage

Independent R quadrature evaluates response hazards and interval densities.
The reference data include zero/full bolus limits, nearly constant hazards,
underflowed concentration powers, mixed observation types and a reduced
one-dimensional posterior. See the [audit](../research/cibolus-audit.md) for
the checks actually completed.

[Complete-outcome cohort simulation](cibolus-trials.md) now generates the
joint response/toxicity cells, fits after each cohort and applies the allocation
and final-selection rules. Aggregate simulation reports selection/stopping,
allocation, pooled outcome rates, Monte Carlo errors and replayable seeds.
[Scenario construction](cibolus-scenarios.md) supplies the paper's four
interpolation profiles and joint response/toxicity tables. Both simulation
interfaces accept these tables independently of the model used for fitting.
[Prior calibration](cibolus-calibration.md) accepts full joint elicitation tables,
averages balanced pseudo-posterior log means and reports prior probability
moments and beta ESS under caller-selected variances.

## IA tPA presets, patient-by-patient conduct and saved reports

`mdanderson_stats.cibolus_study` wraps the CiBolus design, fitting, decision,
and simulation interfaces into reusable study specifications and reports:

- `cibolus_iatpa_table1_spec()` returns the published IA tPA Table 1 and
  Section 4.1 design (`c = [0.20, 0.30, 0.40, 0.50]`, `q = [0.10, 0.20]`,
  eight 15-minute standardized endpoints, the 10×2 utility table, `N = 36`,
  `cohort_size = 1`, `starting = (0, 0)`, limits `0.15`/`0.50`, cutoffs
  `0.95`/`0.95`, and `cibolus_published_prior()`).
- `cibolus_iatpa_table2a_elicitation()` returns the published Table 2a elicited
  prior mean probability matrices, retaining the single printed failure-toxicity
  value (`0.15` at `c = 0.50`) without extrapolating unprinted lower-dose values.
- `cibolus_next_decision()` and `cibolus_conduct_sequence()` run sequential
  patient-by-patient posterior updates and admissibility decisions mirroring
  Table 4's workflow structure (`cibolus_iatpa_table4_first12_observations()`
  exposes patients 1–12 from that published example).
- `CiBolusStudySpec` and `CiBolusStudyReport` (built via
  `build_cibolus_study_report`) provide versioned JSON round-trips
  (`save_json`, `load_cibolus_study_spec`, `load_cibolus_study_report`) and
  escaped self-contained HTML design/OC/conduct reports (`to_html`, `save_html`).

## Official `CiBolus v1.1` desktop bundle verification and parsers

Direct verification of the official `CiBolus v1.1` archive (`CIBOLUS_V1.1.zip`,
SHA-256 `fc6d32fd68f96e5d73d0ae6ac9079c93d3497203a5ae2a34a838dc44cb63e225`)
under Docker+Wine confirmed the exact v1.1 desktop scope and contracts
(captured in `tests/fixtures/cibolus-native-reference.json`):

- **Exact v1.1 parameter order and prior:** `CiBolus_ModelParameterIndices.txt`
  lists `alpha_0..alpha_5, beta_0..beta_4` matching `cibolus_parameter_names()`.
  `cibolus_native_prior()` exposes the 3-decimal `CiBolus_PriorMeans_Manuscript.txt`
  values alongside the 2-decimal `cibolus_published_prior()`.
- **Exact v1.1 scope:** `CiBolus_TrialParams.txt` contains only four lines
  (`NumPatients`, `CohortSize`, `MinProbEff EffCutoff`, `MaxProbTox ToxCutoff`).
  Version 1.1 includes **no** configurable calendar/pending-outcome conduct and
  **no** automatic prior-variance search.
- **Desktop file parsers:** `mdanderson_stats.cibolus_study` provides
  `parse_cibolus_dose_levels`, `parse_cibolus_default_utility`,
  `parse_cibolus_utility_text`, `parse_cibolus_prior_means`,
  `parse_cibolus_prior_sd`, `parse_cibolus_trial_params`,
  `parse_cibolus_scenario_text`, `parse_cibolus_patient_data`,
  `read_cibolus_desktop_bundle`, and `read_cibolus_desktop_directory`.
  `CiBolusDesktopScenario.to_joint()` reproduces `CiBolus.exe` v1.1's live
  Scenario 1 piecewise-linear efficacy interpolation, extra failure-toxicity
  term (`0.0346856`), and true utilities (`46.8525`–`70.5928`). Bundled
  `CiBolus_Scenario_2.txt` has swapped dose indices that `CiBolus.exe` rejects
  at line 3; `read_cibolus_desktop_bundle(..., strict_scenarios=True)` rejects
  it identically while `strict_scenarios=False` skips it with a recorded note.
- **Selector profiles (`safe` vs `legacy_1_1`):** `cibolus_decision` defaults
  to `profile="safe"` (pure posterior screening, unrestricted final selection,
  lexicographic `(conc, bolus)` tie-breaks) and exposes `profile="legacy_1_1"`
  reproducing `CiBolus.exe` v1.1's `BACI_Selector` observed-count gates
  (`min_patients=6`, `min_failures=6`, `min_toxicities=3`), no-skip final
  envelope, and `(bolus, conc)` tie-break order.

The article and original executable are not bundled.
