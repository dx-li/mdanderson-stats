# BFMonitor: Morita ESS calibration, iMOM monitoring, and saved protocol reports

The online [BFMonitor application](https://biostatistics.mdanderson.org/shinyapps/BFMonitor/)
is a distinct catalog entry from the desktop [Bayes Factor Binary](bayes-factor-binary.md).
The live app inspected on September 10, 2026 identifies itself as PID 1027,
version 2.0.1.0, last updated `01/06/2026`. Its linked
[guide](https://biostatistics.mdanderson.org/shinyapps/BFMonitor/Guide.pdf) is version
2.0.0.0. The full JATS XML of Zhou, Lin, and Lee's
[2021 paper](https://doi.org/10.1002/pst.2139) (`PMC9308506`, SHA-256 prefix
`85ecf7a7c90bda83`, retrieved 2026-12-16 via NCBI E-utilities) recovers all 12
displayed equations and 27 MathML elements, including Section 3.4's exact
Morita (2008) ESS definition. [Source and live-output records](bfmonitor-sources.json)
preserve the audit.

## Available numerical workflows

### 1. Explicit iMOM prior and sequential design

`IMOMBinaryPrior(null_rate, mode, shape)` represents a normalized one-sided iMOM
prior on `(null_rate, 1)`, with `k = shape`, `nu = 2 * k`, and
`tau = (mode - null_rate)**2 * ((2*k + 1) / (2*k))**(1/k)`. It provides `pdf`,
`cdf`, `quantile`, `log_tau`, and `tau` on `0.1 <= shape <= 100`. Likelihood
quadrature is capped at 2,048 unit-width panels in the transformed coordinate
`t = k * log((theta - null_rate) / sqrt(tau))`.

`bayes_factor_binary_design` accepts `imom_shape` (default `1`) and
`strict_thresholds` (default `True`). Set `strict_thresholds=False` for inclusive
comparisons (`BF10 >= gamma_e`, `BF01 >= gamma_f`), as displayed in the online
BFMonitor app and used in Zhou et al. (2021) Section 4. For a superiority Bayes
factor cutoff `gamma_e`, use posterior cutoff `gamma_e / (1 + gamma_e)`; for a
futility Bayes factor cutoff `gamma_f`, use `1 / (1 + gamma_f)` under equal prior
model odds.

### 2. Morita (2008) ESS and shape calibration (`bfmonitor_calibration.py`)

Following Zhou, Lin, and Lee (2021) Section 3.4 (`PMC9308506`), for a normalized
one-sided iMOM prior `pi(p)` on `(p0, 1)` with mean `mu = E_pi[p]` and same-mean
large-variance reference prior `pi_0(p) = Beta(a0*, b0*)` where
`a0* + b0* = reference_ess` (default `1e-4`, i.e., `c = 10000`) and
`a0* / (a0* + b0*) = mu`, the continuous information-based Morita ESS is:

```text
ESS = mu * (1 - mu) * (i(pi(mu)) - i(pi_0(mu)))
```

where `i(pi(p)) = -d^2/dp^2 log pi(p) = (2*k + 1) * (2*k*z - 1) / (p - p0)^2` with
`z = (tau / (p - p0)^2)^k`, `i(pi_0(p)) = (a0* - 1)/p^2 + (b0* - 1)/(1 - p)^2`,
and the unit binomial Fisher information at `mu` is `1 / (mu * (1 - mu))`.

- `imom_prior_mean(prior)` computes `mu = E_pi[p]` via exact transformed adaptive
  quadrature (`x = (tau / (p - p0)^2)^k - c ~ Exponential(1)`), eliminating
  endpoint singularities and narrow-spike quadrature misses across the full
  `0.1 <= k <= 100` domain.
- `imom_morita_ess(prior, *, reference_ess=1e-4)` returns an immutable
  `IMOMMoritaESS` with `prior_mean`, `prior_information`,
  `reference_information`, `fisher_information`, continuous `ess`, and
  `nearest_integer_ess`.
- `calibrate_imom_shape(null_rate, mode, target_ess, *, reference_ess=1e-4, rounding="none")`
  inverts `k -> imom_morita_ess(...).ess` on its strictly increasing
  (concentrating) branch using bracketed root-finding (`scipy.optimize.brentq`),
  returning an immutable `IMOMShapeCalibration` containing `exact_shape`,
  `exact_ess`, `shape` (`k`), `nu = 2*k`, `tau`, achieved `ess`, `prior_mean`,
  and `prior`. When `mode` is close to `null_rate` (e.g., `p0=0.2, mode=0.3`),
  small shapes can produce a shallow non-monotonic dip where `mu` lies in the
  log-convex right tail; calibration explicitly brackets the unique root on the
  concentrating branch above that minimum.

#### Paper Table 1 verification vs. live Shiny app V2.0.1.0 display

With `reference_ess=1e-4` and `rounding="nearest_0.01"`,
`calibrate_imom_shape(0.2, 0.4, target_ess)` reproduces **both** Zhou et al.
(2021) Table 1 benchmarks:

| Target ESS | Exact `k*` | `rounding="nearest_0.01"` (`k`, `nu`, `tau`) | Zhou et al. (2021) Table 1 | Live Shiny app V2.0.1.0 |
| --- | --- | --- | --- | --- |
| `5` | `1.23574540` | `k=1.24`, `nu=2.48`, `tau=0.0526` | `k=1.24`, `nu=2.48`, `tau=0.0526` | `k=1.25`, `nu=2.5`, `tau=0.0524` |
| `20` | `2.03677308` | `k=2.04`, `nu=4.08`, `tau=0.0445` | `k=2.04`, `nu=4.08`, `tau=0.0445` | not audited |

Although `rounding="nearest_0.05"` produces `k=1.25, nu=2.5, tau=0.0524` at
`ESS=5`, the live Shiny app's internal grid or rounding rule has not been
recovered from source and is kept explicitly separate from the verified paper
equations. Note that for the default superiority-only setting (`p0=0.2, mode=0.4,
BF10 >= 9, N=50, min=10, cohort=5`), both `k=1.24` and `k=1.25` produce the
identical nine stopping boundaries `[6, 7, 9, 11, 12, 14, 15, 17, 18]`.

### 3. One-sided final-decision audit and saved reports (`bfmonitor_report.py`)

`BFMonitorStudy` captures all design, prior-calibration (either `target_ess` or
explicit `imom_shape`), monitoring-purpose, and simulation settings in an
immutable, JSON-serializable record (`to_json`, `write_json`,
`read_bfmonitor_study`, `load_bfmonitor_study`). Calling `study.run()` or
`bfmonitor_report(study)` produces an immutable `BFMonitorReport` with:

- Captured-input JSON export (`to_json`, `write_json`),
- RFC-4180 CSV boundary table (`boundary_csv`, `write_boundary_csv`), and
- Self-contained HTML protocol and operating-characteristic report (`to_html`,
  `write_html`), embedding the captured study JSON for reopening via
  `read_bfmonitor_study_from_html`.

One-sided final-decision reporting is audited and made explicit through
`purpose` and `final_decision_policy`:

- `purpose="superiority_only"`: stopping requires `BF10 >= gamma_e` (or `>`).
  Matches BFMonitor Guide V2.0.0.0 Figure 4: trials crossing the boundary claim
  efficacy (`P(claim efficacy) = oc.superiority`); trials reaching `max_subjects`
  without crossing do not claim efficacy (`oc.inconclusive`).
- `purpose="futility_only"`: stopping requires `BF01 >= gamma_f` (or `>`). Two
  conventions are distinguished explicitly:
  - `final_decision_policy="three_outcome"` (default): trials completing
    `max_subjects` without triggering futility remain `inconclusive`, with
    `P(superiority) = 0` because no `BF10` threshold was tested.
  - `final_decision_policy="complement_efficacy"`: follows Zhou et al. (2021)
    Section 6 (`PMC9308506`), reporting trials that complete `max_subjects`
    without stopping for futility as claiming efficacy by complement
    (`P(final efficacy claim) = 1 - P(futility) = oc.inconclusive`), while still
    preserving the three-outcome breakdown in JSON and HTML.
- `purpose="both"`: monitors both superiority and futility, always reporting
  all three outcomes (`superiority`, `futility`, `inconclusive`), matching Zhou
  et al. (2021) Tables 2 and 3.

```python
from mdanderson_stats.bfmonitor_calibration import calibrate_imom_shape
from mdanderson_stats.bfmonitor_report import BFMonitorStudy, bfmonitor_report

cal = calibrate_imom_shape(0.2, 0.4, target_ess=5.0, rounding="nearest_0.01")
assert cal.shape == 1.24

study = BFMonitorStudy(
    max_subjects=50,
    null_rate=0.2,
    alternative_mode=0.4,
    purpose="superiority_only",
    superiority_bf_cutoff=9.0,
    min_subjects=10,
    cohort_size=5,
    target_ess=5.0,
    shape_rounding="nearest_0.01",
    scenarios=(0.2, 0.3, 0.4),
    n_trials=1000,
    seed=2026,
)
report = bfmonitor_report(study)
csv_text = report.boundary_csv()
html_text = report.to_html()
```

See also [examples/bfmonitor_workflow.py](../examples/bfmonitor_workflow.py).

## Evidence and remaining limitations

- **Independent base-R validation**: `tools/reference_bfmonitor_ess.R` computes
  original-coordinate `p in (p0, 1)` quadrature (`stats::integrate`), central
  finite-difference curvature cross-checks against `stats::dbeta`, and
  `stats::uniroot` shape inversion into
  `tests/fixtures/bfmonitor-ess-reference.json` (14 direct ESS cases and 12
  calibration cases). Python agrees with base R to `< 1e-15` in prior mean,
  `< 2e-11` in continuous Morita ESS, `< 2e-13` in exact calibrated shape `k*`,
  and exact equality on `nearest_0.01` and `nearest_0.05` rounded shapes.
- **Published benchmarks**: Reproduces both Zhou et al. (2021) Table 1 priors
  (`ESS=5 -> k=1.24, nu=2.48, tau=0.0526`; `ESS=20 -> k=2.04, nu=4.08,
  tau=0.0445`), Table 2 operating characteristics (all cohort/burn-in settings
  divisible into `N=50`), Guide V2.0.0.0 Figure 3 / live app V2.0.1.0 stopping
  boundaries `[6, 7, 9, 11, 12, 14, 15, 17, 18]`, and Guide Figure 4 exact vs.
  simulated operating characteristics.
- **Remaining unverified native conventions**:
  1. Live Shiny app V2.0.1.0 displays `k=1.25` at `(p0=0.2, mode=0.4, ESS=5)`;
     the app's native rounding/search convention is not recovered from source
     and is not claimed equivalent to `rounding="nearest_0.05"`.
  2. Saved JSON, CSV, and HTML protocol reports follow documented Python
     schemas and do not claim byte-level parity with native Shiny Word, Excel,
     or PDF downloads.
  3. Monte Carlo simulations use NumPy's PCG64 generator and do not reproduce
     the native R random stream; exact binomial recursion is always reported
     alongside simulation results.
