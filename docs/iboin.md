# iBOIN: informative Bayesian optimal interval design

`IBOINDesign` implements prior elicitation, dose-specific decision boundaries and
complete-outcome dose assignment for MD Anderson catalog entry **145**, the
[iBOIN app](https://biostatistics.mdanderson.org/shinyapps/iBOIN/).
The live app identified PID 1040, version V1.6.3.0 when inspected September 10, 2026.
Its displayed update date was truncated to `11/20/202`; no year is inferred.

The mathematical source is Zhou, Lee, Wang, Bailey and Yuan,
*Incorporating historical information to improve phase I clinical trials*,
[published article](https://pubmed.ncbi.nlm.nih.gov/33793044/) and
[author manuscript](https://arxiv.org/abs/2004.12972), version 3 dated June 8, 2020.
The implementation uses manuscript equations (2.3) and (2.5), its Table 1,
and the [native user guide](https://biostatistics.mdanderson.org/shinyapps/iBOIN/iBOINGuide.pdf).
[Source provenance](iboin-sources.json) records downloaded artifacts;
original PDFs and app files are not redistributed.

## Historical prior

Supply the ordered toxicity skeleton `q` and a matching nonnegative **integer**
prior effective sample size `m` for each dose. The implementation supports 2–100
doses and ESS up to 10,000 per dose. These are computational limits, not a
recommendation to use a large historical sample. Fractional ESS is not silently
rounded: equation (2.5) averages a binomial experiment with integer sample size.

The three hypotheses are `[target, safe, toxic]`. For each dose, average the
normalized three-hypothesis likelihood over every possible historical DLT count
`X ~ Binomial(m, q)`. This produces the prior hypothesis probabilities. It is
not equivalent to simply adding historical successes and failures to a beta prior.
Likelihood normalization and averaging use log-sum-exp; `log_hypothesis_probability`
retains very small probabilities whose ordinary exponentials may underflow.

ESS zero gives equal hypothesis probabilities and ordinary BOIN decisions.
Default safe and toxic alternatives are .6 and 1.4 times the target. Target and
alternative validation follows the package's existing `BOINDesign`.

## Robust historical borrowing

Set `robust_prior=True` to apply the rule in the app's dedicated
[robust-prior help](https://biostatistics.mdanderson.org/shinyapps/iBOIN/iBOINRobust.pdf).
If the one-based prior MTD index is at least half the number of doses, historical
ESS is set to zero for doses strictly above that index. Otherwise all supplied
ESS values remain in use. The dedicated help explicitly includes equality at the
midpoint; the main guide omits this equality case. The default is `False`.

This option requires exactly one skeleton probability equal to the target,
matching the help's definition of the prior MTD. Ambiguous or missing matches
raise instead of assuming a nearest-dose or tie-breaking convention.
`prior_ess` retains the supplied values; read-only `effective_prior_ess` shows the
values actually used, whether or not robust borrowing is enabled.

```python
from mdanderson_stats import IBOINDesign

robust = IBOINDesign(
    [0.10, 0.19, 0.30, 0.42, 0.54], [2, 3, 4, 2, 2], target=0.30, robust_prior=True
)
assert robust.effective_prior_ess.tolist() == [2, 3, 4, 0, 0]
```

The two worked help examples are checked, including the even-dose midpoint case.
A live robust-prior table confirms that higher-dose boundaries revert to ordinary
BOIN for the default five-dose skeleton while the first three remain unchanged.

## Boundaries and conduct

`boundaries(patients)` returns dose-by-sample-size matrices. Patient counts must
be in 1–100,000, with at most 10,000 requested counts. Increasing current sample
size diminishes the historical prior's contribution to the boundaries.

**The live application's small-sample behavior differs from the manuscript's
printed truncation.** The manuscript prints a lower truncation of zero for the
escalation boundary. The app instead reports escalation as unavailable for its
default doses 4 and 5 at one patient, and dose 5 at two patients. Untruncated
likelihood crossings reproduce these cells; clipping to zero would incorrectly
allow escalation after zero DLTs. This implementation retains the untruncated
crossings, including values outside [0,1].

`escalate_max=-1` means escalation is impossible; `deescalate_min=n+1` means
de-escalation is impossible. Other count thresholds lie in 0..n. Comparisons are
inclusive, following the app and manuscript Table 1. The `eliminate_min` vector
is common to all doses, with `n+1` representing no possible elimination.
Overlapping continuous boundaries raise an error because an authoritative
conflict-resolution rule has not been established for those settings.

`next_dose` uses one-based indices and complete evaluated outcomes. Safety
elimination uses the uniform Beta(1,1) posterior independently of historical
information: with at least three evaluated patients, eliminate a dose and all
higher doses when its posterior overdose probability strictly exceeds the cutoff
(default .95). Elimination of dose 1 stops the trial. Carry `eliminated` into the
next decision to retain exclusions. An unavailable outward move becomes stay;
if the current dose is excluded, move to the highest remaining admissible dose.
The result uses the existing `BOINDecision` container. Returned arrays are read-only.

Two optional stopping rules apply after complete outcomes:

- `extra_safe=True` stops if the lowest dose has **more than three** patients
  and its uniform-prior overdose probability exceeds
  `elimination_probability - safety_offset`. The offset defaults to .05 and
  must be in `(0,.1]`. This rule can stop without marking a dose eliminated
  under the ordinary criterion; `action="stop_safety"` and `next_dose=None`
  are terminal even when all elimination flags are false.
- `early_stop_patients=m` stops when the current dose has at least `m` patients
  and the next assignment would stay there, including an unavailable outward
  move. The result is `action="stop_precision"`, with no next dose. This is
  a patient-count rule, not a posterior precision calculation. The Python API
  accepts integer thresholds of at least three; that minimum is an API bound.

Safety stopping takes precedence over the count-based rule. Both options are
off by default. The boundary table's `eliminate_min` still describes ordinary
dose elimination; the extra rule is evaluated separately by `next_dose`.

```python
from mdanderson_stats import IBOINDesign

design = IBOINDesign(
    skeleton=[0.10, 0.19, 0.30, 0.42, 0.54],
    prior_ess=[3, 3, 3, 3, 3],
    target=0.30,
)
table = design.boundaries([3, 6, 9, 12])
assert table.escalate_max[0, 0] == 1
step = design.next_dose([3, 0, 0, 0, 0], [1, 0, 0, 0, 0], current_dose=1)
assert step.action == "escalate" and step.next_dose == 2
```

```python
from mdanderson_stats import IBOINDesign

safe = IBOINDesign(
    [0.1, 0.25, 0.5],
    [0, 0, 0],
    elimination_probability=0.99,
    extra_safe=True,
)
assert safe.next_dose([3, 0, 0], [2, 0, 0], 1).action == "stay"
stop = safe.next_dose([4, 0, 0], [3, 0, 0], 1)
assert stop.action == "stop_safety" and not stop.eliminated.any()

precision = IBOINDesign([0.1, 0.25, 0.5], [0, 0, 0], early_stop_patients=12)
assert precision.next_dose([3, 12, 0], [0, 3, 0], 2).action == "stop_precision"
```

## Patient-level titration and cohort replay

`replay_iboin_trial` assigns doses to completed patient outcomes in enrollment
order and returns the next assignment when more outcomes are needed:

```python
from mdanderson_stats import IBOINDesign, replay_iboin_trial

design = IBOINDesign([0.10, 0.19, 0.30, 0.42, 0.54], [3, 3, 3, 3, 3], target=0.30)
trial = replay_iboin_trial(
    design,
    dlt=[0, 0, 0, 0, 0],
    grade2=[1, 0, 1, 0, 0],
    cohort_size=3,
    max_patients=24,
)
assert trial.assigned_dose.tolist() == [1, 2, 3, 3, 3]
assert trial.titration_end_reason == "grade2"
assert trial.patients.tolist() == [1, 1, 3, 0, 0]
print(trial.next_dose)
```

The opening phase treats one patient per dose. Its first DLT, second grade-2
toxicity across all titration patients, or arrival at the highest dose ends
titration. Another `cohort_size-1` patients complete the current cohort before
the first iBOIN decision. With a lower `titration_cap`, reaching that cap
without either toxicity trigger instead starts a full cohort one dose higher.
A toxicity trigger at the cap takes precedence and requires the current-dose
top-up. Subsequent cohorts use `design.next_dose` with all accumulated patients
and persistent dose exclusions. Set `titration=False` to use full cohorts from
the beginning.

`dlt` and `grade2` are aligned binary vectors. The Python interface treats them
as mutually exclusive maximum-severity categories for each patient. It assumes
completed outcomes and does not model pending assessments or event times.
Starting at the highest dose follows the first-patient/top-up rule; cohort
size one makes the top-up empty. Those two edge conventions follow the stated
conduct rules, without a separately verified native application trace.

The required `max_patients` is the terminal enrollment budget. A shorter
outcome vector returns a pending state, including `phase`, `next_dose` and
`cohort_remaining`. Exhausting the budget suppresses further assignment even
midcohort and preserves the incomplete-cohort count. A completed final cohort
still receives its iBOIN decision; a safety or precision stop takes precedence
over the budget stop. Outcomes after a design stop, or beyond the budget, raise
an error. Partial-cohort state and budget bookkeeping are explicit Python
interface conventions, not claims about the native application's file format.

The result retains readonly assignments, outcomes, cumulative counts, exclusions and a
decision history with the data at each completed cohort. The separate
[final-selection and simulation workflow](iboin-final-simulation.md) selects
a terminal replay's MTD with explicit borrowing and isotonic-weight policies.
At most 100,000 observed patients and 500,000 observed-patient-by-dose cells
are accepted, bounding history storage as well as enrollment.

## Validation and remaining scope

Focused tests check all 100 published Table 1 escalation/de-escalation
cells, all 120 live default escalation/de-escalation cells and safety thresholds,
an independent direct finite-sum prior calculation, extreme ESS/log probabilities,
reduction to ordinary BOIN at ESS zero, and prior-independent safety stopping.

### Live-verified V1.6.3.0 `Select MTD` rules

Direct live probing of the MD Anderson iBOIN Shiny app (V1.6.3.0, PID 1040,
verified December 16, 2026) resolved all final-selection conventions:

- **Posterior**: `Beta(p0_j * n0_j + 0.05 + y_j, (1 - p0_j) * n0_j + 0.05 + n_j - y_j)`
  when historical prior borrowing is enabled, and `Beta(0.05 + y_j, 0.05 + n_j - y_j)`
  when disabled (`n0_j = 0`).
- **Isotonic weights**: inverse posterior variance
  `w_j = 1 / Var(Beta(alpha_j, beta_j)) = (alpha_j + beta_j)^2 * (alpha_j + beta_j + 1) / (alpha_j * beta_j)`,
  uniquely verified on `phi=0.3`, `skeleton=[0.1, 0.3, 0.5]`, `prior_ess=[1, 10, 1]`,
  `n=[3, 3, 3]` (`y=[2, 0, 3]` gives `[0.29, 0.29, 0.87]`, MTD 2; `y=[3, 0, 3]`
  gives `[0.38, 0.38, 0.87]`, no MTD).
- **Tie breaking**: standard BOIN `1e-10 * j` perturbation — equal estimates strictly
  below `target` select the highest tied dose, equal estimates at or above `target`
  select the lowest tied dose, and symmetric ties around `target` select the lower
  (safer) dose.
- **Robust prior invariance**: `robust_prior=True` changes conduct boundaries for
  higher doses but does **not** alter `Select MTD` estimates, 95% intervals, or the
  selected MTD (which always use original `prior_ess` when borrowing is enabled).
- **`boundMTD`**: when enabled (`bound_mtd=True` / `enforce_deescalation_boundary=True`),
  eligible doses are restricted to `p_hat <= deescalation_boundary` (standard BOIN
  `lambda_d`), selecting no MTD when all doses exceed the bound.

`select_iboin_mtd_native` and the default arguments of `select_iboin_mtd`
implement these live-verified V1.6.3.0 rules directly while preserving backwards
compatibility for explicit legacy policy arguments (`prior_mode`,
`isotonic_weights`, `tie_policy`). Bounded serial simulation reuses the conduct
engine and reports selection, allocation and event summaries with Monte Carlo
uncertainty, and the [captured-input reporting workflow](iboin-report.md) saves
complete settings, exact trial seeds and operating characteristics as HTML and
replayable JSON.
