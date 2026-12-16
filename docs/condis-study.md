# CondiS Saved Studies, Reports, and Leakage-Free Prediction

`mdanderson_stats.condis_study` provides an end-to-end Python workflow around
MD Anderson catalog entry 157 (CondiS / CondiS-X):

1. Versioned, immutable `CondiSStudy` specifications with strict JSON and CSV
   round-trip (`save_condis_study`, `load_condis_study`, `read_condis_study`,
   `condis_imputation_csv`, `save_condis_imputation_csv`,
   `load_condis_imputation_csv`).
2. Unified dispatch via `run_condis_study` covering base `CondiS` and all eight
   `CondiS-X` learners (`glm`, `ridge`, `lasso`, `knn`, `ann`, `svm`, `gbm`,
   `rf`), producing data summary statistics, censoring-bound diagnostics,
   `condis_survival_comparison`, and audited JSON and self-contained HTML
   reports.
3. An explicit leakage-free downstream survival-time regression workflow
   (`fit_condis_prediction_model`, `predict_condis_survival_time`,
   `evaluate_condis_prediction_split`).

See [condis.md](condis.md) for the mathematical specification of base CondiS
and each individual CondiS-X refiner, and
[condis-survival-comparison.md](condis-survival-comparison.md) for the observed
versus all-events imputed Kaplan–Meier comparison.

## Saved study specification and JSON / CSV round-trip

`CondiSStudy` is a frozen dataclass with read-only NumPy arrays. Its version-1
JSON schema (`"schema": "mdanderson_stats.condis.study"`, `"version": 1`)
records observed times, binary event status (`1=event`, `0=right-censored`),
optional numeric covariates, method selection (`"base"` or any of the eight
`CondiS-X` learners), explicit resampling/tuning controls, risk-table times,
and report metadata.

- `read_condis_study` rejects duplicate JSON keys, `NaN`/`Infinity` tokens,
  booleans masquerading as integers or floats, unknown/missing fields, and
  method-mismatched hyperparameters.
- `save_condis_study`, `save_condis_imputation_csv`,
  `save_condis_study_report_json`, and `save_condis_study_report_html` perform
  atomic UTF-8 writes (`NamedTemporaryFile` + `fsync` + `os.replace`) so
  partial writes never corrupt existing artifacts.
- `condis_imputation_csv` exports per-subject `observed_time`, `status`,
  `base_imputed_time`, `base_remaining_time`, `final_imputed_time`,
  `raw_fitted_time`, raw censoring/horizon violation flags, final
  below-censoring flag, and `censoring_bound_satisfied` using lossless IEEE-754
  float formatting. `read_condis_imputation_csv` / `load_condis_imputation_csv`
  restore the table into an immutable `CondiSImputationTable`.

## Unified study runner and audited reports

`run_condis_study(study)` runs `condis_impute` followed by the requested
`CondiS-X` refiner (for `method != "base"`), producing exact numerical parity
with direct calls to `condis_linear_refine`, `condis_regularized_refine`,
`condis_neural_refine`, `condis_svm_refine`, `condis_boosting_refine`, and
`condis_forest_refine`.

Each `CondiSStudyResult` includes:

- `data_summary` (`CondiSDataSummary`): observation/event/censoring counts,
  censoring fraction, covariate count, horizon, min/median/mean/max of
  observed, base-imputed, and final-imputed times, and the observed KM median
  survival time (`None` if survival never reaches `0.5`).
- `bound_diagnostics` (`CondiSBoundDiagnostics`): verifies exact preservation
  of observed event times (`final_events_exact`) and checks whether every
  censored observation satisfies `imputed_time >= observed_time`
  (`final_below_censoring_count`, `max_censoring_deficit`,
  `all_censored_bounds_satisfied`) while retaining raw learner bound flags.
- `survival_comparison`: `condis_survival_comparison` on the base imputation,
  using explicit `study.risk_times` (`risk_times_source="explicit"`) or a
  documented 5-point Python grid (`risk_times_source="python_default_grid"`).
  When `method != "base"` and all final refined times are nonnegative,
  `refined_survival_comparison` provides the corresponding refined comparison.
- `condis_study_report_json` (`"schema": "mdanderson_stats.condis.report"`,
  `"version": 1`) and `condis_study_report_html` (self-contained HTML5 with
  strict `html.escape` on all user-provided strings and explicit scope
  disclosures).

```python
import numpy as np
from mdanderson_stats.condis_study import (
    CondiSStudy,
    load_condis_study,
    run_condis_study,
    save_condis_study,
    save_condis_study_report_html,
)

study = CondiSStudy(
    observed_time=np.array([1.0, 2.0, 4.0, 6.0, 8.0, 10.0]),
    status=np.array([1, 0, 1, 0, 1, 0]),
    covariates=np.array([[0.1], [0.4], [0.8], [1.1], [1.5], [2.0]]),
    method="glm",
    enforce_censoring=True,
)
save_condis_study(study, "condis-study.json")
result = run_condis_study(load_condis_study("condis-study.json"))
save_condis_study_report_html(result, "condis-report.html")
```

## Leakage-free downstream regression prediction

`fit_condis_prediction_model`, `predict_condis_survival_time`, and
`evaluate_condis_prediction_split` implement a strictly leakage-free
covariate-only survival-time prediction workflow across all eight learners
(`glm`, `ridge`, `lasso`, `knn`, `ann`, `svm`, `gbm`, `rf`):

1. **Training-only base CondiS imputation**: `condis_impute` is fitted strictly
   on the training split `(train_time, train_status)`. Held-out survival times
   and censoring indicators never influence training KM curves or targets.
2. **Covariate-only regression**: the downstream regression learner is fitted
   strictly on `train_covariates`. Censoring `status` and target-derived
   columns (such as `pred_time_2`) are never included in the predictor matrix.
   Optional `standardize_covariates=True` computes column means and standard
   deviations on the training split only and reuses them unchanged at
   prediction time.
3. **Held-out survival evaluation**: `evaluate_condis_prediction_split` scores
   held-out predictions `y_hat` against true held-out `(test_time, test_status)`
   using four complementary metrics:
   - **Observed-event MAE and RMSE** (`event_mae`, `event_rmse`): computed on
     test rows with `test_status == 1`. Uncensored-only error is conditional on
     observing failure before censoring and is paired with IPCW below.
   - **Training-IPCW MAE and RMSE** (`ipcw_mae`, `ipcw_rmse`): inverse
     probability of censoring weighted errors over eligible test events
     (`test_status == 1`, `test_time <= ipcw_horizon`, and
     `G_train(test_time-) >= min_censoring_survival`), where `G_train` is the
     Kaplan–Meier censoring survival curve estimated strictly on the training
     split `(train_time, 1 - train_status)`.
   - **Censoring-consistent lower-bound hinge** (`censored_below_observed_count`,
     `censored_hinge_mae`): mean `max(test_time - predicted_time, 0)` across
     censored test rows, measuring guaranteed underestimation below known
     censoring times.
   - **Harrell's concordance index** (`concordance_index`, `comparable_pairs`):
     censoring-aware rank discrimination computed in `O(n log n)` with exact
     event/censoring tie handling.

```python
from mdanderson_stats.condis_study import (
    evaluate_condis_prediction_split,
    predict_condis_survival_time,
)

evaluation = evaluate_condis_prediction_split(
    observed_time,
    status,
    covariates,
    method="svm",
    test_fraction=0.25,
    folds=4,
    random_state=42,
    standardize_covariates=True,
    clip_nonnegative=True,
)
new_predictions = predict_condis_survival_time(
    evaluation.model,
    new_covariates,
    clip_nonnegative=True,
)
```

## Upstream `introduction.Rmd` vignette defects and scope limits

Review of the pinned CondiS 0.1.2 `vignettes/introduction.Rmd` (recorded in
[the workflow audit](../research/condis-workflow-audit.md) and
[source manifest](condis-sources.json)) identified three methodological defects
in its final downstream regression illustration that this Python workflow
deliberately corrects rather than reproducing:

1. **Pre-split train/test leakage**: The vignette computes both `CondiS`
   (`pred_time`), `CondiS_X` (`pred_time_2`), and `caret::preProcess` on the
   complete dataset *before* creating the 75/25 train/test split, leaking
   held-out survival times and censoring indicators into training targets.
2. **The `pred_time_2` predictor leakage bug**: After attaching `pred_time_2`
   to `rotterdam`, the vignette fits
   `train(pred_time ~ . - status - status2 - rfstime - pred_time, data = train, method = "svmRadial", ...)`.
   Because `pred_time_2` is omitted from the exclusion list, the refined
   imputed survival time is accidentally fed as an input feature to predict
   `pred_time`. In addition, `trainPreProc` is computed but never passed to
   `train(...)`.
3. **Target-on-imputed evaluation**: The vignette computes test MAE against
   pre-split imputed times rather than held-out observed survival outcomes and
   censoring-aware metrics.

**Documented Shiny scope limit**: Only the static page shell labels of the
MD Anderson Shiny application (`Data`, `Data Summary`, `Kaplan-Meier Plot`,
`Imputed Survival Distribution`, `Predicted Survival Distribution`) were
observable during source review; reactive UI layouts, upload widgets, column
selection controls, and native Shiny download formats were not inspected and
remain an explicit scope limit outside verified parity claims. The saved JSON
schema, CSV export format, and audited HTML/JSON reports in `condis_study` are
explicit Python conventions.

See [examples/condis_study.py](../examples/condis_study.py) for a runnable
end-to-end demonstration.
