"""Saved CondiS study round-trip, audited reports, and leakage-free prediction."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from mdanderson_stats.condis_study import (
    CondiSStudy,
    evaluate_condis_prediction_split,
    load_condis_imputation_csv,
    load_condis_study,
    predict_condis_survival_time,
    run_condis_study,
    save_condis_imputation_csv,
    save_condis_study,
    save_condis_study_report_html,
    save_condis_study_report_json,
)

rows = np.arange(48, dtype=np.float64)
covariates = np.column_stack((np.sin(rows / 3.0), (rows % 5.0) - 2.0, np.cos(rows / 4.0)))
true_time = 12.0 + 3.0 * covariates[:, 0] + 1.4 * covariates[:, 1] - 1.8 * covariates[:, 2]
status = (rows.astype(np.int64) % 4 != 0).astype(np.int64)
observed_time = np.where(status == 1, true_time, np.maximum(0.5, true_time * 0.65))

study = CondiSStudy(
    observed_time=observed_time,
    status=status,
    covariates=covariates,
    method="svm",
    enforce_censoring=True,
    risk_times=np.array([0.0, 5.0, 10.0, 15.0]),
    covariate_names=("biomarker", "risk_score", "age_z"),
    folds=4,
    random_state=7,
    cost_grid=np.array([0.25, 0.5, 1.0]),
    title="Synthetic CondiS-X SVM Study",
    time_unit="months",
    notes=("Example study demonstrating JSON/CSV round-trip and audited reports.",),
)

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    study_path = save_condis_study(study, root / "study.json")
    reopened = load_condis_study(study_path)
    assert reopened == study

    result = run_condis_study(reopened)
    assert result.bound_diagnostics.all_censored_bounds_satisfied

    csv_path = save_condis_imputation_csv(result, root / "imputed_times.csv")
    table = load_condis_imputation_csv(csv_path)
    np.testing.assert_array_equal(table.final_imputed_time, result.final_imputed_time)

    json_report_path = save_condis_study_report_json(result, root / "report.json")
    html_report_path = save_condis_study_report_html(result, root / "report.html")
    report = json.loads(json_report_path.read_text(encoding="utf-8"))
    assert report["schema"] == "mdanderson_stats.condis.report"
    assert "<!doctype html>" in html_report_path.read_text(encoding="utf-8")

evaluation = evaluate_condis_prediction_split(
    observed_time,
    status,
    covariates,
    method="svm",
    test_fraction=0.25,
    folds=4,
    random_state=7,
    standardize_covariates=True,
    clip_nonnegative=True,
    cost_grid=(0.25, 0.5, 1.0),
)
new_patient_predictions = predict_condis_survival_time(
    evaluation.model,
    np.array([[0.5, -1.0, 0.2], [-0.5, 1.5, -0.4]]),
    clip_nonnegative=True,
)

print("Study method:", result.study.method)
print(
    "Data summary (n / events / censored):",
    result.data_summary.n_observations,
    result.data_summary.n_events,
    result.data_summary.n_censored,
)
print("All censoring bounds satisfied:", result.bound_diagnostics.all_censored_bounds_satisfied)
print("Observed at risk:", result.survival_comparison.observed_at_risk.tolist())
print("Base imputed at risk:", result.survival_comparison.imputed_at_risk.tolist())
print(
    "Leakage-free held-out metrics (event MAE / IPCW MAE / C-index):",
    round(evaluation.event_mae or 0.0, 4),
    round(evaluation.ipcw_mae or 0.0, 4),
    round(evaluation.concordance_index or 0.0, 4),
)
print("New-subject predictions:", np.round(new_patient_predictions, 4).tolist())
