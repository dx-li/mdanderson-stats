"""Tests for saved CondiS studies, 8-learner dispatch, reports, and leakage-free prediction."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats import (
    condis_boosting_refine,
    condis_forest_refine,
    condis_impute,
    condis_linear_refine,
    condis_neural_refine,
    condis_regularized_refine,
    condis_survival_comparison,
    condis_svm_refine,
)
from mdanderson_stats.condis_study import (
    CondiSStudy,
    condis_imputation_csv,
    condis_study_report_html,
    condis_study_report_json,
    evaluate_condis_prediction_split,
    fit_condis_prediction_model,
    load_condis_imputation_csv,
    load_condis_study,
    predict_condis_survival_time,
    read_condis_imputation_csv,
    read_condis_study,
    read_condis_study_csv,
    run_condis_study,
    save_condis_imputation_csv,
    save_condis_study,
    save_condis_study_report_html,
    save_condis_study_report_json,
)


def _synthetic_dataset(n: int = 80) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.arange(n, dtype=np.float64)
    x1 = np.sin(rows / 3.0)
    x2 = (rows % 5.0) - 2.0
    x3 = np.cos(rows / 4.0)
    covariates = np.column_stack((x1, x2, x3))
    true_time = 10.0 + 3.0 * x1 + 1.5 * x2 - 2.0 * x3 + (rows % 7.0) * 0.4
    status = (rows.astype(np.int64) % 4 != 0).astype(np.int64)
    observed_time = np.where(status == 1, true_time, np.maximum(0.5, true_time * 0.6))
    return observed_time, status, covariates


def _brute_force_c_index(
    time: np.ndarray, status: np.ndarray, predicted: np.ndarray
) -> tuple[float | None, int]:
    comparable = 0
    concordant = 0.0
    n = time.size
    for i in range(n):
        if status[i] != 1:
            continue
        for j in range(n):
            if i == j:
                continue
            if time[i] < time[j] or (time[i] == time[j] and status[j] == 0):
                comparable += 1
                if predicted[i] < predicted[j]:
                    concordant += 1.0
                elif predicted[i] == predicted[j]:
                    concordant += 0.5
    if comparable == 0:
        return None, 0
    return concordant / comparable, comparable


def test_saved_study_json_and_csv_round_trip_and_immutability(tmp_path: Path) -> None:
    time, status, covariates = _synthetic_dataset(24)
    time_orig = time.copy()
    status_orig = status.copy()
    cov_orig = covariates.copy()
    subject_ids = tuple(f"P{i:03d}" for i in range(24))
    cov_names = ("biomarker", "stage", "age_z")

    study = CondiSStudy(
        observed_time=time,
        status=status,
        covariates=covariates,
        method="ridge",
        horizon=float(np.max(time)) - 0.5,
        interpolation="step",
        enforce_censoring=True,
        risk_times=np.array([0.0, 4.0, 8.0, 12.0]),
        covariate_names=cov_names,
        subject_ids=subject_ids,
        folds=4,
        repeats=2,
        random_state=17,
        lambda_grid=np.array([0.05, 0.5, 5.0]),
        title="Cohort A CondiS-X Ridge",
        time_unit="months",
        notes=("Synthetic check", "Step interpolation"),
    )

    # Mutating caller inputs must not affect the saved study.
    time[0] = 999.0
    status[0] = 1 - status[0]
    covariates[0, 0] = -123.0
    np.testing.assert_array_equal(study.observed_time, time_orig)
    np.testing.assert_array_equal(study.status, status_orig)
    assert study.covariates is not None
    np.testing.assert_array_equal(study.covariates, cov_orig)

    # Study attributes and arrays are immutable.
    assert not study.observed_time.flags.writeable
    assert not study.status.flags.writeable
    assert not study.covariates.flags.writeable
    assert study.risk_times is not None and not study.risk_times.flags.writeable
    assert study.lambda_grid is not None and not study.lambda_grid.flags.writeable
    with pytest.raises(dataclasses.FrozenInstanceError):
        study.method = "glm"  # type: ignore[misc]

    # JSON round-trip (in-memory and on disk).
    saved_path = tmp_path / "condis_study.json"
    written = save_condis_study(study, saved_path)
    assert written == saved_path
    loaded = load_condis_study(saved_path)
    assert loaded == study
    assert loaded.to_json() == study.to_json()
    assert read_condis_study(study.to_json()) == study

    # Input study CSV round-trip.
    csv_study = read_condis_study_csv(
        study.to_csv(),
        method="ridge",
        horizon=study.horizon,
        interpolation="step",
        enforce_censoring=True,
        risk_times=study.risk_times,
        folds=4,
        repeats=2,
        random_state=17,
        title=study.title,
        time_unit=study.time_unit,
        notes=study.notes,
    )
    np.testing.assert_array_equal(csv_study.observed_time, study.observed_time)
    np.testing.assert_array_equal(csv_study.status, study.status)
    assert csv_study.covariates is not None
    np.testing.assert_array_equal(csv_study.covariates, study.covariates)
    assert csv_study.subject_ids == subject_ids
    assert csv_study.covariate_names == cov_names

    # Imputed times & bounds CSV round-trip.
    result = run_condis_study(study)
    imp_csv_path = tmp_path / "imputed.csv"
    save_condis_imputation_csv(result, imp_csv_path)
    table = load_condis_imputation_csv(imp_csv_path)
    assert table.subject_ids == subject_ids
    np.testing.assert_array_equal(table.observed_time, result.base_imputation.observed_time)
    np.testing.assert_array_equal(table.status, result.base_imputation.status)
    np.testing.assert_array_equal(table.base_imputed_time, result.base_imputation.imputed_time)
    np.testing.assert_array_equal(table.base_remaining_time, result.base_imputation.remaining_time)
    np.testing.assert_array_equal(table.final_imputed_time, result.final_imputed_time)
    np.testing.assert_array_equal(table.raw_fitted_time, result.raw_fitted_time)
    np.testing.assert_array_equal(
        table.raw_below_censoring, result.bound_diagnostics.raw_below_censoring_mask
    )
    np.testing.assert_array_equal(
        table.raw_above_horizon, result.bound_diagnostics.raw_above_horizon_mask
    )
    np.testing.assert_array_equal(
        table.final_below_censoring, result.bound_diagnostics.final_below_censoring_mask
    )
    assert bool(np.all(table.censoring_bound_satisfied))
    assert not table.final_imputed_time.flags.writeable
    assert not table.censoring_bound_satisfied.flags.writeable
    assert read_condis_imputation_csv(condis_imputation_csv(result)).subject_ids == subject_ids


def test_study_validation_rejects_malformed_inputs_and_json() -> None:
    time = np.array([1.0, 2.0, 4.0, 6.0])
    status = np.array([1, 0, 1, 0])
    cov = np.array([[0.1], [0.2], [0.3], [0.4]])

    with pytest.raises(ValueError, match="covariates are required"):
        CondiSStudy(time, status, method="glm")
    with pytest.raises(ValueError, match="lambda_grid applies only"):
        CondiSStudy(time, status, covariates=cov, method="knn", lambda_grid=np.array([1.0]))
    with pytest.raises(ValueError, match="neighbor_grid applies only"):
        CondiSStudy(time, status, covariates=cov, method="ridge", neighbor_grid=np.array([3]))
    with pytest.raises(ValueError, match="repeats=1"):
        CondiSStudy(time, status, covariates=cov, method="ann", repeats=2)
    with pytest.raises(ValueError, match="not both"):
        CondiSStudy(
            time,
            status,
            covariates=cov,
            method="svm",
            sigma=0.5,
            sigma_pair_indices=np.array([[0, 1], [2, 3]]),
        )
    with pytest.raises(ValueError, match="status"):
        CondiSStudy(time, np.array([True, False, True, False]))  # type: ignore[arg-type]

    valid_json = CondiSStudy(time, status).to_json()
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_condis_study('{"schema": "mdanderson_stats.condis.study", "schema": "x"}')
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        read_condis_study(valid_json.replace("1.0", "NaN", 1))
    bad_schema = json.loads(valid_json)
    bad_schema["version"] = 2
    with pytest.raises(ValueError, match="unsupported CondiS study schema"):
        read_condis_study(json.dumps(bad_schema))
    extra_field = json.loads(valid_json)
    extra_field["unexpected"] = 123
    with pytest.raises(ValueError, match="do not match version 1"):
        read_condis_study(json.dumps(extra_field))
    with pytest.raises(ValueError, match="header"):
        read_condis_imputation_csv("a,b,c\n1,2,3\n")


def test_unified_dispatch_exact_parity_across_base_and_all_eight_learners() -> None:
    time, status, covariates = _synthetic_dataset(80)
    risk_times = np.array([0.0, 5.0, 10.0, 15.0])
    base_direct = condis_impute(time, status)
    comp_direct = condis_survival_comparison(base_direct, risk_times=risk_times)

    # 0. Base CondiS
    base_study = CondiSStudy(time, status, method="base", risk_times=risk_times)
    base_res = run_condis_study(base_study)
    assert base_res.refinement is None
    assert base_res.risk_times_source == "explicit"
    np.testing.assert_array_equal(base_res.final_imputed_time, base_direct.imputed_time)
    np.testing.assert_array_equal(
        base_res.survival_comparison.observed_at_risk, comp_direct.observed_at_risk
    )
    np.testing.assert_array_equal(
        base_res.survival_comparison.imputed_at_risk, comp_direct.imputed_at_risk
    )
    assert base_res.bound_diagnostics.all_censored_bounds_satisfied
    assert base_res.bound_diagnostics.base_events_exact

    # 1. glm
    glm_direct = condis_linear_refine(base_direct, covariates, enforce_censoring=True)
    glm_res = run_condis_study(
        CondiSStudy(time, status, covariates=covariates, method="glm", enforce_censoring=True)
    )
    assert glm_res.risk_times_source == "python_default_grid"
    np.testing.assert_array_equal(glm_res.final_imputed_time, glm_direct.refined_time)
    np.testing.assert_array_equal(glm_res.raw_fitted_time, glm_direct.fitted_time)
    assert glm_res.bound_diagnostics.all_censored_bounds_satisfied

    # 2. ridge
    ridge_direct = condis_regularized_refine(
        base_direct, covariates, method="ridge", folds=4, random_state=7
    )
    ridge_res = run_condis_study(
        CondiSStudy(time, status, covariates=covariates, method="ridge", folds=4, random_state=7)
    )
    np.testing.assert_array_equal(ridge_res.final_imputed_time, ridge_direct.refined_time)
    np.testing.assert_array_equal(ridge_res.raw_fitted_time, ridge_direct.fitted_time)

    # 3. lasso
    lasso_direct = condis_regularized_refine(
        base_direct,
        covariates,
        method="lasso",
        folds=4,
        random_state=7,
        lambda_grid=[0.05, 0.2, 1.0],
    )
    lasso_res = run_condis_study(
        CondiSStudy(
            time,
            status,
            covariates=covariates,
            method="lasso",
            folds=4,
            random_state=7,
            lambda_grid=np.array([0.05, 0.2, 1.0]),
        )
    )
    np.testing.assert_array_equal(lasso_res.final_imputed_time, lasso_direct.refined_time)

    # 4. knn
    knn_direct = condis_regularized_refine(
        base_direct,
        covariates,
        method="knn",
        folds=4,
        random_state=7,
        neighbor_grid=[3, 5, 7],
    )
    knn_res = run_condis_study(
        CondiSStudy(
            time,
            status,
            covariates=covariates,
            method="knn",
            folds=4,
            random_state=7,
            neighbor_grid=np.array([3, 5, 7]),
        )
    )
    np.testing.assert_array_equal(knn_res.final_imputed_time, knn_direct.refined_time)

    # 5. ann
    ann_direct = condis_neural_refine(
        base_direct, covariates, folds=3, random_state=7, max_iterations=25
    )
    ann_res = run_condis_study(
        CondiSStudy(
            time,
            status,
            covariates=covariates,
            method="ann",
            folds=3,
            random_state=7,
            max_iterations=25,
        )
    )
    np.testing.assert_array_equal(ann_res.final_imputed_time, ann_direct.refined_time)

    # 6. svm
    svm_direct = condis_svm_refine(
        base_direct, covariates, folds=4, random_state=7, cost_grid=(0.25, 0.5)
    )
    svm_res = run_condis_study(
        CondiSStudy(
            time,
            status,
            covariates=covariates,
            method="svm",
            folds=4,
            random_state=7,
            cost_grid=np.array([0.25, 0.5]),
        )
    )
    np.testing.assert_array_equal(svm_res.final_imputed_time, svm_direct.refined_time)

    # 7. gbm
    gbm_direct = condis_boosting_refine(
        base_direct,
        covariates,
        folds=4,
        random_state=7,
        tree_grid=(10, 20),
        depth_grid=(1, 2),
    )
    gbm_res = run_condis_study(
        CondiSStudy(
            time,
            status,
            covariates=covariates,
            method="gbm",
            folds=4,
            random_state=7,
            tree_grid=np.array([10, 20]),
            depth_grid=np.array([1, 2]),
        )
    )
    np.testing.assert_array_equal(gbm_res.final_imputed_time, gbm_direct.refined_time)

    # 8. rf
    rf_direct = condis_forest_refine(base_direct, covariates, folds=4, random_state=7, n_trees=25)
    rf_res = run_condis_study(
        CondiSStudy(
            time,
            status,
            covariates=covariates,
            method="rf",
            folds=4,
            random_state=7,
            n_trees=25,
        )
    )
    np.testing.assert_array_equal(rf_res.final_imputed_time, rf_direct.refined_time)


def test_censoring_bound_diagnostics_capture_raw_violations_and_clipping() -> None:
    time = np.array([8.0, 1.0, 2.0, 2.0, 4.0, 6.0, 10.0, 10.0, 12.0, 15.0])
    status = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 0])
    cov = np.zeros((10, 1))

    unclipped = run_condis_study(
        CondiSStudy(time, status, covariates=cov, method="glm", enforce_censoring=False)
    )
    clipped = run_condis_study(
        CondiSStudy(time, status, covariates=cov, method="glm", enforce_censoring=True)
    )

    assert unclipped.bound_diagnostics.base_censored_below_observed_count == 0
    assert unclipped.bound_diagnostics.base_events_exact
    assert unclipped.bound_diagnostics.raw_below_censoring_count > 0
    assert unclipped.bound_diagnostics.final_below_censoring_count > 0
    assert unclipped.bound_diagnostics.max_censoring_deficit > 0.0
    assert not unclipped.bound_diagnostics.all_censored_bounds_satisfied
    assert unclipped.bound_diagnostics.final_events_exact

    # Clipping enforces imputed_time >= observed_time while preserving raw flags and exact events.
    assert clipped.bound_diagnostics.raw_below_censoring_count == (
        unclipped.bound_diagnostics.raw_below_censoring_count
    )
    assert clipped.bound_diagnostics.final_below_censoring_count == 0
    assert clipped.bound_diagnostics.max_censoring_deficit == 0.0
    assert clipped.bound_diagnostics.all_censored_bounds_satisfied
    assert clipped.bound_diagnostics.final_events_exact
    assert clipped.final_imputed_time[-1] == 15.0


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("glm", {}),
        ("ridge", {"folds": 4, "lambda_grid": [0.1, 1.0]}),
        ("lasso", {"folds": 4, "lambda_grid": [0.1, 1.0]}),
        ("knn", {"folds": 4, "neighbor_grid": [3, 5]}),
        ("ann", {"folds": 3, "max_iterations": 20}),
        ("svm", {"folds": 4, "cost_grid": [0.25, 0.5]}),
        ("gbm", {"folds": 3, "tree_grid": [10, 20], "depth_grid": [1, 2]}),
        ("rf", {"folds": 3, "n_trees": 20}),
    ],
)
def test_strict_leakage_isolation_across_all_prediction_learners(
    method: str, kwargs: dict[str, object]
) -> None:
    """Mutating held-out test times, statuses, and covariates cannot affect training fits."""
    time, status, covariates = _synthetic_dataset(88)
    train_idx = np.arange(0, 66, dtype=np.int64)
    test_idx = np.arange(66, 88, dtype=np.int64)
    probe_x = covariates[test_idx].copy()

    eval_clean = evaluate_condis_prediction_split(
        time,
        status,
        covariates,
        method=method,  # type: ignore[arg-type]
        train_indices=train_idx,
        test_indices=test_idx,
        standardize_covariates=True,
        random_state=11,
        **kwargs,  # type: ignore[arg-type]
    )

    # Corrupt held-out test rows drastically: extreme times, flipped statuses, huge covariates.
    corrupted_time = time.copy()
    corrupted_status = status.copy()
    corrupted_cov = covariates.copy()
    corrupted_time[test_idx] = np.linspace(0.01, 1e5, test_idx.size)
    corrupted_status[test_idx] = 1 - corrupted_status[test_idx]
    corrupted_cov[test_idx] = 1e4 * (corrupted_cov[test_idx] + 5.0)

    eval_corrupted = evaluate_condis_prediction_split(
        corrupted_time,
        corrupted_status,
        corrupted_cov,
        method=method,  # type: ignore[arg-type]
        train_indices=train_idx,
        test_indices=test_idx,
        standardize_covariates=True,
        random_state=11,
        **kwargs,  # type: ignore[arg-type]
    )

    # Training KM curve, training CondiS imputations, censoring curve, and standardization
    # must be bit-for-bit identical.
    np.testing.assert_array_equal(
        eval_clean.model.training_imputation.curve.survival,
        eval_corrupted.model.training_imputation.curve.survival,
    )
    np.testing.assert_array_equal(
        eval_clean.model.training_imputation.imputed_time,
        eval_corrupted.model.training_imputation.imputed_time,
    )
    np.testing.assert_array_equal(
        eval_clean.model.censoring_curve.survival,
        eval_corrupted.model.censoring_curve.survival,
    )
    np.testing.assert_array_equal(eval_clean.model.feature_mean, eval_corrupted.model.feature_mean)
    np.testing.assert_array_equal(
        eval_clean.model.feature_scale, eval_corrupted.model.feature_scale
    )

    # Predictions on an independent probe covariate matrix must be bit-for-bit identical.
    pred_clean = predict_condis_survival_time(eval_clean.model, probe_x)
    pred_corrupted = predict_condis_survival_time(eval_corrupted.model, probe_x)
    np.testing.assert_array_equal(pred_clean, pred_corrupted)
    np.testing.assert_array_equal(eval_clean.predicted_time, pred_clean)

    # Explicit structural leakage audit flags.
    assert eval_clean.model.status_excluded
    assert eval_clean.train_test_disjoint
    assert eval_clean.imputation_fitted_on_train_only
    assert eval_clean.censoring_weights_fitted_on_train_only
    assert eval_clean.status_excluded_from_predictors
    assert not eval_clean.predicted_time.flags.writeable
    assert not eval_clean.train_indices.flags.writeable
    assert not eval_clean.test_indices.flags.writeable


def test_downstream_prediction_ipcw_and_c_index_match_exact_hand_calculation() -> None:
    # Construct training set where observed times == covariates[:, 0] for events,
    # and censoring occurs at t=2 (1 of 3 at risk -> G(2)=2/3) and t=4 (1 of 1 -> G(4)=0).
    train_t = np.array([1.0, 2.0, 3.0, 4.0])
    train_d = np.array([1, 0, 1, 0])
    train_x = np.array([[1.0], [2.0], [3.0], [4.0]])

    # Test set includes:
    # row 0: event at t=1.0 -> G(1-) = 1.0, w = 1.0
    # row 1: event at t=2.0 -> G(2-) = 1.0 (left-continuous!), w = 1.0
    # row 2: event at t=3.0 -> G(3-) = 2/3, w = 1.5
    # row 3: event at t=5.0 -> beyond training_horizon=4.0, excluded from IPCW
    # row 4: censored at t=2.0 (tied with row 1 event -> comparable!)
    # row 5: censored at t=10.0 -> tests censoring hinge if prediction < 10
    test_t = np.array([1.0, 2.0, 3.0, 5.0, 2.0, 10.0])
    test_d = np.array([1, 1, 1, 1, 0, 0])
    test_x = np.array([[1.0], [2.0], [3.0], [5.0], [2.5], [1.0]])

    all_t = np.concatenate((train_t, test_t))
    all_d = np.concatenate((train_d, test_d))
    all_x = np.vstack((train_x, test_x))
    tr_idx = np.arange(4, dtype=np.int64)
    te_idx = np.arange(4, 10, dtype=np.int64)

    evaluation = evaluate_condis_prediction_split(
        all_t,
        all_d,
        all_x,
        method="glm",
        train_indices=tr_idx,
        test_indices=te_idx,
        min_censoring_survival=0.05,
    )

    pred = evaluation.predicted_time
    # Observed-event MAE/RMSE over rows 0, 1, 2, 3
    err_events = np.abs(test_t[:4] - pred[:4])
    np.testing.assert_allclose(evaluation.event_mae, float(np.mean(err_events)))
    np.testing.assert_allclose(
        evaluation.event_rmse, float(np.sqrt(np.mean((test_t[:4] - pred[:4]) ** 2)))
    )

    # Hand-computed IPCW over eligible events 0, 1, 2 (row 3 excluded since t=5 > horizon=4)
    assert evaluation.ipcw_eligible_events == 3
    assert evaluation.ipcw_excluded_events == 1
    weights = np.array([1.0, 1.0, 1.5])
    np.testing.assert_allclose(evaluation.ipcw_weight_sum, 3.5)
    expected_ipcw_mae = float(np.sum(weights * np.abs(test_t[:3] - pred[:3])) / np.sum(weights))
    expected_ipcw_rmse = float(
        np.sqrt(np.sum(weights * (test_t[:3] - pred[:3]) ** 2) / np.sum(weights))
    )
    np.testing.assert_allclose(evaluation.ipcw_mae, expected_ipcw_mae)
    np.testing.assert_allclose(evaluation.ipcw_rmse, expected_ipcw_rmse)

    # Censoring hinge over rows 4 and 5
    expected_hinge = float(np.mean(np.maximum(test_t[4:] - pred[4:], 0.0)))
    np.testing.assert_allclose(evaluation.censored_hinge_mae, expected_hinge)
    assert evaluation.censored_below_observed_count == int(np.count_nonzero(pred[4:] < test_t[4:]))

    # Harrell's C-index matches brute-force O(n^2) reference exactly (including tied event/censor).
    bf_c, bf_pairs = _brute_force_c_index(test_t, test_d, pred)
    assert evaluation.comparable_pairs == bf_pairs
    assert evaluation.concordance_index is not None and bf_c is not None
    np.testing.assert_allclose(evaluation.concordance_index, bf_c, rtol=0.0, atol=1e-15)


def test_prediction_model_clip_nonnegative_and_split_validation() -> None:
    time = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    status = np.array([1, 1, 0, 1, 1, 0])
    x = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    model = fit_condis_prediction_model(time, status, x, method="glm")
    raw_pred = predict_condis_survival_time(model, np.array([[-10.0], [2.0]]))
    clipped_pred = predict_condis_survival_time(
        model, np.array([[-10.0], [2.0]]), clip_nonnegative=True
    )
    assert raw_pred[0] < 0.0
    assert clipped_pred[0] == 0.0
    assert clipped_pred[1] == raw_pred[1]

    with pytest.raises(ValueError, match="disjoint"):
        evaluate_condis_prediction_split(
            time, status, x, method="glm", train_indices=[0, 1, 2], test_indices=[2, 3]
        )
    with pytest.raises(ValueError, match="both train_indices and test_indices"):
        evaluate_condis_prediction_split(time, status, x, method="glm", train_indices=[0, 1, 2])
    with pytest.raises(ValueError, match="columns"):
        predict_condis_survival_time(model, np.ones((2, 2)))


def test_audited_reports_html_escaping_and_atomic_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    time, status, covariates = _synthetic_dataset(20)
    xss_title = '<script>alert("title")</script> & Study'
    xss_unit = 'days <img src=x onerror="evil()">'
    xss_note = "Check <b>bounds</b> & 'quotes'"
    subject_ids = tuple(f'<tag id="{i}">S&{i}</tag>' if i == 0 else f"S{i}" for i in range(20))
    study = CondiSStudy(
        observed_time=time,
        status=status,
        covariates=covariates,
        method="svm",
        folds=4,
        random_state=5,
        cost_grid=np.array([0.25, 0.5]),
        enforce_censoring=True,
        subject_ids=subject_ids,
        covariate_names=("x<1>", "x&2", "x'3'"),
        title=xss_title,
        time_unit=xss_unit,
        notes=(xss_note,),
    )
    result = run_condis_study(study)

    # JSON report audit checks.
    report_json_text = condis_study_report_json(result)
    assert report_json_text == result.to_json()
    report_data = json.loads(report_json_text)
    assert report_data["schema"] == "mdanderson_stats.condis.report"
    assert report_data["version"] == 1
    assert report_data["method"] == "svm"
    assert report_data["bound_diagnostics"]["all_censored_bounds_satisfied"] is True
    assert report_data["learner_summary"]["uses_status_as_predictor"] is True
    assert report_data["learner_summary"]["support_vector_count"] > 0
    assert len(report_data["scope_disclosures"]) == 3

    # HTML report self-containment and strict escaping.
    html_text = condis_study_report_html(result)
    assert html_text == result.to_html()
    assert html_text.startswith("<!doctype html>")
    assert "<script>" not in html_text
    assert "<img " not in html_text
    assert "<tag " not in html_text
    assert "&lt;script&gt;alert(&quot;title&quot;)&lt;/script&gt;" in html_text
    assert "days &lt;img src=x onerror=&quot;evil()&quot;&gt;" in html_text
    assert "Check &lt;b&gt;bounds&lt;/b&gt; &amp; &#x27;quotes&#x27;" in html_text
    assert "&lt;tag id=&quot;0&quot;&gt;S&amp;0&lt;/tag&gt;" in html_text

    # Atomic file writes leave no temporary files and preserve destination on failure.
    json_path = tmp_path / "report.json"
    html_path = tmp_path / "report.html"
    save_condis_study_report_json(result, json_path)
    save_condis_study_report_html(result, html_path)
    assert json_path.read_text(encoding="utf-8") == report_json_text
    assert html_path.read_text(encoding="utf-8") == html_text
    assert not list(tmp_path.glob("*.tmp"))

    # Simulate failure during os.replace: original file must remain intact and .tmp cleaned up.
    def failing_replace(_src: Path, _dst: Path) -> None:
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr("mdanderson_stats.condis_study.os.replace", failing_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        save_condis_study_report_html(result, html_path)
    assert html_path.read_text(encoding="utf-8") == html_text
    assert not list(tmp_path.glob("*.tmp"))


def test_reports_cover_all_methods_and_negative_raw_predictions(tmp_path: Path) -> None:
    # Base study with no covariates
    base_study = CondiSStudy(
        observed_time=np.array([1.0, 2.0, 4.0, 6.0]),
        status=np.array([1, 0, 1, 0]),
        method="base",
    )
    assert read_condis_study(base_study.to_json()) == base_study
    base_csv_study = read_condis_study_csv(base_study.to_csv())
    np.testing.assert_array_equal(base_csv_study.observed_time, base_study.observed_time)
    base_res = run_condis_study(base_study)
    assert base_res.refined_survival_comparison is None
    base_report = json.loads(base_res.to_json())
    assert base_report["learner_summary"]["uses_status_as_predictor"] is False
    assert "<!doctype html>" in base_res.to_html()

    # Negative raw refined prediction disables refined_survival_comparison cleanly
    t_neg = np.concatenate((np.linspace(1.0, 100.0, 30), np.array([1.0, 1.0])))
    d_neg = np.concatenate((np.ones(30, dtype=np.int64), np.array([0, 0], dtype=np.int64)))
    x_neg = np.concatenate((np.linspace(1.0, 100.0, 30), np.array([-100.0, 100.0])))[:, None]
    neg_res = run_condis_study(
        CondiSStudy(t_neg, d_neg, covariates=x_neg, method="glm", enforce_censoring=False)
    )
    assert neg_res.bound_diagnostics.final_negative_count >= 1
    assert neg_res.refined_survival_comparison is None
    assert "negative times" in neg_res.to_html()

    # Exercise JSON & HTML reports across all remaining learner branches
    time, status, covariates = _synthetic_dataset(80)
    configs: list[tuple[str, dict[str, object]]] = [
        ("glm", {}),
        ("ridge", {"folds": 4}),
        ("ann", {"folds": 3, "max_iterations": 15}),
        ("gbm", {"folds": 4, "tree_grid": np.array([10]), "depth_grid": np.array([1])}),
        ("rf", {"folds": 4, "n_trees": 15}),
    ]
    for method, extra in configs:
        study = CondiSStudy(
            observed_time=time,
            status=status,
            covariates=covariates,
            method=method,  # type: ignore[arg-type]
            random_state=3,
            **extra,  # type: ignore[arg-type]
        )
        res = run_condis_study(study)
        parsed = json.loads(res.to_json())
        assert parsed["learner_summary"]["method"] == method
        assert "<!doctype html>" in res.to_html()


def test_default_split_determinism_and_all_censored_or_all_event_test_sets() -> None:
    time, status, covariates = _synthetic_dataset(40)
    ev1 = evaluate_condis_prediction_split(
        time, status, covariates, method="svm", test_fraction=0.25, folds=4, random_state=42
    )
    ev2 = evaluate_condis_prediction_split(
        time, status, covariates, method="svm", test_fraction=0.25, folds=4, random_state=42
    )
    assert ev1.n_train == 30 and ev1.n_test == 10
    np.testing.assert_array_equal(ev1.train_indices, ev2.train_indices)
    np.testing.assert_array_equal(ev1.test_indices, ev2.test_indices)
    np.testing.assert_array_equal(ev1.predicted_time, ev2.predicted_time)

    # All-censored test split -> event metrics and C-index are None; hinge metric is defined.
    censored_test = np.flatnonzero(status == 0)[:4]
    train_rest = np.setdiff1d(np.arange(time.size), censored_test)
    ev_cens = evaluate_condis_prediction_split(
        time,
        status,
        covariates,
        method="glm",
        train_indices=train_rest,
        test_indices=censored_test,
    )
    assert ev_cens.test_event_count == 0
    assert ev_cens.event_mae is None
    assert ev_cens.event_rmse is None
    assert ev_cens.ipcw_mae is None
    assert ev_cens.ipcw_rmse is None
    assert ev_cens.concordance_index is None
    assert ev_cens.censored_hinge_mae is not None

    # All-event test split -> censoring hinge is None; event & C-index metrics are defined.
    event_test = np.flatnonzero(status == 1)[:6]
    train_rest2 = np.setdiff1d(np.arange(time.size), event_test)
    ev_evt = evaluate_condis_prediction_split(
        time,
        status,
        covariates,
        method="glm",
        train_indices=train_rest2,
        test_indices=event_test,
    )
    assert ev_evt.test_censored_count == 0
    assert ev_evt.censored_hinge_mae is None
    assert ev_evt.event_mae is not None
    assert ev_evt.concordance_index is not None
    bf_c, bf_pairs = _brute_force_c_index(
        ev_evt.test_observed_time, ev_evt.test_status, ev_evt.predicted_time
    )
    assert ev_evt.comparable_pairs == bf_pairs
    assert bf_c is not None
    np.testing.assert_allclose(ev_evt.concordance_index, bf_c, rtol=0.0, atol=1e-15)
