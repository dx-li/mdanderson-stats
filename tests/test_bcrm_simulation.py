"""Tests for single-outcome bCRM cohort simulation and study reports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.bcrm_model import BCRMCurve, fit_bcrm
from mdanderson_stats.bcrm_simulation import (
    BCRMDesign,
    BCRMScenario,
    BCRMStudyReport,
    _FastPosteriorEstimator,
    bcrm_goodman_design,
    bcrm_goodman_scenarios,
    build_bcrm_study_report,
    load_bcrm_study_report,
    simulate_bcrm,
    simulate_bcrm_trial,
)


def test_deterministic_zero_and_one_event_trails() -> None:
    """Deterministic all-0 and all-1 truth vectors obey escalation and stopping rules."""
    design = bcrm_goodman_design(selection="below", min_subjects=12, max_subjects=24)

    # All-zero true toxicity: escalates one level per cohort from 0 -> 5, then stops.
    trial_zero = simulate_bcrm_trial(design, [0.0] * 6, seed=123)
    assert trial_zero.total_events == 0
    assert trial_zero.cohorts[0].dose_index == 0
    assert [c.dose_index for c in trial_zero.cohorts[:6]] == [0, 1, 2, 3, 4, 5]
    assert trial_zero.selected_index == 5
    assert trial_zero.stop_reason in {"target_dose_limit", "max_subjects"}
    assert trial_zero.final_posterior.beta_mean > 0.0

    # All-one true toxicity: stays at dose 0; under 'below' target becomes unattainable.
    trial_one = simulate_bcrm_trial(design, [1.0] * 6, seed=123)
    assert trial_one.total_events == trial_one.total_subjects
    assert all(c.dose_index == 0 for c in trial_one.cohorts)
    assert trial_one.selected_index == 0
    assert trial_one.target_attainable is False
    assert trial_one.stop_reason == "target_dose_limit"
    assert trial_one.total_subjects == 12


def test_exact_seed_replay_and_rng_equivalence() -> None:
    """Identical seeds replay identically and match an explicit Generator."""
    design = bcrm_goodman_design()
    truth = [0.05, 0.10, 0.20, 0.35, 0.50, 0.70]

    run_a = simulate_bcrm_trial(design, truth, seed=2026)
    run_b = simulate_bcrm_trial(design, truth, seed=2026)
    run_rng = simulate_bcrm_trial(design, truth, rng=np.random.default_rng(2026))

    assert run_a.cohorts == run_b.cohorts == run_rng.cohorts
    assert np.array_equal(run_a.subjects_by_dose, run_b.subjects_by_dose)
    assert np.array_equal(run_a.events_by_dose, run_b.events_by_dose)
    assert run_a.selected_index == run_b.selected_index == run_rng.selected_index

    sim_a = simulate_bcrm(design, truth, trials=40, seed=99, label="Curve 1")
    sim_b = simulate_bcrm(design, truth, trials=40, seed=99, label="Curve 1")
    assert np.array_equal(sim_a.selection_probability, sim_b.selection_probability)
    assert np.array_equal(sim_a.allocation_share_by_dose, sim_b.allocation_share_by_dose)
    assert sim_a.mean_total_subjects == sim_b.mean_total_subjects

    with pytest.raises(ValueError, match="at most one"):
        simulate_bcrm_trial(design, truth, seed=1, rng=np.random.default_rng(1))


def test_fast_estimator_matches_fit_bcrm_for_both_rules() -> None:
    """Composite quadrature matches exact adaptive fit_bcrm including sharp posteriors."""
    for rule in ("posterior_mean", "plugin_mean_slope"):
        design = bcrm_goodman_design(estimate_rule=rule)
        est = _FastPosteriorEstimator(design)
        cases = [
            ((0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0)),
            ((0, 0, 1, 2, 0, 0), (2, 4, 6, 4, 0, 0)),
            ((2, 4, 6, 0, 0, 0), (2, 4, 6, 0, 0, 0)),
            # Concentrated large-N case triggering fallback to fit_bcrm
            ((0, 0, 100, 200, 0, 0), (200, 400, 600, 400, 0, 0)),
        ]
        for events, subjects in cases:
            approx = est.estimate(events, subjects)
            exact = fit_bcrm(design.curve, events, subjects, prior_bounds=design.prior_bounds)
            ref = exact.dose_mean if rule == "posterior_mean" else exact.plugin_dose_probability
            np.testing.assert_allclose(approx, ref, rtol=0.0, atol=1e-9)


def test_goodman_table_4_4_benchmark() -> None:
    """Single-outcome Goodman benchmark aligns with bCRM Test Results Table 4-4."""
    design = bcrm_goodman_design(estimate_rule="posterior_mean")
    scenarios = bcrm_goodman_scenarios()
    assert len(scenarios) == 6

    # Published bCRM v1.1.2 Table 4-4 benchmarks (% allocation to doses 1..6, avg N).
    benchmarks = {
        "Curve 1 (Prior)": ([0.19, 0.23, 0.31, 0.18, 0.05, 0.01], 18.9),
        "Curve 5": ([0.81, 0.13, 0.05, 0.01, 0.00, 0.00], 18.2),
        "Curve 6": ([0.16, 0.14, 0.15, 0.15, 0.15, 0.24], 19.1),
    }
    for sc in scenarios:
        if sc.label not in benchmarks:
            continue
        expected_alloc, expected_n = benchmarks[sc.label]
        res = simulate_bcrm(design, sc.true_probabilities, trials=400, seed=42, label=sc.label)
        np.testing.assert_allclose(res.allocation_share_by_dose, expected_alloc, atol=0.045)
        assert abs(res.mean_total_subjects - expected_n) < 0.4
        assert np.isclose(np.sum(res.selection_probability), 1.0)
        assert np.isclose(np.sum(res.allocation_share_by_dose), 1.0)


def test_plugin_estimate_rule_and_immutability() -> None:
    """Plugin slope rule runs cleanly and all returned arrays are read-only."""
    design = bcrm_goodman_design(estimate_rule="plugin_mean_slope")
    trial = simulate_bcrm_trial(design, [0.05, 0.10, 0.20, 0.35, 0.50, 0.70], seed=7)
    assert not trial.subjects_by_dose.flags.writeable
    assert not trial.events_by_dose.flags.writeable
    assert not trial.estimated_probabilities.flags.writeable

    sim = simulate_bcrm(design, [0.05, 0.10, 0.20, 0.35, 0.50, 0.70], trials=25, seed=7)
    assert not sim.selection_probability.flags.writeable
    assert not sim.allocation_share_by_dose.flags.writeable
    with pytest.raises(ValueError):
        sim.selection_probability[0] = 0.0


def test_study_report_json_roundtrip_and_html(tmp_path: Path) -> None:
    """Study report round-trips through JSON and renders escaped self-contained HTML."""
    design = bcrm_goodman_design()
    scenarios = bcrm_goodman_scenarios()[:2]
    report = build_bcrm_study_report(
        design,
        scenarios,
        trials=20,
        seed=11,
        title="Goodman <Single-Outcome> Report",
    )

    json_path = report.save_json(tmp_path / "bcrm_report.json")
    loaded = load_bcrm_study_report(json_path)
    assert loaded.title == report.title
    assert loaded.trials == 20
    assert loaded.seed == 11
    assert loaded.design.to_dict() == report.design.to_dict()
    assert len(loaded.scenarios) == 2
    np.testing.assert_allclose(
        loaded.scenarios[0].selection_probability,
        report.scenarios[0].selection_probability,
    )

    html_path = report.save_html(tmp_path / "bcrm_report.html")
    html = html_path.read_text(encoding="utf-8")
    assert "Goodman &lt;Single-Outcome&gt; Report" in html
    assert "Psi" in html
    assert "four-parameter logistic" in html
    assert "two-stage" in html

    # Reject unknown fields and duplicate JSON keys.
    bad_payload = json.loads(json_path.read_text(encoding="utf-8"))
    bad_payload["extra"] = 1
    with pytest.raises(ValueError, match="missing or unexpected"):
        BCRMStudyReport.from_dict(bad_payload)

    dup_path = tmp_path / "dup.json"
    dup_path.write_text('{"format": "a", "format": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_bcrm_study_report(dup_path)


def test_validation_guards() -> None:
    """Invalid design or scenario inputs fail fast."""
    curve = BCRMCurve([0.05, 0.15, 0.30], alpha=3.0)
    with pytest.raises(ValueError, match="multiple of cohort_size"):
        BCRMDesign(curve=curve, target=0.2, max_subjects=11, cohort_size=2)
    with pytest.raises(ValueError, match="integer"):
        BCRMDesign(curve=curve, target=0.2, max_subjects=True, cohort_size=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="estimate_rule"):
        BCRMDesign(curve=curve, target=0.2, max_subjects=12, estimate_rule="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="control characters"):
        BCRMScenario("bad\nlabel", np.array([0.1, 0.2, 0.3]))
