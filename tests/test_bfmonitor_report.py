"""Tests for BFMonitor captured-input studies, one-sided reporting, CSV, JSON, and HTML."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from mdanderson_stats.bfmonitor_report import (
    BFMonitorReport,
    BFMonitorStudy,
    bfmonitor_report,
    load_bfmonitor_study,
    read_bfmonitor_study,
    read_bfmonitor_study_from_html,
)


def test_superiority_only_calibrated_workflow_matches_guide_figures() -> None:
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
        strict_thresholds=False,
        scenarios=(0.2, 0.3, 0.4),
        n_trials=2000,
        seed=42,
    )
    report = bfmonitor_report(study)
    assert isinstance(report, BFMonitorReport)
    assert report.calibration is not None
    assert report.calibration.shape == 1.24
    assert_allclose(report.design.prior.tau, 0.0526, atol=5e-5, rtol=0)

    # All nine superiority boundaries match BFMonitor Guide Figure 3 / live app V2.0.1.0.
    sup_mins = [row.superiority_min_responses for row in report.boundaries]
    assert sup_mins == [6, 7, 9, 11, 12, 14, 15, 17, 18]
    assert all(row.futility_max_responses is None for row in report.boundaries)
    assert all(
        row.superiority_bf10_at_boundary is not None and row.superiority_bf10_at_boundary >= 9.0
        for row in report.boundaries
    )

    # Compare exact OC to BFMonitor Guide Figure 4 (1,000 simulated trials).
    guide_eff = [0.035, 0.348, 0.837]
    guide_n = [49.0, 42.0, 28.0]
    for summary, g_eff, g_n in zip(report.scenario_summaries, guide_eff, guide_n, strict=True):
        assert summary.exact_futility == 0.0
        assert summary.exact_final_efficacy_claim == summary.exact_superiority
        assert_allclose(summary.exact_superiority + summary.exact_inconclusive, 1.0, atol=1e-14)
        mc_se_1000 = np.sqrt(summary.exact_superiority * (1.0 - summary.exact_superiority) / 1000)
        assert abs(summary.exact_superiority - g_eff) < 3.0 * mc_se_1000
        assert abs(summary.exact_expected_sample_size - g_n) < 1.0
        assert abs(summary.simulated_superiority - summary.exact_superiority) < (
            4.5 * summary.simulated_superiority_mcse + 1e-3
        )


def test_futility_only_final_decision_policy_audit() -> None:
    common = dict(
        max_subjects=50,
        null_rate=0.2,
        alternative_mode=0.4,
        purpose="futility_only",
        futility_bf_cutoff=9.0,
        min_subjects=10,
        cohort_size=5,
        target_ess=5.0,
        shape_rounding="nearest_0.01",
        scenarios=(0.2, 0.4),
        n_trials=1500,
        seed=7,
    )
    three = BFMonitorStudy(final_decision_policy="three_outcome", **common).run()
    comp = BFMonitorStudy(final_decision_policy="complement_efficacy", **common).run()

    # Underlying stopping boundaries and sample sizes are identical across policies.
    assert [r.futility_max_responses for r in three.boundaries] == [
        r.futility_max_responses for r in comp.boundaries
    ]
    assert all(r.superiority_min_responses is None for r in three.boundaries)
    assert any(r.futility_max_responses is not None for r in three.boundaries)
    for row in three.boundaries:
        if row.futility_max_responses is not None:
            assert row.futility_bf01_at_boundary is not None
            assert row.futility_bf01_at_boundary >= 9.0

    for s3, sc in zip(three.scenario_summaries, comp.scenario_summaries, strict=True):
        assert s3.exact_superiority == 0.0
        assert sc.exact_superiority == 0.0
        assert_allclose(s3.exact_futility, sc.exact_futility, atol=1e-15)
        assert_allclose(s3.exact_inconclusive, sc.exact_inconclusive, atol=1e-15)
        assert_allclose(s3.exact_futility + s3.exact_inconclusive, 1.0, atol=1e-14)
        # Explicit policy distinction:
        assert s3.exact_final_efficacy_claim == 0.0
        assert_allclose(sc.exact_final_efficacy_claim, 1.0 - sc.exact_futility, atol=1e-14)
        assert sc.simulated_final_efficacy_claim == sc.simulated_inconclusive
        assert s3.simulated_final_efficacy_claim == 0.0

    html_three = three.to_html()
    html_comp = comp.to_html()
    assert "three_outcome policy" in html_three
    assert "complement_efficacy policy" in html_comp
    assert "P(final efficacy claim; complement)" in html_comp


def test_both_rules_calibrated_workflow() -> None:
    study = BFMonitorStudy(
        max_subjects=50,
        null_rate=0.2,
        alternative_mode=0.4,
        purpose="both",
        superiority_bf_cutoff=3.0,
        futility_bf_cutoff=9.0,
        min_subjects=20,
        cohort_size=10,
        target_ess=20.0,
        shape_rounding="nearest_0.01",
        scenarios=(0.2, 0.4),
        n_trials=1000,
        seed=11,
    )
    report = study.run()
    assert report.calibration is not None
    assert report.calibration.shape == 2.04
    assert [row.patients for row in report.boundaries] == [20, 30, 40, 50]
    for row in report.boundaries:
        assert row.futility_max_responses is not None
        assert row.superiority_min_responses is not None
        assert row.futility_max_responses < row.superiority_min_responses
        assert row.futility_bf01_at_boundary is not None and row.futility_bf01_at_boundary >= 9.0
        assert (
            row.superiority_bf10_at_boundary is not None and row.superiority_bf10_at_boundary >= 3.0
        )
    for s in report.scenario_summaries:
        assert_allclose(
            s.exact_superiority + s.exact_futility + s.exact_inconclusive, 1.0, atol=1e-14
        )
        assert s.exact_final_efficacy_claim == s.exact_superiority


def test_explicit_shape_and_boundary_only_workflow() -> None:
    study = BFMonitorStudy(
        max_subjects=50,
        null_rate=0.2,
        alternative_mode=0.4,
        purpose="superiority_only",
        superiority_bf_cutoff=9.0,
        min_subjects=10,
        cohort_size=5,
        imom_shape=1.25,
        scenarios=(),
    )
    assert study.calibrate() is None
    report = study.run()
    assert report.calibration is None
    assert report.exact is None
    assert report.simulation is None
    assert report.scenario_summaries == ()
    assert report.design.imom_shape == 1.25
    assert_allclose(report.prior_ess.ess, study.prior_ess().ess, atol=1e-14)
    assert_array_equal(report.design.superiority_min, [6, 7, 9, 11, 12, 14, 15, 17, 18])

    html = report.to_html()
    assert "Explicit shape k = 1.25" in html
    assert "Operating characteristics" not in html
    assert read_bfmonitor_study_from_html(html) == study


def test_json_csv_html_roundtrip_and_escaping(tmp_path: Path) -> None:
    malicious_title = 'Phase II <script>alert("xss")</script> & Protocol'
    study = BFMonitorStudy(
        max_subjects=30,
        null_rate=0.2,
        alternative_mode=0.4,
        purpose="both",
        superiority_bf_cutoff=5.0,
        futility_bf_cutoff=9.0,
        min_subjects=10,
        cohort_size=5,
        target_ess=5.0,
        shape_rounding="none",
        scenarios=(0.2, 0.4),
        n_trials=200,
        seed=123,
        title=malicious_title,
    )
    report = study.run()

    study_path = study.write_json(tmp_path / "study.json")
    report_path = report.write_json(tmp_path / "report.json")
    csv_path = report.write_boundary_csv(tmp_path / "boundaries.csv")
    html_path = report.write_html(tmp_path / "protocol.html")

    assert load_bfmonitor_study(study_path) == study
    assert load_bfmonitor_study(report_path) == study
    assert read_bfmonitor_study(study.to_json()) == study
    assert read_bfmonitor_study(report.to_json()) == study

    # Verify report JSON schema and provenance fields.
    report_data = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_data["schema"] == "mdanderson-stats.bfmonitor-report"
    assert report_data["version"] == 1
    assert report_data["provenance"]["live_app_v2_0_1_0_k_rounding_unverified"] is True
    assert report_data["provenance"]["native_rng_or_report_byte_identity"] is False
    assert report_data["provenance"]["clinical_validation"] is False

    # Verify CSV boundary table parses cleanly.
    csv_text = csv_path.read_text(encoding="utf-8")
    assert csv_text == report.boundary_csv()
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == len(report.boundaries)
    assert [int(r["patients"]) for r in rows] == [10, 15, 20, 25, 30]
    for parsed, orig in zip(rows, report.boundaries, strict=True):
        assert parsed["continue_responses"] == orig.continue_range
        if orig.superiority_min_responses is not None:
            assert int(parsed["superiority_min_responses"]) == orig.superiority_min_responses
            assert_allclose(
                float(parsed["superiority_bf10_at_boundary"]),
                orig.superiority_bf10_at_boundary,
                rtol=1e-12,
            )

    # Verify HTML escaping and embedded study recovery.
    html_text = html_path.read_text(encoding="utf-8")
    assert html_text == report.to_html()
    assert '<script>alert("xss")</script>' not in html_text
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_text
    assert read_bfmonitor_study_from_html(html_text) == study

    # Re-running the recovered study yields identical exact and simulated outputs.
    recovered_report = read_bfmonitor_study_from_html(html_text).run()
    assert recovered_report.scenario_summaries == report.scenario_summaries

    with pytest.raises(FrozenInstanceError):
        study.max_subjects = 40  # type: ignore[misc]


def test_study_and_deserialization_validation_errors() -> None:
    with pytest.raises(ValueError, match="exactly one of target_ess or imom_shape"):
        BFMonitorStudy(max_subjects=50, purpose="superiority_only", superiority_bf_cutoff=9.0)
    with pytest.raises(ValueError, match="exactly one of target_ess or imom_shape"):
        BFMonitorStudy(
            max_subjects=50,
            purpose="superiority_only",
            superiority_bf_cutoff=9.0,
            target_ess=5.0,
            imom_shape=1.24,
        )
    with pytest.raises(ValueError, match="shape_rounding must be 'none'"):
        BFMonitorStudy(
            max_subjects=50,
            purpose="superiority_only",
            superiority_bf_cutoff=9.0,
            imom_shape=1.24,
            shape_rounding="nearest_0.01",
        )
    with pytest.raises(ValueError, match="superiority_only requires"):
        BFMonitorStudy(
            max_subjects=50,
            purpose="superiority_only",
            superiority_bf_cutoff=9.0,
            futility_bf_cutoff=9.0,
            target_ess=5.0,
        )
    with pytest.raises(ValueError, match="futility_only requires"):
        BFMonitorStudy(
            max_subjects=50,
            purpose="futility_only",
            superiority_bf_cutoff=9.0,
            target_ess=5.0,
        )
    with pytest.raises(ValueError, match="do not overlap"):
        BFMonitorStudy(
            max_subjects=50,
            purpose="both",
            superiority_bf_cutoff=0.5,
            futility_bf_cutoff=1.5,
            target_ess=5.0,
        )
    with pytest.raises(ValueError, match="complement_efficacy"):
        BFMonitorStudy(
            max_subjects=50,
            purpose="superiority_only",
            superiority_bf_cutoff=9.0,
            target_ess=5.0,
            final_decision_policy="complement_efficacy",
        )
    with pytest.raises(ValueError, match="control characters"):
        BFMonitorStudy(
            max_subjects=50,
            purpose="superiority_only",
            superiority_bf_cutoff=9.0,
            target_ess=5.0,
            title="Bad\nTitle",
        )
    with pytest.raises(ValueError, match="BFMonitorStudy"):
        bfmonitor_report("not a study")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid BFMonitor JSON"):
        read_bfmonitor_study("{not valid json")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        read_bfmonitor_study('{"schema": "mdanderson-stats.bfmonitor-study", "x": NaN}')
    with pytest.raises(ValueError, match="expected schema"):
        read_bfmonitor_study('{"schema": "other", "version": 1}')
    with pytest.raises(ValueError, match="bfmonitor-study JSON block"):
        read_bfmonitor_study_from_html("<html><body>No embedded study</body></html>")
