"""Tests for captured-input JSON/HTML rBOP2 protocol and simulation reports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.rbop2_paired import rbop2_dirichlet_prior, rbop2_paired_probabilities
from mdanderson_stats.rbop2_parametric import rbop2_arm_looks, rbop2_beta_prior
from mdanderson_stats.rbop2_report import (
    rbop2_binary_report,
    rbop2_paired_report,
    replay_rbop2_report,
)


def test_binary_report_html_files_and_exact_replay(tmp_path: Path) -> None:
    looks = rbop2_arm_looks([5, 10], allocation_ratio=1.5)
    cal_prior = rbop2_beta_prior(0.25, 0.25, experimental_ess=1.0, control_ess=1.0)
    ana_prior = rbop2_beta_prior(0.35, 0.25, experimental_ess=2.0, control_ess=2.0)

    report = rbop2_binary_report(
        looks,
        calibration_prior=cal_prior,
        analysis_prior=ana_prior,
        endpoint="efficacy",
        control_rate=0.25,
        alternative_experimental_rate=0.55,
        margin=-0.05,
        alpha=0.20,
        monitoring="superiority_and_futility",
        scenarios=[
            ("Null <NI>", 0.20, 0.25),
            ("Equal", 0.25, 0.25),
            ("Alternative", 0.55, 0.25),
        ],
        lam_grid=[0.65, 0.75, 0.85, 0.90, 0.95],
        gamma_grid=[0.6, 0.8, 1.0],
        title="Binary <rBOP2> Report",
    )
    html = report.to_html()
    assert "Binary &lt;rBOP2&gt; Report" in html
    assert "Null &lt;NI&gt;" in html
    assert "<rBOP2>" not in html
    assert "Table 1: Efficacy stopping boundaries" in html
    assert "Exact operating characteristics" in html

    html_path = report.write_html(tmp_path / "binary.html")
    json_path = report.write_inputs(tmp_path / "binary.json")
    assert html_path.read_text(encoding="utf-8") == html

    replayed = replay_rbop2_report(json_path.read_text(encoding="utf-8"))
    assert replayed.inputs_json == report.inputs_json
    assert replayed.to_html() == html
    assert replayed.calibration.selected_lam == report.calibration.selected_lam
    assert replayed.calibration.selected_gamma == report.calibration.selected_gamma
    assert report.operating_characteristics is not None
    assert replayed.operating_characteristics is not None
    np.testing.assert_array_equal(
        replayed.operating_characteristics.overall_positive,
        report.operating_characteristics.overall_positive,
    )


def test_paired_report_exact_and_monte_carlo_replay(tmp_path: Path) -> None:
    pc = rbop2_paired_probabilities(0.2, 0.3, 0.1)
    pe_et = rbop2_paired_probabilities(0.5, 0.1, 0.05)
    prior = rbop2_dirichlet_prior(pc, pc, experimental_ess=1.0, control_ess=1.0)

    # Exact paired report (small design)
    exact_rep = rbop2_paired_report(
        [[1, 1], [2, 2]],
        calibration_prior=prior,
        endpoint="efficacy_toxicity",
        control_probs=pc,
        alternative_experimental_probs=pe_et,
        alpha=0.35,
        monitoring="superiority_and_futility",
        method="exact",
        lam_grid=[0.60, 0.75, 0.85],
        gamma_grid=[0.6, 1.0],
        title="Exact EffTox Report",
    )
    html_exact = exact_rep.to_html()
    assert "Table 1: Efficacy stopping boundaries" in html_exact
    assert "Table 2: Toxicity stopping boundaries" in html_exact
    assert "Exact operating characteristics" in html_exact
    replayed_exact = replay_rbop2_report(exact_rep.inputs_json)
    assert replayed_exact.to_html() == html_exact

    # Monte Carlo paired report (co-primary efficacy)
    pe_ce = rbop2_paired_probabilities(0.45, 0.45, 0.2)
    mc_rep = rbop2_paired_report(
        [[4, 4], [8, 8]],
        calibration_prior=prior,
        endpoint="co_primary_efficacy",
        control_probs=pc,
        alternative_experimental_probs=pe_ce,
        margins=(-0.05, 0.0),
        alpha=0.15,
        monitoring="futility",
        method="monte_carlo",
        calibration_repetitions=1_000,
        calibration_seed=77,
        simulation_repetitions=1_500,
        simulation_seed=88,
        lam_grid=[0.80, 0.90, 0.95, 0.98],
        gamma_grid=[0.7, 1.0],
    )
    html_mc = mc_rep.to_html()
    assert "Monte Carlo operating characteristics (1500 repetitions, seed=88)" in html_mc
    assert "Table 1: Efficacy 1 stopping boundaries" in html_mc
    assert "Table 2: Efficacy 2 stopping boundaries" in html_mc

    saved = mc_rep.write_inputs(tmp_path / "paired_mc.json")
    replayed_mc = replay_rbop2_report(saved.read_text(encoding="utf-8"))
    assert replayed_mc.to_html() == html_mc
    assert mc_rep.operating_characteristics is not None
    assert replayed_mc.operating_characteristics is not None
    np.testing.assert_array_equal(
        replayed_mc.operating_characteristics.overall_positive,
        mc_rep.operating_characteristics.overall_positive,
    )


def test_infeasible_report_and_strict_replay_validation() -> None:
    infeasible = rbop2_binary_report(
        [[1, 1], [2, 2]],
        calibration_prior=[[1.0, 1.0], [1.0, 1.0]],
        endpoint="toxicity",
        control_rate=0.5,
        alternative_experimental_rate=0.2,
        alpha=1e-6,
        lam_grid=[0.6, 0.7],
        gamma_grid=[0.8, 1.0],
    )
    assert infeasible.design is None
    assert infeasible.operating_characteristics is None
    assert "no candidate in the search grid" in infeasible.to_html()
    assert replay_rbop2_report(infeasible.inputs_json).to_html() == infeasible.to_html()

    # Duplicate keys rejected.
    with pytest.raises(ValueError, match="duplicate JSON key"):
        replay_rbop2_report('{"format_version": 1, "format_version": 1}')

    # Nonfinite constant rejected.
    with pytest.raises(ValueError, match="nonfinite JSON constant"):
        replay_rbop2_report('{"format_version": NaN}')

    # Unsupported schema version / kind rejected.
    payload = json.loads(infeasible.inputs_json)
    payload["format_version"] = 2
    with pytest.raises(ValueError, match="unsupported"):
        replay_rbop2_report(json.dumps(payload))

    payload["format_version"] = 1
    payload["kind"] = "unknown"
    with pytest.raises(ValueError, match="unsupported"):
        replay_rbop2_report(json.dumps(payload))
