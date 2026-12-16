"""Tests for paired-endpoint (co-primary efficacy and efficacy-toxicity) rBOP2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.rbop2_paired import (
    calibrate_rbop2_paired,
    rbop2_dirichlet_prior,
    rbop2_paired_design,
    rbop2_paired_null_experimental,
    rbop2_paired_probabilities,
)
from mdanderson_stats.rbop2_parametric import rbop2_parametric_cutoffs

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "rbop2-recovered-reference.json").read_text(
        encoding="utf-8"
    )
)


def test_paired_probabilities_and_dirichlet_prior() -> None:
    cells = rbop2_paired_probabilities(0.3, 0.45, 0.15)
    np.testing.assert_allclose(cells, [0.15, 0.15, 0.30, 0.40], atol=1e-15)
    assert not cells.flags.writeable

    prior = rbop2_dirichlet_prior(cells, cells, experimental_ess=2.0, control_ess=1.0)
    np.testing.assert_allclose(prior[0], [0.30, 0.30, 0.60, 0.80], atol=1e-15)
    np.testing.assert_allclose(prior[1], [0.15, 0.15, 0.30, 0.40], atol=1e-15)
    assert not prior.flags.writeable

    # Frechet violation: p12 > min(p1, p2) or p12 < p1 + p2 - 1.
    with pytest.raises(ValueError, match="Frechet"):
        rbop2_paired_probabilities(0.2, 0.3, 0.25)
    with pytest.raises(ValueError, match="Frechet"):
        rbop2_paired_probabilities(0.7, 0.6, 0.2)


def test_paired_null_experimental_matches_r_reference() -> None:
    for case in FIXTURE["paired_null_construction"]:
        result = rbop2_paired_null_experimental(
            case["control_probs"],
            endpoint=case["endpoint"],
            margins=(case["margins"][0], case["margins"][1]),
        )
        np.testing.assert_allclose(result, case["null_experimental_probs"], atol=1e-14, rtol=0)
        assert not result.flags.writeable

    # Zero margins return exact control multinomial.
    pc = [0.05, 0.15, 0.20, 0.60]
    np.testing.assert_allclose(
        rbop2_paired_null_experimental(pc, endpoint="efficacy_toxicity", margins=(0.0, 0.0)),
        pc,
        atol=1e-15,
    )


def test_monitor_joint_combination_rules_and_count_formats() -> None:
    prior = rbop2_dirichlet_prior(
        [0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25], experimental_ess=2.0, control_ess=2.0
    )
    # 1. Co-primary efficacy: OR superiority, AND futility, OR final.
    ce = rbop2_paired_design(
        [[2, 2], [4, 4]],
        prior=prior,
        endpoint="co_primary_efficacy",
        lower_cutoffs=[0.3, 0.75],
        upper_cutoffs=[0.85, 0.75],
        monitoring="superiority_and_futility",
    )
    # Endpoint 1 superior (2 vs 0), Endpoint 2 futile (0 vs 2): OR superiority wins!
    m_or_sup = ce.monitor([2, 0], [0, 2], [2, 2])
    assert m_or_sup.endpoint1_decision == "superiority"
    assert m_or_sup.endpoint2_decision == "futility"
    assert m_or_sup.decision == "superiority"
    assert m_or_sup.superior and not m_or_sup.futile

    # Same state using 4-cell multinomial counts: exp=(0,2,0,0), con=(0,0,2,0).
    m_cells = ce.monitor([0, 2, 0, 0], [0, 0, 2, 0], [2, 2])
    assert m_cells == m_or_sup

    # Endpoint 1 futile (0 vs 2), Endpoint 2 continue (1 vs 1): NOT both futile -> continue!
    m_cont = ce.monitor([0, 1], [2, 1], [2, 2])
    assert m_cont.endpoint1_decision == "futility"
    assert m_cont.endpoint2_decision == "continue"
    assert m_cont.decision == "continue"

    # Both futile -> futility.
    m_fut = ce.monitor([0, 0], [2, 2], [2, 2])
    assert m_fut.decision == "futility"

    # Off-schedule look returns continue.
    assert ce.monitor([2, 2], [0, 0], [3, 3]).decision == "continue"

    # 2. Efficacy & Toxicity: excessive toxicity overrides efficacy superiority!
    et = rbop2_paired_design(
        [[2, 2], [4, 4]],
        prior=prior,
        endpoint="efficacy_toxicity",
        lower_cutoffs=[0.3, 0.75],
        upper_cutoffs=[0.85, 0.75],
        monitoring="superiority_and_futility",
    )
    # High efficacy (2 vs 0 -> superior) AND high toxicity (2 vs 0 -> tox futile):
    # toxicity overrides efficacy superiority -> must stop for futility!
    m_tox_override = et.monitor([2, 2], [0, 0], [2, 2])
    assert m_tox_override.endpoint1_decision == "superiority"
    assert m_tox_override.endpoint2_decision == "futility"
    assert m_tox_override.decision == "futility"

    # High efficacy (2 vs 0 -> superior) AND low toxicity (0 vs 2 -> tox continue): superiority!
    # Also verify toxicity itself never declares early superiority at interim.
    m_et_sup = et.monitor([2, 0], [0, 2], [2, 2])
    assert m_et_sup.endpoint1_decision == "superiority"
    assert m_et_sup.endpoint2_decision == "continue"
    assert m_et_sup.decision == "superiority"

    # Mediocre efficacy (1 vs 1 -> continue) AND very safe (0 vs 2): still continue!
    m_et_cont = et.monitor([1, 0], [1, 2], [2, 2])
    assert m_et_cont.decision == "continue"

    # Final look requires BOTH efficacy and toxicity >= lam.
    assert et.monitor([4, 0], [0, 4], [4, 4]).decision == "superiority"
    assert et.monitor([4, 4], [0, 0], [4, 4]).decision == "futility"

    # Boundary table structure and corrected combination rule.
    bt = et.boundary_table()
    assert bt.combination_rule[("superiority", "futility")] == "futility"
    assert bt.combination_rule[("superiority", "continue")] == "superiority"
    assert len(bt.endpoint1_compact) > 0
    assert len(bt.endpoint2_compact) > 0


def test_paired_exact_oc_matches_r_brute_force_4096_path_enumeration() -> None:
    for case in FIXTURE["paired_exact_enumeration"]:
        design = rbop2_paired_design(
            case["looks"],
            prior=case["prior"],
            endpoint=case["endpoint"],
            margins=(case["margins"][0], case["margins"][1]),
            lower_cutoffs=case["lower_cutoffs"],
            upper_cutoffs=case["upper_cutoffs"],
            monitoring=case["monitoring"],
        )
        oc = design.exact_operating_characteristics(
            [case["experimental_probs_null"], case["experimental_probs_alt"]],
            [case["control_probs"], case["control_probs"]],
        )
        for idx, ref in enumerate((case["oc_null"], case["oc_alt"])):
            assert float(oc.early_futility[idx]) == pytest.approx(ref["early_futility"], abs=1e-12)
            assert float(oc.early_superiority[idx]) == pytest.approx(
                ref["early_superiority"], abs=1e-12
            )
            assert float(oc.early_stopping[idx]) == pytest.approx(ref["early_stopping"], abs=1e-12)
            assert float(oc.final_negative[idx]) == pytest.approx(ref["final_negative"], abs=1e-12)
            assert float(oc.final_positive[idx]) == pytest.approx(ref["final_positive"], abs=1e-12)
            assert float(oc.overall_positive[idx]) == pytest.approx(
                ref["overall_positive"], abs=1e-12
            )
            assert float(oc.overall_negative[idx]) == pytest.approx(
                ref["overall_negative"], abs=1e-12
            )
            assert float(oc.probability_no_early_stop[idx]) == pytest.approx(
                ref["probability_no_early_stop"], abs=1e-12
            )
            assert float(oc.expected_experimental_sample_size[idx]) == pytest.approx(
                ref["expected_experimental_n"], abs=1e-11
            )
            assert float(oc.expected_control_sample_size[idx]) == pytest.approx(
                ref["expected_control_n"], abs=1e-11
            )
            assert float(oc.expected_total_sample_size[idx]) == pytest.approx(
                ref["expected_total_n"], abs=1e-11
            )
        assert not oc.overall_positive.flags.writeable


def test_paired_simulation_agrees_with_exact_dp_and_is_reproducible() -> None:
    case = FIXTURE["paired_exact_enumeration"][3]  # efficacy_toxicity, superiority_and_futility
    design = rbop2_paired_design(
        case["looks"],
        prior=case["prior"],
        endpoint=case["endpoint"],
        margins=(case["margins"][0], case["margins"][1]),
        lower_cutoffs=case["lower_cutoffs"],
        upper_cutoffs=case["upper_cutoffs"],
        monitoring=case["monitoring"],
    )
    sim1 = design.simulate_operating_characteristics(
        [case["experimental_probs_null"], case["experimental_probs_alt"]],
        [case["control_probs"], case["control_probs"]],
        repetitions=20_000,
        seed=42,
    )
    sim2 = design.simulate_operating_characteristics(
        [case["experimental_probs_alt"]],
        [case["control_probs"]],
        repetitions=20_000,
        seed=42,
    )
    # Scenario-order independence: alt scenario gives identical estimate alone or in batch.
    assert float(sim1.overall_positive[1]) == float(sim2.overall_positive[0])
    assert float(sim1.expected_total_sample_size[1]) == float(sim2.expected_total_sample_size[0])
    assert not sim1.overall_positive.flags.writeable

    for idx, ref in enumerate((case["oc_null"], case["oc_alt"])):
        assert abs(float(sim1.overall_positive[idx]) - ref["overall_positive"]) <= max(
            4.5 * float(sim1.overall_positive_mcse[idx]), 0.005
        )
        assert abs(float(sim1.expected_total_sample_size[idx]) - ref["expected_total_n"]) <= max(
            4.5 * float(sim1.expected_total_sample_size_mcse[idx]), 0.05
        )

    one = design.simulate_operating_characteristics(
        case["experimental_probs_alt"], case["control_probs"], repetitions=1, seed=7
    )
    assert np.isnan(one.overall_positive_mcse[0])


def test_paired_exact_calibration_matches_r_reference() -> None:
    for case in FIXTURE["paired_exact_calibration"]:
        cal = calibrate_rbop2_paired(
            case["looks"],
            calibration_prior=case["prior"],
            endpoint=case["endpoint"],
            control_probs=case["control_probs"],
            alternative_experimental_probs=case["alternative_experimental_probs"],
            margins=(case["margins"][0], case["margins"][1]),
            alpha=case["alpha"],
            monitoring=case["monitoring"],
            method="exact",
            lam_grid=case["lam_grid"],
            gamma_grid=case["gamma_grid"],
        )
        assert cal.selected_lam == case["selected_lam"]
        assert cal.selected_gamma == case["selected_gamma"]
        np.testing.assert_allclose(
            cal.calibration_type_i_error, case["type_i_error"], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(cal.calibration_power, case["power"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            cal.calibration_expected_null_sample_size, case["expected_null_n"], atol=1e-11, rtol=0
        )


def test_paired_monte_carlo_calibration_and_guards() -> None:
    pc = rbop2_paired_probabilities(0.2, 0.3, 0.1)
    pe = rbop2_paired_probabilities(0.45, 0.15, 0.1)
    prior = rbop2_dirichlet_prior(pc, pc, experimental_ess=1.0, control_ess=1.0)
    analysis_prior = rbop2_dirichlet_prior(pe, pc, experimental_ess=2.0, control_ess=2.0)

    cal = calibrate_rbop2_paired(
        [[5, 5], [10, 10]],
        calibration_prior=prior,
        analysis_prior=analysis_prior,
        endpoint="efficacy_toxicity",
        control_probs=pc,
        alternative_experimental_probs=pe,
        alpha=0.15,
        monitoring="superiority_and_futility",
        method="monte_carlo",
        repetitions=2_000,
        seed=123,
        lam_grid=[0.65, 0.75, 0.85],
        gamma_grid=[0.6, 1.0],
    )
    assert cal.selected_design is not None
    assert cal.repetitions == 2_000 and cal.seed == 123
    np.testing.assert_allclose(cal.selected_design.prior, analysis_prior)
    assert not np.array_equal(cal.calibration_type_i_error, cal.analysis_type_i_error)

    # Oversized exact DP raises clearly.
    big_cutoffs = rbop2_parametric_cutoffs([[20, 20], [40, 40]], lam=0.8, gamma=0.8)
    big_design = rbop2_paired_design(
        [[20, 20], [40, 40]],
        prior=prior,
        endpoint="efficacy_toxicity",
        lower_cutoffs=big_cutoffs.lower_cutoffs,
        upper_cutoffs=big_cutoffs.upper_cutoffs,
    )
    with pytest.raises(ValueError, match="exceeds budget"):
        big_design.exact_operating_characteristics(pe, pc)
