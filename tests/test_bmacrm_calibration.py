"""Validation tests for BMA-CRM skeleton calibration, nonequivalence, and JASA conduct."""

from __future__ import annotations

import json
from math import sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.special import gammaln

from mdanderson_stats.bmacrm import fit_bmacrm
from mdanderson_stats.bmacrm_calibration import (
    _decide_next_or_final,
    _fast_model_summary,
    _simulate_candidate,
    bmacrm_jasa_decision,
    bmacrm_skeleton_nonequivalence,
    calibrate_bmacrm_skeletons,
    crm_indifference_skeleton,
    load_bmacrm_calibration_json,
    save_bmacrm_calibration_report,
)
from mdanderson_stats.bmacrm_decision import bmacrm_decision

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bmacrm-calibration-reference.json"


@pytest.fixture(scope="module")
def reference() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_crm_indifference_skeleton_matches_dfcrm_getprior(reference: dict) -> None:
    for case in reference["getprior_cases"]:
        skeleton = crm_indifference_skeleton(
            case["halfwidth"],
            case["target"],
            case["prior_mtd"],
            case["n_doses"],
            model=case["model"],
            intercept=case["intercept"],
        )
        expected = np.asarray(case["skeleton"], dtype=float)
        np.testing.assert_allclose(
            skeleton,
            expected,
            rtol=1e-13,
            atol=1e-15,
            err_msg=f"dfcrm::getprior mismatch for {case['name']}",
        )
        assert not skeleton.flags.writeable
        assert skeleton[case["prior_mtd"]] == pytest.approx(case["target"], rel=1e-14, abs=1e-15)
        if case["n_doses"] > 1:
            assert np.all(np.diff(skeleton) > 0.0)


def test_theorem3_nu_invariance_for_indifference_skeletons() -> None:
    s_low = crm_indifference_skeleton(0.05, 0.30, 1, 8)
    s_mid = crm_indifference_skeleton(0.05, 0.30, 4, 8)
    s_high = crm_indifference_skeleton(0.05, 0.30, 7, 8)
    ratios_12 = np.log(s_low) / np.log(s_mid)
    ratios_13 = np.log(s_low) / np.log(s_high)
    np.testing.assert_allclose(ratios_12, ratios_12[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ratios_13, ratios_13[0], rtol=1e-12, atol=1e-12)


def test_crm_indifference_skeleton_validation_and_underflow() -> None:
    with pytest.raises(ValueError, match="n_doses"):
        crm_indifference_skeleton(0.05, 0.30, 0, 0)
    with pytest.raises(ValueError, match="prior_mtd"):
        crm_indifference_skeleton(0.05, 0.30, 5, 5)
    with pytest.raises(ValueError, match="prior_mtd"):
        crm_indifference_skeleton(0.05, 0.30, True, 5)
    with pytest.raises(ValueError, match="target"):
        crm_indifference_skeleton(0.05, 1.0, 0, 5)
    with pytest.raises(ValueError, match="halfwidth"):
        crm_indifference_skeleton(0.30, 0.30, 2, 5)
    with pytest.raises(ValueError, match="halfwidth"):
        crm_indifference_skeleton(0.0, 0.30, 2, 5)
    with pytest.raises(ValueError, match="model"):
        crm_indifference_skeleton(0.05, 0.30, 2, 5, model="power")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="intercept"):
        crm_indifference_skeleton(0.05, 0.30, 2, 5, model="logistic", intercept=-1.0)
    # Extreme 20-dose downward recursion with large halfwidth underflows IEEE-754 float64.
    with pytest.raises(ArithmeticError, match="underflowed"):
        crm_indifference_skeleton(0.20, 0.30, 19, 20)


def test_skeleton_nonequivalence_matches_base_r(reference: dict) -> None:
    for case in reference["nonequivalence_cases"]:
        res = bmacrm_skeleton_nonequivalence(
            case["skeletons"], include_intercept=case["include_intercept"]
        )
        np.testing.assert_allclose(
            res.r_squared,
            case["r_squared"],
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"R^2 mismatch for {case['name']} (intercept={case['include_intercept']})",
        )
        assert res.mean_r_squared == pytest.approx(case["mean_r_squared"], rel=1e-12, abs=1e-12)
        assert res.nonequivalence == pytest.approx(case["nonequivalence"], rel=1e-12, abs=1e-12)
        assert not res.skeletons.flags.writeable
        assert not res.log_skeletons.flags.writeable
        assert not res.r_squared.flags.writeable


def test_nonequivalence_intercept_vs_zero_intercept_and_saturation() -> None:
    # p2 = 0.5 * p1^0.8 has log(p2) = log(0.5) + 0.8 * log(p1): not Definition-1 equivalent.
    p1 = np.array([0.05, 0.15, 0.30, 0.50, 0.70])
    p2 = 0.5 * (p1**0.8)
    with_int = bmacrm_skeleton_nonequivalence([p1, p2], include_intercept=True)
    no_int = bmacrm_skeleton_nonequivalence([p1, p2], include_intercept=False)
    assert with_int.nonequivalence == pytest.approx(0.0, abs=1e-12)
    assert no_int.nonequivalence > 0.01

    # Saturation check: K=3, J=3 is saturated with intercept, non-saturated without intercept.
    s3 = np.array(
        [
            crm_indifference_skeleton(0.02, 0.30, 0, 3),
            crm_indifference_skeleton(0.08, 0.30, 1, 3),
            crm_indifference_skeleton(0.15, 0.30, 2, 3),
        ]
    )
    sat = bmacrm_skeleton_nonequivalence(s3, include_intercept=True)
    nonsat = bmacrm_skeleton_nonequivalence(s3, include_intercept=False)
    assert sat.saturated is True
    assert sat.nonequivalence == pytest.approx(0.0, abs=1e-12)
    assert nonsat.saturated is False
    assert nonsat.nonequivalence > 0.0

    # Constant skeleton row yields R^2 = 1 cleanly under intercept OLS.
    const = bmacrm_skeleton_nonequivalence(
        [[0.30, 0.30, 0.30, 0.30], [0.10, 0.20, 0.30, 0.50]], include_intercept=True
    )
    assert const.r_squared[0] == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError, match="two-dimensional"):
        bmacrm_skeleton_nonequivalence([0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="2..20 models"):
        bmacrm_skeleton_nonequivalence([[0.1, 0.2, 0.3]])
    with pytest.raises(ValueError, match="nondecreasing"):
        bmacrm_skeleton_nonequivalence([[0.3, 0.2, 0.1], [0.1, 0.2, 0.3]])
    with pytest.raises(ValueError, match="boolean"):
        bmacrm_skeleton_nonequivalence([[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]], include_intercept=1)  # type: ignore[arg-type]


def test_top_q_rankings_match_base_r(reference: dict) -> None:
    spec = reference["top_q_rankings"]
    dummy_scenario = [[0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]]
    for include_intercept, key in ((True, "with_intercept"), (False, "without_intercept")):
        res = calibrate_bmacrm_skeletons(
            dummy_scenario,
            target=spec["target"],
            n_skeletons=spec["n_skeletons"],
            halfwidths=spec["halfwidth_grid"],
            prior_mtds=spec["prior_mtds"],
            include_intercept=include_intercept,
            top_n=10,
            cohorts=2,
            cohort_size=1,
            trials=1,
            rng=123,
        )
        assert res.total_candidates == 364
        for cand, expected in zip(res.evaluated_candidates, spec[key], strict=True):
            assert cand.rank == expected["rank"]
            np.testing.assert_allclose(cand.halfwidths, expected["halfwidths"], atol=1e-12)
            assert cand.nonequivalence == pytest.approx(
                expected["nonequivalence"], rel=1e-11, abs=1e-12
            )


def test_bmacrm_jasa_decision_matches_base_r(reference: dict) -> None:
    block = reference["jasa_decision"]
    for case in block["cases"]:
        post = fit_bmacrm(
            block["skeletons"],
            events=case["events"],
            subjects=case["subjects"],
            target=block["target"],
            prior_sd=block["prior_sd"],
        )
        decision = bmacrm_jasa_decision(
            post,
            current_dose=case["current_dose"],
            safety_cutoff=block["safety_cutoff"],
            final=case["final"],
        )
        assert decision.action == case["action"], case["name"]
        assert decision.dose == case["dose"], case["name"]
        assert decision.unconstrained_dose == case["unconstrained_dose"], case["name"]
        assert decision.step_limited is case["step_limited"], case["name"]
        assert decision.direction == case["direction"], case["name"]
        assert decision.safety_probability == pytest.approx(
            case["safety_probability"], rel=1e-9, abs=1e-10
        )


def test_bmacrm_jasa_decision_edge_cases() -> None:
    skels = [[0.10, 0.20, 0.30, 0.45, 0.60], [0.05, 0.15, 0.25, 0.40, 0.55]]
    prior_post = fit_bmacrm(skels, [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], target=0.30)
    start = bmacrm_jasa_decision(prior_post, starting_dose=1)
    assert start.action == "start"
    assert start.dose == 1
    assert start.direction == "start"

    with pytest.raises(ValueError, match="without observed subjects"):
        bmacrm_jasa_decision(prior_post, final=True)

    # allow_untried_final=False restricts final MTD to tried doses.
    post_low = fit_bmacrm(skels, [0, 0, 0, 0, 0], [3, 0, 0, 0, 0], target=0.30)
    final_unconstrained = bmacrm_jasa_decision(post_low, final=True, allow_untried_final=True)
    final_tried_only = bmacrm_jasa_decision(post_low, final=True, allow_untried_final=False)
    assert final_unconstrained.dose is not None and final_unconstrained.dose > 0
    assert final_tried_only.dose == 0

    # safety_cutoff=1.0 disables safety stopping even with all-toxic dose 0.
    toxic_post = fit_bmacrm(skels, [3, 0, 0, 0, 0], [3, 0, 0, 0, 0], target=0.30)
    stopped = bmacrm_jasa_decision(toxic_post, current_dose=0, safety_cutoff=0.9)
    kept = bmacrm_jasa_decision(toxic_post, current_dose=0, safety_cutoff=1.0)
    assert stopped.action == "stop" and stopped.dose is None
    assert kept.action == "treat" and kept.dose == 0

    with pytest.raises(ValueError, match="current_dose is required"):
        bmacrm_jasa_decision(toxic_post)
    with pytest.raises(ValueError, match="at least one observed subject"):
        bmacrm_jasa_decision(toxic_post, current_dose=2)


def test_fast_model_summary_matches_exact_fit_bmacrm() -> None:
    extreme = crm_indifference_skeleton(0.15, 0.30, 7, 8)
    standard = crm_indifference_skeleton(0.05, 0.30, 4, 8)
    cases = [
        (standard, np.zeros(8), np.zeros(8), sqrt(2.0)),
        (
            standard,
            np.array([0, 1, 1, 2, 0, 0, 0, 0], dtype=float),
            np.array([3, 3, 6, 6, 0, 0, 0, 0], dtype=float),
            sqrt(2.0),
        ),
        (
            standard,
            np.array([3, 0, 0, 0, 0, 0, 0, 0], dtype=float),
            np.array([3, 0, 0, 0, 0, 0, 0, 0], dtype=float),
            2.0,
        ),
        (standard, np.zeros(8), np.array([3, 3, 3, 3, 3, 3, 3, 3], dtype=float), 0.75),
        (
            extreme,
            np.array([0, 0, 0, 0, 1, 1, 2, 0], dtype=float),
            np.array([3, 3, 3, 3, 3, 3, 6, 0], dtype=float),
            sqrt(2.0),
        ),
    ]
    for skel, events, subjects, sd in cases:
        lnl = np.log(-np.log(skel))
        log_ev, dose_mean, od0 = _fast_model_summary(skel, lnl, events, subjects, 0.30, sd)
        exact = fit_bmacrm(skel, events, subjects, target=0.30, prior_sd=sd)
        log_binom = float(
            np.sum(
                gammaln(subjects + 1.0) - gammaln(events + 1.0) - gammaln(subjects - events + 1.0)
            )
        )
        assert log_ev == pytest.approx(
            float(exact.model_log_evidence[0] - log_binom), rel=1e-11, abs=1e-11
        )
        np.testing.assert_allclose(dose_mean, exact.model_dose_mean[0], rtol=1e-11, atol=1e-12)
        assert od0 == pytest.approx(
            float(exact.model_overdose_probability[0, 0]), rel=1e-11, abs=1e-12
        )


def test_fast_decision_matches_public_decision_helpers() -> None:
    skels = np.array(
        [
            [0.10, 0.21, 0.24, 0.30, 0.45],
            [0.15, 0.26, 0.29, 0.35, 0.50],
            [0.20, 0.31, 0.34, 0.40, 0.55],
        ]
    )
    states = [
        (np.array([0, 0, 0, 0, 0]), np.array([3, 3, 0, 0, 0]), 1, False),
        (np.array([0, 2, 0, 0, 0]), np.array([3, 3, 0, 0, 0]), 1, False),
        (np.array([0, 1, 2, 0, 0]), np.array([3, 6, 6, 0, 0]), 2, False),
        (np.array([3, 0, 0, 0, 0]), np.array([3, 0, 0, 0, 0]), 0, False),
        (np.array([0, 0, 1, 0, 0]), np.array([3, 3, 2, 0, 0]), 2, True),
        (np.array([0, 1, 2, 2, 0]), np.array([3, 6, 9, 3, 0]), 2, True),
    ]
    for ev, sb, cur, is_final in states:
        post = fit_bmacrm(skels, ev, sb, target=0.30)
        for policy in ("jasa", "crm_suite"):
            fast_dose = _decide_next_or_final(
                post.dose_mean,
                float(post.overdose_probability[0]),
                ev.astype(np.int64),
                sb.astype(np.int64),
                current_dose=cur,
                starting_dose=0,
                target=0.30,
                safety_cutoff=0.9,
                conduct_policy=policy,
                final=is_final,
            )
            pub = (
                bmacrm_jasa_decision(post, current_dose=cur, final=is_final)
                if policy == "jasa"
                else bmacrm_decision(post, current_dose=cur, final=is_final)
            )
            assert fast_dose == pub.dose


def test_calibrate_bmacrm_skeletons_modes_criteria_and_reproducibility() -> None:
    scenarios = [
        [0.06, 0.15, 0.30, 0.55, 0.65, 0.70],
        [0.02, 0.05, 0.10, 0.20, 0.30, 0.50],
    ]
    kwargs = dict(
        scenarios=scenarios,
        target=0.30,
        n_skeletons=3,
        halfwidths=[0.02, 0.05, 0.09, 0.14],
        top_n=3,
        cohorts=5,
        cohort_size=3,
        trials=20,
        rng=2026,
    )
    res1 = calibrate_bmacrm_skeletons(**kwargs)
    res2 = calibrate_bmacrm_skeletons(**kwargs)
    assert res1.to_json() == res2.to_json()
    assert res1.total_candidates == 4
    assert len(res1.evaluated_candidates) == 3
    assert res1.recommended is res1.evaluated_candidates[res1.recommended_index]
    assert not res1.recommended.skeletons.flags.writeable
    for cand in res1.evaluated_candidates:
        expected_mcse = np.sqrt(cand.scenario_pcs * (1.0 - cand.scenario_pcs) / res1.trials)
        np.testing.assert_allclose(cand.scenario_pcs_mcse, expected_mcse, atol=1e-15)

    # Minimax criterion, CRM Suite conduct, BMS, and Occam aggregation all run cleanly.
    res_minimax = calibrate_bmacrm_skeletons(
        **kwargs, criterion="minimax_pcs", conduct_policy="crm_suite", aggregation="bms"
    )
    assert res_minimax.criterion == "minimax_pcs"
    assert res_minimax.conduct_policy == "crm_suite"
    assert res_minimax.aggregation == "bms"

    res_occam = calibrate_bmacrm_skeletons(
        **kwargs, aggregation="occam", occam_threshold=0.25, include_intercept=False
    )
    assert res_occam.aggregation == "occam"
    assert res_occam.occam_threshold == 0.25
    assert res_occam.include_intercept is False

    # Cartesian mode exposes duplicate-halfwidth rank-deficient inflation vs distinct_combinations.
    res_cart = calibrate_bmacrm_skeletons(
        scenarios=scenarios,
        target=0.30,
        n_skeletons=3,
        halfwidths=[0.02, 0.08, 0.15],
        candidate_mode="cartesian",
        top_n=1,
        cohorts=3,
        cohort_size=3,
        trials=5,
        rng=7,
    )
    assert res_cart.total_candidates == 27
    # Top Q in cartesian mode has a duplicated halfwidth (rank-deficient).
    assert len(set(res_cart.evaluated_candidates[0].halfwidths.tolist())) == 2
    assert res_cart.max_nonequivalence > res1.max_nonequivalence


def test_pan_yuan_table1_benchmark_consistency() -> None:
    # Verify Pan & Yuan (2017) Table 1 single-skeleton CRM & empirical BMA-CRM on 2 scenarios.
    # Paper Table 1 (1,000 trials):
    #   Scenario 1 [0.06,0.15,0.30,0.55,0.60,0.65,0.68,0.70]: Emp PCS=66.5%, CRM PCS=67.6%
    #   Scenario 2 [0.02,0.03,0.05,0.07,0.30,0.50,0.70,0.80]: Emp PCS=61.5%, CRM PCS=59.0%
    scenarios = np.array(
        [
            [0.06, 0.15, 0.30, 0.55, 0.60, 0.65, 0.68, 0.70],
            [0.02, 0.03, 0.05, 0.07, 0.30, 0.50, 0.70, 0.80],
        ]
    )
    true_mtds = np.array([2, 4], dtype=np.int64)
    emp_skels = np.array(
        [
            [0.30, 0.39, 0.48, 0.57, 0.64, 0.71, 0.76, 0.81],
            [0.15, 0.19, 0.22, 0.26, 0.30, 0.34, 0.38, 0.42],
            [0.0001, 0.002, 0.01, 0.038, 0.095, 0.19, 0.30, 0.42],
        ]
    )
    pcs, mcse, _, _, _ = _simulate_candidate(
        emp_skels,
        scenarios,
        true_mtds,
        [201701, 201702],
        target=0.30,
        prior_sd=sqrt(2.0),
        log_relative_prior=np.zeros(3, dtype=float),
        aggregation="bma",
        occam_threshold=None,
        safety_cutoff=0.9,
        conduct_policy="jasa",
        cohorts=10,
        cohort_size=3,
        starting_dose=0,
        trials=200,
        cache={},
    )
    paper_pcs = np.array([0.665, 0.615])
    # Combined MCSE (200 sim trials + 1000 paper trials) <= ~0.04; check within 3.5 combined SE.
    combined_se = np.sqrt(mcse**2 + paper_pcs * (1.0 - paper_pcs) / 1000.0)
    assert np.all(np.abs(pcs - paper_pcs) <= 3.5 * combined_se)


def test_calibration_validation_errors() -> None:
    scenarios = [[0.05, 0.15, 0.30, 0.50]]
    with pytest.raises(ValueError, match="0.15 < target < 0.85"):
        calibrate_bmacrm_skeletons(scenarios, target=0.10)
    with pytest.raises(ValueError, match="duplicates"):
        calibrate_bmacrm_skeletons(scenarios, target=0.30, halfwidths=[0.04, 0.04, 0.08])
    with pytest.raises(ValueError, match="max_trial_simulations"):
        calibrate_bmacrm_skeletons(
            scenarios,
            target=0.30,
            halfwidths=[0.03, 0.06, 0.09, 0.12],
            top_n=4,
            trials=10,
            max_trial_simulations=10,
        )
    with pytest.raises(ValueError, match="occam_threshold"):
        calibrate_bmacrm_skeletons(
            scenarios,
            target=0.30,
            halfwidths=[0.03, 0.06, 0.09],
            aggregation="occam",
        )


def test_calibration_json_and_html_report_roundtrip(tmp_path: Path) -> None:
    scenarios = [
        [0.05, 0.15, 0.30, 0.50, 0.65],
        [0.02, 0.08, 0.15, 0.30, 0.50],
    ]
    res = calibrate_bmacrm_skeletons(
        scenarios,
        target=0.30,
        n_skeletons=3,
        halfwidths=[0.02, 0.06, 0.10, 0.14],
        top_n=2,
        cohorts=4,
        cohort_size=3,
        trials=10,
        rng=99,
    )
    json_path = save_bmacrm_calibration_report(res, tmp_path / "calibration.json")
    html_path = save_bmacrm_calibration_report(res, tmp_path / "calibration.html")
    assert json_path.exists()
    assert html_path.exists()

    reloaded_from_path = load_bmacrm_calibration_json(json_path)
    reloaded_from_str = load_bmacrm_calibration_json(res.to_json())
    assert reloaded_from_path.to_json() == res.to_json()
    assert reloaded_from_str.to_json() == res.to_json()
    assert not reloaded_from_path.recommended.skeletons.flags.writeable

    html_text = html_path.read_text(encoding="utf-8")
    assert "BMA-CRM Skeleton Calibration Report" in html_text
    assert "Recommended Skeleton Set" in html_text
    assert "Evaluated Top-Q Candidates" in html_text

    with pytest.raises(ValueError, match="schema_version"):
        load_bmacrm_calibration_json('{"schema_version": "unknown"}')
    with pytest.raises(ValueError, match="report_format"):
        save_bmacrm_calibration_report(res, tmp_path / "report.txt")
