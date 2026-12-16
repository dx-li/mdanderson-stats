"""Tests for parametric rBOP2 cutoff rules, allocation splitting, and automatic calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.rbop2_binary import rbop2_binary_design
from mdanderson_stats.rbop2_parametric import (
    calibrate_rbop2_binary_parametric,
    rbop2_arm_looks,
    rbop2_beta_prior,
    rbop2_compact_boundary_table,
    rbop2_native_grid,
    rbop2_parametric_cutoffs,
)

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "rbop2-recovered-reference.json").read_text(
        encoding="utf-8"
    )
)


def test_rbop2_arm_looks_exact_splitting_and_validation() -> None:
    equal = rbop2_arm_looks([20, 40, 60, 80], allocation_ratio=1.0)
    np.testing.assert_array_equal(equal, [[10, 10], [20, 20], [30, 30], [40, 40]])
    assert not equal.flags.writeable

    unequal = rbop2_arm_looks([5, 10, 15], allocation_ratio=1.5)
    np.testing.assert_array_equal(unequal, [[3, 2], [6, 4], [9, 6]])

    two_to_one = rbop2_arm_looks([6, 12], allocation_ratio=2.0)
    np.testing.assert_array_equal(two_to_one, [[4, 2], [8, 4]])

    one_to_three = rbop2_arm_looks([4, 8], allocation_ratio=1.0 / 3.0)
    np.testing.assert_array_equal(one_to_three, [[1, 3], [2, 6]])

    # Reject non-integer arm splits (no silent rounding, matching server.R).
    with pytest.raises(ValueError, match="exact integer arm sizes"):
        rbop2_arm_looks([10, 20], allocation_ratio=2.0)
    with pytest.raises(ValueError, match="strictly positive"):
        rbop2_arm_looks([10, 20], allocation_ratio=0.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        rbop2_arm_looks([20, 20], allocation_ratio=1.0)
    with pytest.raises(ValueError, match="positive integers"):
        rbop2_arm_looks([True, False], allocation_ratio=1.0)


def test_rbop2_beta_prior_conversion_and_validation() -> None:
    prior = rbop2_beta_prior(0.25, 0.20, experimental_ess=2.0, control_ess=1.0)
    np.testing.assert_allclose(prior, [[0.5, 1.5], [0.2, 0.8]])
    assert not prior.flags.writeable
    with pytest.raises(ValueError, match="strictly in"):
        rbop2_beta_prior(0.0, 0.2)
    with pytest.raises(ValueError, match="strictly positive"):
        rbop2_beta_prior(0.2, 0.2, control_ess=0.0)


def test_parametric_cutoffs_match_r_reference() -> None:
    for case in FIXTURE["parametric_cutoffs"]:
        cutoffs = rbop2_parametric_cutoffs(
            case["totals"],
            lam=case["lam"],
            gamma=case["gamma"],
            monitoring=case["monitoring"],
        )
        expected = case["result"]
        np.testing.assert_allclose(
            cutoffs.information_fraction, expected["information_fraction"], atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            cutoffs.lower_cutoffs, expected["lower_cutoffs"], atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(
            cutoffs.upper_cutoffs, expected["upper_cutoffs"], atol=1e-13, rtol=0
        )
        assert cutoffs.lower_cutoffs[-1] == cutoffs.upper_cutoffs[-1] == case["lam"]
        assert not cutoffs.lower_cutoffs.flags.writeable

    # Also accepts 2D [n_E, n_C] looks directly.
    cutoffs_2d = rbop2_parametric_cutoffs(
        [[10, 10], [20, 20], [30, 30], [40, 40]],
        lam=0.92,
        gamma=1.0,
        monitoring="superiority_and_futility",
    )
    expected0 = FIXTURE["parametric_cutoffs"][0]["result"]
    np.testing.assert_allclose(
        cutoffs_2d.upper_cutoffs, expected0["upper_cutoffs"], atol=1e-13, rtol=0
    )


def test_native_grids_match_r_reference() -> None:
    grids = FIXTURE["native_grids"]
    shiny_lam, shiny_gamma = rbop2_native_grid(alpha=0.1, preset="shiny")
    np.testing.assert_allclose(shiny_lam, grids["shiny_lam"], atol=1e-14, rtol=0)
    np.testing.assert_allclose(shiny_gamma, grids["shiny_gamma"], atol=1e-14, rtol=0)
    assert shiny_lam.size == 44
    assert shiny_gamma.size == 21
    assert not shiny_lam.flags.writeable

    script_lam, script_gamma = rbop2_native_grid(alpha=0.05, preset="script")
    np.testing.assert_allclose(script_lam, grids["script_lam_alpha_005"], atol=1e-14, rtol=0)
    np.testing.assert_allclose(script_gamma, grids["script_gamma"], atol=1e-14, rtol=0)
    assert script_gamma.size == 5


def test_binary_parametric_calibration_matches_r_reference() -> None:
    block = FIXTURE["binary_parametric_calibration"]
    looks = block["looks"]
    prior = block["prior"]
    for case in block["cases"]:
        cal = calibrate_rbop2_binary_parametric(
            looks,
            calibration_prior=prior,
            endpoint=case["endpoint"],
            control_rate=case["control_rate"],
            alternative_experimental_rate=case["alternative_experimental_rate"],
            margin=case["margin"],
            alpha=case["alpha"],
            monitoring=case["monitoring"],
            lam_grid=case["lam_grid"],
            gamma_grid=case["gamma_grid"],
        )
        assert cal.null_rates[0] == pytest.approx(case["null_experimental_rate"], abs=1e-15)
        assert cal.selected_lam == case["selected_lam"]
        assert cal.selected_gamma == case["selected_gamma"]
        np.testing.assert_allclose(
            cal.calibration_type_i_error, case["type_i_error"], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(cal.calibration_power, case["power"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            cal.calibration_expected_null_sample_size, case["expected_null_n"], atol=1e-11, rtol=0
        )
        np.testing.assert_allclose(
            cal.calibration_expected_alt_sample_size, case["expected_alt_n"], atol=1e-11, rtol=0
        )
        assert not cal.feasible.flags.writeable
        assert not cal.calibration_power.flags.writeable


def test_binary_table_s2_noninferiority_matches_r_reference() -> None:
    s2 = FIXTURE["binary_table_s2_exact"]
    cutoffs = rbop2_parametric_cutoffs(
        s2["looks"], lam=s2["lam"], gamma=s2["gamma"], monitoring=s2["monitoring"]
    )
    design = rbop2_binary_design(
        s2["looks"],
        prior=s2["prior"],
        endpoint="efficacy",
        margin=s2["margin"],
        lower_cutoffs=cutoffs.lower_cutoffs,
        upper_cutoffs=cutoffs.upper_cutoffs,
    )
    oc = design.operating_characteristics(
        [row["experimental_rate"] for row in s2["scenarios"]],
        [row["control_rate"] for row in s2["scenarios"]],
    )
    np.testing.assert_allclose(
        oc.overall_positive,
        [row["overall_positive"] for row in s2["scenarios"]],
        atol=1e-11,
        rtol=0,
    )
    np.testing.assert_allclose(
        oc.expected_total_sample_size,
        [row["expected_total"] for row in s2["scenarios"]],
        atol=1e-10,
        rtol=0,
    )


def test_compact_boundary_table_matches_full_boundary_masks() -> None:
    looks = rbop2_arm_looks([5, 10], allocation_ratio=1.5)
    for endpoint in ("efficacy", "toxicity"):
        for monitoring in ("futility", "superiority_and_futility"):
            cutoffs = rbop2_parametric_cutoffs(looks, lam=0.80, gamma=0.8, monitoring=monitoring)
            design = rbop2_binary_design(
                looks,
                prior=[[0.5, 0.5], [0.5, 0.5]],
                endpoint=endpoint,
                margin=0.0,
                lower_cutoffs=cutoffs.lower_cutoffs,
                upper_cutoffs=cutoffs.upper_cutoffs,
            )
            rows = rbop2_compact_boundary_table(design, monitoring=monitoring)
            # Reconstruct per-(look, e, c) decisions from compact rows and check exact match.
            tables = design._tables()
            for look_idx, (ne, nc) in enumerate(looks):
                look_rows = [r for r in rows if r.look == look_idx + 1]
                covered = set()
                f_mask, s_mask = tables[look_idx]
                for row in look_rows:
                    assert row.n_experimental == int(ne)
                    assert row.n_control == int(nc)
                    for c in range(row.control_events_min, row.control_events_max + 1):
                        covered.add(c)
                        for e in range(int(ne) + 1):
                            if endpoint == "efficacy":
                                f_pred = (
                                    row.futility_diff_cutoff is not None
                                    and (e - c) <= row.futility_diff_cutoff
                                )
                                s_pred = (
                                    row.superiority_diff_cutoff is not None
                                    and (e - c) >= row.superiority_diff_cutoff
                                )
                            else:
                                f_pred = (
                                    row.futility_diff_cutoff is not None
                                    and (e - c) >= row.futility_diff_cutoff
                                )
                                s_pred = (
                                    row.superiority_diff_cutoff is not None
                                    and (e - c) <= row.superiority_diff_cutoff
                                )
                            assert f_pred == bool(f_mask[e, c])
                            if (
                                monitoring == "superiority_and_futility"
                                or look_idx == len(looks) - 1
                            ):
                                assert s_pred == bool(s_mask[e, c])
                            else:
                                assert row.superiority_diff_cutoff is None
                assert covered == set(range(int(nc) + 1))


def test_distinct_analysis_prior_and_infeasible_and_budget_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    looks = [[2, 2], [4, 4]]
    cal = calibrate_rbop2_binary_parametric(
        looks,
        calibration_prior=[[0.2, 0.8], [0.2, 0.8]],
        analysis_prior=[[1.5, 0.5], [0.5, 1.5]],
        endpoint="efficacy",
        control_rate=0.2,
        alternative_experimental_rate=0.6,
        alpha=0.25,
        lam_grid=[0.7, 0.85],
        gamma_grid=[0.7, 1.0],
    )
    assert cal.selected_design is not None
    np.testing.assert_allclose(cal.selected_design.prior, [[1.5, 0.5], [0.5, 1.5]])
    assert not np.array_equal(cal.calibration_type_i_error, cal.analysis_type_i_error)

    infeasible = calibrate_rbop2_binary_parametric(
        looks,
        calibration_prior=[[1.0, 1.0], [1.0, 1.0]],
        endpoint="efficacy",
        control_rate=0.5,
        alternative_experimental_rate=0.7,
        alpha=1e-6,
        lam_grid=[0.6, 0.7],
        gamma_grid=[0.8, 1.0],
    )
    assert infeasible.selected_design is None
    assert infeasible.selected_lam is None
    assert not infeasible.feasible.any()

    def unexpected(*args: object, **kwargs: object) -> object:
        raise AssertionError("surface should not be computed when work exceeds max_work")

    monkeypatch.setattr("mdanderson_stats.rbop2_parametric._surface", unexpected)
    with pytest.raises(ValueError, match="max_work"):
        calibrate_rbop2_binary_parametric(
            looks,
            calibration_prior=[[1.0, 1.0], [1.0, 1.0]],
            endpoint="efficacy",
            control_rate=0.3,
            alternative_experimental_rate=0.6,
            lam_grid=[0.7, 0.8],
            gamma_grid=[0.8, 1.0],
            max_work=1,
        )
