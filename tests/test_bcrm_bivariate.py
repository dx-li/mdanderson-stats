"""Tests for native bivariate bCRM posteriors, Psi, 2-stage control, futility, and 4PL."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.bcrm_bivariate import (
    BCRMBivariateCurve,
    BCRMBivariateDesign,
    bcrm_4pl_probabilities,
    bcrm_futility_check,
    bcrm_native_extreme_allocation_probability,
    bcrm_psi_summary,
    bcrm_two_stage_decision,
    fit_bcrm_4pl,
    fit_bcrm_bivariate,
    simulate_bcrm_bivariate,
    simulate_bcrm_bivariate_trial,
)
from mdanderson_stats.bcrm_model import BCRMCurve, fit_bcrm

_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bcrm-native-reference.json"


def _load_fixture() -> dict:
    return json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))


def test_bcrm_psi_summary_matches_native_wine_fixture_exactly() -> None:
    """Native Psi and s.d.Psi reproduce bCRMmodel.exe to 6 significant digits."""
    fixture = _load_fixture()
    for row in fixture["psi_exact_checks"]:
        psi, sd = bcrm_psi_summary(row["k"], row["n"])
        assert psi == pytest.approx(row["psi"], abs=1e-6)
        assert sd == pytest.approx(row["sd_psi"], abs=1e-6)

    # Empty sample default
    assert bcrm_psi_summary(0, 0) == (0.5, 1.0)
    with pytest.raises(ValueError, match="0 <= total_both <= total_subjects"):
        bcrm_psi_summary(3, 2)


def test_single_and_bivariate_posteriors_match_wine_reference() -> None:
    """Single-outcome E[p(beta)] and bivariate averaged-x Beta1/Beta2/Psi match bCRMmodel.exe."""
    fixture = _load_fixture()

    # 1. Single-outcome Goodman case confirms E[p(beta)] (dose_mean), not p(E[beta]).
    sc = fixture["single_outcome_goodman_case"]
    curve_s = BCRMCurve(sc["skeleton"], alpha=sc["alpha"])
    fit_s = fit_bcrm(curve_s, events=sc["tox_events"], subjects=sc["subjects"])
    nat_s = sc["native"]
    assert fit_s.beta_mean == pytest.approx(nat_s["mean_beta1"], abs=0.025)
    assert fit_s.beta_sd == pytest.approx(nat_s["sd_beta1"], abs=0.015)
    np.testing.assert_allclose(fit_s.dose_mean, nat_s["toxicity_probs"], atol=0.015)

    # 2. Bivariate averaged-x case under tox_eff_allowed=True and tox_eff_allowed=False.
    bc = fixture["bivariate_probe_case"]
    biv_curve = BCRMBivariateCurve.create(
        bc["toxicity_skeleton"],
        bc["efficacy_skeleton"],
        alpha=bc["alpha"],
        doses=bc["doses"],
    )
    assert not biv_curve.x_averaged.flags.writeable
    np.testing.assert_allclose(
        biv_curve.x_averaged, 0.5 * (biv_curve.x_toxicity + biv_curve.x_efficacy)
    )

    for allow, key in [
        (True, "native_tox_eff_allowed_true"),
        (False, "native_tox_eff_allowed_false"),
    ]:
        post = fit_bcrm_bivariate(
            biv_curve,
            subjects=bc["subjects"],
            tox_events=bc["tox_events"],
            eff_events=bc["eff_events"],
            both_events=bc["both_events"],
            tox_eff_allowed=allow,
        )
        nat = bc[key]
        assert post.toxicity.beta_mean == pytest.approx(nat["mean_beta1"], abs=0.02)
        assert post.toxicity.beta_sd == pytest.approx(nat["sd_beta1"], abs=0.015)
        assert post.efficacy.beta_mean == pytest.approx(nat["mean_beta2"], abs=0.02)
        assert post.efficacy.beta_sd == pytest.approx(nat["sd_beta2"], abs=0.015)
        assert post.psi == pytest.approx(nat["psi"], abs=1e-6)
        assert post.psi_sd == pytest.approx(nat["sd_psi"], abs=1e-6)
        np.testing.assert_allclose(post.toxicity.dose_mean, nat["toxicity_probs"], atol=0.015)
        np.testing.assert_allclose(post.efficacy.dose_mean, nat["efficacy_probs"], atol=0.015)


def test_futility_check_matches_native_wine_boundary_probes() -> None:
    """Native empirical-difference futility rule reproduces strict < min_diff stopping."""
    fixture = _load_fixture()
    for case in fixture["futility_probe_cases"]:
        res = bcrm_futility_check(
            case["subjects"],
            eff_events=case["eff_events"],
            futility_mode="efficacy",
            min_hilow=case["min_hilow"],
            min_diff=case["min_diff"],
        )
        assert res.eligible is True
        assert res.stop_for_futility is case["native_stop"]
        assert res.observed_difference == pytest.approx(1.0 / 6.0)

    # Not eligible when either extreme dose has fewer than min_hilow subjects.
    inelig = bcrm_futility_check(
        [5, 0, 0, 0, 0, 6],
        eff_events=[0, 0, 0, 0, 0, 0],
        futility_mode="efficacy",
        min_hilow=6,
        min_diff=0.5,
    )
    assert inelig.eligible is False
    assert inelig.stop_for_futility is False


def test_native_extreme_allocation_clamping() -> None:
    """Native extreme-dose probability clamps to [0.25 * p_T, min(0.5, 4 * p_T)]."""
    assert bcrm_native_extreme_allocation_probability(0.0, 0.1) == 0.0
    assert bcrm_native_extreme_allocation_probability(0.2, 0.2, correction=2.0) == pytest.approx(
        0.2
    )
    # Severe under-allocation clamps at min(0.5, 4 * p_T)
    assert bcrm_native_extreme_allocation_probability(0.1, 0.0, correction=100.0) == pytest.approx(
        0.4
    )
    assert bcrm_native_extreme_allocation_probability(0.2, 0.0, correction=100.0) == pytest.approx(
        0.5
    )
    # Severe over-allocation clamps at 0.25 * p_T
    assert bcrm_native_extreme_allocation_probability(0.2, 1.0, correction=100.0) == pytest.approx(
        0.05
    )


def test_two_stage_mtd_to_med_transitions_and_phase1_star() -> None:
    """Two-stage controller covers Phase 1, Phase 2 (MED <= MTD), Phase 1*, and stopping."""
    pt = np.array([0.05, 0.12, 0.22, 0.35, 0.55, 0.75])
    pe = np.array([0.10, 0.45, 0.60, 0.75, 0.85, 0.92])

    # First allocation
    d0 = bcrm_two_stage_decision(
        pt, pe, [0, 0, 0, 0, 0, 0], target_tox=0.30, target_eff=0.40, max_subjects=30, start_index=1
    )
    assert d0.phase == "first_allocation"
    assert d0.next_index == 1
    assert d0.stop is False

    # Still in Phase 1 (MTD=2, n[2]=4 < max_subj_at_mtd=6)
    d1 = bcrm_two_stage_decision(
        pt,
        pe,
        [2, 2, 4, 0, 0, 0],
        target_tox=0.30,
        target_eff=0.40,
        max_subjects=30,
        min_size_phase1=6,
    )
    assert d1.phase == "phase1"
    assert d1.mtd_index == 2
    assert d1.next_index == 2

    # Phase 2 transition: n[MTD=2] == 6, N=10 >= 6 -> MED=1 (lowest dose with pe >= 0.40, <= MTD=2)
    d2 = bcrm_two_stage_decision(
        pt,
        pe,
        [2, 2, 6, 0, 0, 0],
        target_tox=0.30,
        target_eff=0.40,
        max_subjects=30,
        min_size_phase1=6,
    )
    assert d2.phase == "phase2"
    assert d2.mtd_index == 2
    assert d2.med_index == 1
    assert d2.next_index == 1
    assert d2.in_phase1 is False

    # Reached max on MED (n[1] == 6) -> stop
    d2_stop = bcrm_two_stage_decision(
        pt,
        pe,
        [2, 6, 6, 0, 0, 0],
        target_tox=0.30,
        target_eff=0.40,
        max_subjects=30,
        min_size_phase1=6,
    )
    assert d2_stop.phase == "reached_max_med"
    assert d2_stop.stop is True
    assert d2_stop.next_index is None

    # No efficacious dose <= MTD (pe_low all < 0.40 for doses 0..2): Phase 1* until n[MTD] >= 12
    pe_low = np.array([0.05, 0.15, 0.25, 0.50, 0.70, 0.85])
    d_star = bcrm_two_stage_decision(
        pt,
        pe_low,
        [2, 2, 6, 0, 0, 0],
        target_tox=0.30,
        target_eff=0.40,
        max_subjects=30,
        min_size_phase1=6,
    )
    assert d_star.phase == "phase1_star"
    assert d_star.mtd_index == 2
    assert d_star.med_index is None
    assert d_star.next_index == 2

    d_no_eff = bcrm_two_stage_decision(
        pt,
        pe_low,
        [2, 2, 12, 0, 0, 0],
        target_tox=0.30,
        target_eff=0.40,
        max_subjects=30,
        min_size_phase1=6,
    )
    assert d_no_eff.phase == "no_efficacious_dose_stop"
    assert d_no_eff.stop is True


def test_fit_bcrm_4pl_matches_native_wine_mle_and_posterior_curve() -> None:
    """Post-trial 4PL Hill MLE and Bayesian credible curve match bCRMmodel.exe."""
    fixture = _load_fixture()
    bc = fixture["bivariate_probe_case"]
    nat = bc["native_tox_eff_allowed_true"]

    res = fit_bcrm_4pl(
        bc["doses"],
        bc["tox_events"],
        bc["subjects"],
        confidence=0.95,
        mcmc_draws=6000,
        burnin=1500,
        seed=2026,
    )
    # Exact Nelder-Mead MLE match against bCRMmodel.exe
    assert res.alpha == pytest.approx(nat["four_pl_mle"]["alpha"], rel=1e-2)
    assert res.beta == pytest.approx(nat["four_pl_mle"]["beta"], rel=1e-2)
    assert res.upper == pytest.approx(nat["four_pl_mle"]["upper"], rel=1e-2)
    assert res.lower == pytest.approx(nat["four_pl_mle"]["lower"], abs=1e-4)

    # Posterior mean and 95% credible curve agree within MCMC tolerance and are ordered
    assert not res.curve_mean.flags.writeable
    assert np.all(res.curve_lower <= res.curve_mean)
    assert np.all(res.curve_mean <= res.curve_upper)
    np.testing.assert_allclose(res.curve_mean, nat["four_pl_curve_mean"], atol=0.05)

    # Curve probability helper matches manual Hill formula
    p_eval = bcrm_4pl_probabilities(bc["doses"], res.alpha, res.beta, res.upper, res.lower)
    d = np.asarray(bc["doses"], float)
    expected = res.lower + (res.upper - res.lower) * (d**res.alpha) / (
        d**res.alpha + res.beta**res.alpha
    )
    np.testing.assert_allclose(p_eval, expected)


def test_bivariate_two_stage_simulation_with_futility_and_4pl_reproducible() -> None:
    """End-to-end bivariate 2-stage simulation replays identically and supports futility & 4PL."""
    curve = BCRMBivariateCurve.create(
        [0.06, 0.10, 0.20, 0.30, 0.50, 0.70],
        [0.10, 0.20, 0.40, 0.60, 0.80, 0.95],
        alpha=3.0,
        doses=[100, 210, 330, 460, 600, 750],
    )
    design = BCRMBivariateDesign(
        curve=curve,
        target_tox=0.30,
        target_eff=0.40,
        cohort_size=2,
        max_subjects=24,
        min_size_phase1=6,
        enable_second=True,
        enable_extra=True,
        futility_mode="efficacy",
        min_hilow=4,
        min_diff=0.10,
        prob_min=0.20,
        prob_max=0.20,
        fit_4pl=True,
    )
    true_tox = [0.06, 0.10, 0.20, 0.30, 0.50, 0.70]
    true_eff = [0.10, 0.20, 0.40, 0.60, 0.80, 0.95]

    t1 = simulate_bcrm_bivariate_trial(design, true_tox, true_eff, seed=77, four_pl_draws=500)
    t2 = simulate_bcrm_bivariate_trial(design, true_tox, true_eff, seed=77, four_pl_draws=500)
    np.testing.assert_array_equal(t1.subjects, t2.subjects)
    np.testing.assert_array_equal(t1.tox_events, t2.tox_events)
    np.testing.assert_array_equal(t1.eff_events, t2.eff_events)
    assert t1.stop_reason == t2.stop_reason
    assert t1.four_pl is not None
    assert t1.four_pl.alpha == t2.four_pl.alpha
    assert not t1.subjects.flags.writeable

    # Multi-trial simulation on a flat/futile efficacy curve triggers futility stops
    flat_design = BCRMBivariateDesign(
        curve=curve,
        target_tox=0.30,
        target_eff=0.40,
        cohort_size=2,
        max_subjects=24,
        min_size_phase1=6,
        enable_second=True,
        enable_extra=True,
        futility_mode="efficacy",
        min_hilow=4,
        min_diff=0.25,
        prob_min=0.30,
        prob_max=0.30,
        fit_4pl=False,
    )
    sim = simulate_bcrm_bivariate(
        flat_design,
        true_tox=[0.05, 0.08, 0.12, 0.18, 0.25, 0.35],
        true_eff=[0.20, 0.20, 0.20, 0.20, 0.20, 0.20],
        trials=12,
        seed=123,
    )
    assert sim.trials == 12
    assert sim.futility_stop_rate > 0.0
    assert sim.mean_subjects <= 24.0
    assert not sim.mtd_selection_rate.flags.writeable
