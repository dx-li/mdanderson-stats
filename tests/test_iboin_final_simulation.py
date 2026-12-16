import numpy as np
import pytest

from mdanderson_stats.boin import BOINDesign
from mdanderson_stats.iboin import IBOINDesign
from mdanderson_stats.iboin_final import (
    select_iboin_mtd,
    select_iboin_mtd_native,
    select_iboin_trial_mtd,
)
from mdanderson_stats.iboin_simulation import simulate_iboin, simulate_iboin_trial
from mdanderson_stats.iboin_trial import replay_iboin_trial


def test_final_rates_follow_explicit_raw_and_borrowed_equations():
    design = IBOINDesign([0.1, 0.25, 0.4], [4, 2, 3], target=0.25)
    raw = select_iboin_mtd(
        design,
        [4, 4, 4],
        [0, 2, 4],
        prior_mode="none",
        isotonic_weights="equal",
    )
    np.testing.assert_allclose(raw.raw_rate, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(raw.isotonic_rate, [0.0, 0.5, 1.0])
    borrowed = select_iboin_mtd(
        design,
        [4, 4, 4],
        [0, 2, 4],
        prior_mode="original",
        isotonic_weights="effective",
    )
    expected = (np.array([0, 2, 4]) + np.array([4, 2, 3]) * np.array([0.1, 0.25, 0.4])) / np.array(
        [8, 6, 7]
    )
    np.testing.assert_allclose(borrowed.raw_rate, expected)
    np.testing.assert_array_equal(borrowed.prior_ess_used, [4, 2, 3])
    assert borrowed.weight_mode == "effective"


def test_isotonic_fit_uses_eliminated_treated_dose_and_ties_are_explicit():
    design = IBOINDesign([0.1, 0.25, 0.4], [0, 0, 0], target=0.25, elimination_probability=0.999)
    result = select_iboin_mtd(
        design,
        [2, 2, 2],
        [0, 2, 1],
        prior_mode="none",
        isotonic_weights=[1, 10, 1],
        eliminated=np.array([False, True, False]),
        tie_policy="lowest",
    )
    # The middle treated dose participates in the fit even though it cannot be selected.
    assert result.fit_mask.tolist() == [True, True, True]
    assert result.candidate_mask.tolist() == [True, False, False]
    assert result.selected_dose == 1
    tied_low = select_iboin_mtd(
        design,
        [4, 4, 0],
        [1, 1, 0],
        prior_mode="none",
        isotonic_weights="equal",
        tie_policy="lowest",
    )
    tied_high = select_iboin_mtd(
        design,
        [4, 4, 0],
        [1, 1, 0],
        prior_mode="none",
        isotonic_weights="equal",
        tie_policy="highest",
    )
    assert tied_low.selected_dose == 1 and tied_high.selected_dose == 2


def test_extra_safe_terminal_suppresses_mtd_even_without_elimination():
    design = IBOINDesign(
        [0.1, 0.25, 0.4],
        [0, 0, 0],
        target=0.25,
        elimination_probability=0.99,
        extra_safe=True,
    )
    # Three of four DLTs crosses the stricter extra-safe cutoff but not .99.
    result = select_iboin_mtd(
        design,
        [4, 0, 0],
        [3, 0, 0],
        prior_mode="none",
        isotonic_weights="patients",
    )
    assert result.safety_stopped
    assert result.selected_dose is None
    assert not result.eliminated.any()


def test_trial_selector_requires_terminal_replay_and_honors_safety_stop():
    design = IBOINDesign([0.1, 0.25, 0.4], [0, 0, 0], target=0.25)
    pending = replay_iboin_trial(design, [], [], cohort_size=1, titration=False, max_patients=3)
    with pytest.raises(ValueError, match="terminal"):
        select_iboin_trial_mtd(design, pending, prior_mode="none", isotonic_weights="patients")
    terminal = replay_iboin_trial(
        design,
        [1, 1, 1],
        [0, 0, 0],
        cohort_size=1,
        titration=False,
        max_patients=3,
    )
    selected = select_iboin_trial_mtd(
        design, terminal, prior_mode="none", isotonic_weights="patients"
    )
    assert terminal.stop_reason == "stop_safety"
    assert selected.safety_stopped and selected.selected_dose is None


def test_single_trial_uses_shared_conduct_and_mutually_exclusive_severity():
    design = IBOINDesign([0.1, 0.25, 0.4], [0, 0, 0], target=0.25)
    result = simulate_iboin_trial(
        design,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        cohort_size=1,
        max_patients=4,
        prior_mode="none",
        isotonic_weights="equal",
        seed=42,
        titration=False,
    )
    assert result.replay.assigned_dose.tolist() == [1, 2, 3, 3]
    assert not result.replay.dlt.any() and not result.replay.grade2.any()
    assert result.selection.selected_dose == 1
    with pytest.raises(ValueError, match="sum to at most one"):
        simulate_iboin_trial(
            design,
            [0.7, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            cohort_size=1,
            max_patients=4,
            prior_mode="none",
            isotonic_weights="equal",
            seed=42,
            titration=False,
        )


def test_aggregate_simulation_replays_seeds_and_conserves_counts():
    design = IBOINDesign([0.1, 0.25, 0.4], [0, 0, 0], target=0.25)
    args = dict(
        design=design,
        grade2_probability=[0.1, 0.2, 0.1],
        dlt_probability=[0.02, 0.1, 0.25],
        cohort_size=2,
        max_patients=12,
        repetitions=8,
        prior_mode="none",
        isotonic_weights="patients",
        titration=True,
    )
    first = simulate_iboin(**args, seed=314)
    second = simulate_iboin(**args, seed=314)
    replayed = simulate_iboin(**args, trial_seeds=first.trial_seeds)
    np.testing.assert_array_equal(first.trial_seeds, second.trial_seeds)
    np.testing.assert_array_equal(first.selected_dose, second.selected_dose)
    np.testing.assert_array_equal(first.stop_reason, replayed.stop_reason)
    np.testing.assert_array_equal(first.total_patients, replayed.total_patients)
    assert first.selection_probability.sum() == 1
    assert first.stop_reason_probability.sum() == 1
    assert np.all(first.mean_grade2_by_dose + first.mean_dlt_by_dose <= first.mean_patients_by_dose)
    assert np.isfinite(first.mean_patients_mcse).all()
    assert np.isfinite(first.mean_dlt_mcse).all()
    assert np.isfinite(first.mean_grade2_mcse).all()
    assert np.isfinite(first.total_patients_mcse)


def test_simulation_validates_selection_policy_and_real_probabilities_pre_rng():
    design = IBOINDesign([0.1, 0.25, 0.4], [0, 0, 0], target=0.25)
    with pytest.raises(ValueError, match="positive at every dose"):
        simulate_iboin(
            design,
            [0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1],
            cohort_size=1,
            max_patients=3,
            repetitions=2,
            prior_mode="none",
            isotonic_weights=[1.0, 1.0, 0.0],
            seed=1,
        )


def test_final_selector_rejects_complex_counts_and_custom_weights():
    design = IBOINDesign([0.1, 0.25, 0.4], [0, 0, 0], target=0.25)
    with pytest.raises(ValueError, match="counts must be real"):
        select_iboin_mtd(
            design,
            np.array([2 + 0j, 2, 2]),
            [0, 0, 0],
            prior_mode="none",
            isotonic_weights="equal",
        )
    with pytest.raises(ValueError, match="weights must be real"):
        select_iboin_mtd(
            design,
            [2, 2, 2],
            [0, 0, 0],
            prior_mode="none",
            isotonic_weights=np.array([1 + 0j, 1, 1]),
        )
    with pytest.raises(ValueError, match="must be real"):
        simulate_iboin_trial(
            design,
            np.array([0.1 + 0j, 0.1, 0.1]),
            [0.1, 0.1, 0.1],
            cohort_size=1,
            max_patients=3,
            prior_mode="none",
            isotonic_weights="equal",
            seed=1,
        )


def test_single_repetition_mean_mcse_is_undefined():
    design = IBOINDesign([0.1, 0.25, 0.4], [0, 0, 0], target=0.25)
    result = simulate_iboin(
        design,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        cohort_size=1,
        max_patients=3,
        repetitions=1,
        prior_mode="none",
        isotonic_weights="equal",
        seed=3,
        titration=False,
    )
    assert np.isnan(result.mean_patients_mcse).all()
    assert np.isnan(result.mean_dlt_mcse).all()
    assert np.isnan(result.mean_grade2_mcse).all()
    assert np.isnan(result.total_patients_mcse)


def test_native_select_mtd_probe_1a_on_and_off_and_1b_beta_posterior():
    # Probe 1a / 1a-OFF: Beta(p0*n0 + 0.05 + y, (1-p0)*n0 + 0.05 + n - y) with prior ON,
    # and Beta(0.05 + y, 0.05 + n - y) with prior OFF (matching ordinary BOIN select_mtd).
    design = IBOINDesign([0.06, 0.14, 0.25, 0.38, 0.50], [2, 2, 2, 2, 2], target=0.25)
    n = [3, 3, 6, 3, 0]
    y = [0, 0, 1, 2, 0]

    # Probe 1a: prior ON via native preset and default select_iboin_mtd.
    on = select_iboin_mtd_native(design, n, y, incorporate_prior=True)
    default_on = select_iboin_mtd(design, n, y)
    np.testing.assert_allclose(on.isotonic_rate, default_on.isotonic_rate, equal_nan=True)
    np.testing.assert_allclose(on.isotonic_interval, default_on.isotonic_interval, equal_nan=True)
    assert on.selected_dose == default_on.selected_dose == 3
    q = np.array([0.06, 0.14, 0.25, 0.38])
    ess = np.array([2.0, 2.0, 2.0, 2.0])
    a = q * ess + 0.05 + np.array([0, 0, 1, 2])
    b = (1 - q) * ess + 0.05 + np.array([3, 3, 5, 1])
    np.testing.assert_allclose(on.raw_rate[:4], a / (a + b))
    np.testing.assert_allclose(on.isotonic_weights[:4], (a + b) ** 2 * (a + b + 1.0) / (a * b))
    assert np.isnan(on.isotonic_rate[4]) and np.isnan(on.isotonic_interval[4]).all()

    # Probe 1a-OFF: prior OFF matches ordinary BOINDesign.select_mtd on estimates, CIs, and MTD.
    off = select_iboin_mtd_native(design, n, y, incorporate_prior=False)
    boin = BOINDesign(target=0.25).select_mtd(n, y)
    np.testing.assert_allclose(off.isotonic_rate, boin.isotonic_mean, equal_nan=True)
    np.testing.assert_allclose(off.isotonic_interval, boin.isotonic_interval, equal_nan=True)
    assert off.selected_dose == boin.dose == 3

    # Probe 1b: monotone counts with unequal ESS confirm Beta(0.05, 0.05) + prior borrowing.
    design_1b = IBOINDesign([0.10, 0.30, 0.50], [2, 6, 2], target=0.30)
    res_1b = select_iboin_mtd_native(design_1b, [3, 6, 3], [0, 2, 2], incorporate_prior=True)
    a_1b = np.array([0.2 + 0.05, 1.8 + 2.05, 1.0 + 2.05])
    b_1b = np.array([1.8 + 3.05, 4.2 + 4.05, 1.0 + 1.05])
    np.testing.assert_allclose(res_1b.isotonic_rate, a_1b / (a_1b + b_1b))
    assert res_1b.selected_dose == 2


def test_native_select_mtd_probe_1c_inverse_variance_pava():
    # Live V1.6.3.0 Probe 1c uniquely distinguishes inverse-posterior-variance PAVA weights:
    # phi=0.3, skel=[0.1, 0.3, 0.5], ESS=[1, 10, 1], n=[3, 3, 3]
    # y=[2, 0, 3] -> est [0.29, 0.29, 0.87], MTD=2
    # y=[3, 0, 3] -> est [0.38, 0.38, 0.87], no MTD
    design = IBOINDesign([0.1, 0.3, 0.5], [1, 10, 1], target=0.3)

    res_203 = select_iboin_mtd_native(design, [3, 3, 3], [2, 0, 3])
    np.testing.assert_allclose(np.round(res_203.isotonic_rate, 2), [0.29, 0.29, 0.87])
    assert res_203.selected_dose == 2

    res_303 = select_iboin_mtd_native(design, [3, 3, 3], [3, 0, 3])
    np.testing.assert_allclose(np.round(res_303.isotonic_rate, 2), [0.38, 0.38, 0.87])
    assert res_303.selected_dose is None
    assert res_303.safety_stopped


def test_native_select_mtd_ties_2a_through_2f():
    # Standard BOIN 1e-10 * j perturbation tie rules:
    # 2a: equal estimates < phi -> highest tied dose
    d30 = IBOINDesign([0.1, 0.3, 0.5], [0, 0, 0], target=0.3)
    res_2a = select_iboin_mtd_native(d30, [3, 3, 3], [0, 0, 0], incorporate_prior=False)
    assert res_2a.selected_dose == 3

    # 2b: equal estimates > phi -> lowest tied dose
    d25 = IBOINDesign([0.1, 0.25, 0.4], [0, 0, 0], target=0.25)
    res_2b = select_iboin_mtd_native(
        d25, [6, 6, 0], [2, 2, 0], incorporate_prior=False, bound_mtd=False
    )
    assert res_2b.selected_dose == 1

    # 2c: equal estimates == phi -> lowest tied dose
    d50 = IBOINDesign([0.2, 0.5, 0.8], [0, 0, 0], target=0.5)
    res_2c = select_iboin_mtd_native(d50, [4, 4, 0], [2, 2, 0], incorporate_prior=False)
    np.testing.assert_allclose(res_2c.isotonic_rate[:2], [0.5, 0.5])
    assert res_2c.selected_dose == 1

    # 2d: symmetric tie around phi -> lower (safer) dose
    res_2d = select_iboin_mtd_native(d50, [10, 10, 0], [4, 6, 0], incorporate_prior=False)
    np.testing.assert_allclose(
        abs(res_2d.isotonic_rate[0] - 0.5), abs(res_2d.isotonic_rate[1] - 0.5)
    )
    assert res_2d.selected_dose == 1

    # 2e: pooled tie below phi -> highest tied dose in pool
    res_2e = select_iboin_mtd_native(d30, [3, 3, 3], [1, 0, 3], incorporate_prior=False)
    assert res_2e.isotonic_rate[0] == pytest.approx(res_2e.isotonic_rate[1])
    assert res_2e.isotonic_rate[0] < 0.3
    assert res_2e.selected_dose == 2

    # 2f: two equal doses below phi tied in distance with one dose above phi -> highest below phi
    res_2f = select_iboin_mtd_native(d50, [10, 10, 10], [4, 4, 6], incorporate_prior=False)
    np.testing.assert_allclose(
        abs(res_2f.isotonic_rate[0] - 0.5), abs(res_2f.isotonic_rate[2] - 0.5)
    )
    assert res_2f.selected_dose == 2


def test_native_select_mtd_robust_prior_invariance_and_bound_mtd():
    # Live V1.6.3.0: robust_prior does NOT alter Select MTD estimates, CIs, or selected dose.
    plain = IBOINDesign([0.06, 0.14, 0.25, 0.38, 0.50], [2, 2, 2, 2, 2], target=0.25)
    robust = IBOINDesign(
        [0.06, 0.14, 0.25, 0.38, 0.50], [2, 2, 2, 2, 2], target=0.25, robust_prior=True
    )
    assert robust.effective_prior_ess.tolist() == [2, 2, 2, 0, 0]
    n = [3, 3, 3, 6, 3]
    y = [0, 0, 1, 1, 2]
    r_plain = select_iboin_mtd_native(plain, n, y)
    r_robust = select_iboin_mtd_native(robust, n, y)
    np.testing.assert_allclose(r_plain.raw_rate, r_robust.raw_rate)
    np.testing.assert_allclose(r_plain.isotonic_rate, r_robust.isotonic_rate)
    np.testing.assert_allclose(r_plain.isotonic_interval, r_robust.isotonic_interval)
    assert r_plain.selected_dose == r_robust.selected_dose

    # boundMTD ON vs OFF:
    # At phi=0.25 (lambda_d=0.2984), n=[6, 6, 6], y=[2, 2, 3] with prior OFF:
    # p_hat = [0.336, 0.336, 0.500] > 0.2984, and no dose is safety-eliminated.
    d_bound = IBOINDesign([0.1, 0.25, 0.4], [0, 0, 0], target=0.25)
    unbounded = select_iboin_mtd_native(
        d_bound, [6, 6, 6], [2, 2, 3], incorporate_prior=False, bound_mtd=False
    )
    bounded = select_iboin_mtd_native(
        d_bound, [6, 6, 6], [2, 2, 3], incorporate_prior=False, bound_mtd=True
    )
    assert not unbounded.eliminated.any()
    assert unbounded.selected_dose == 1
    assert bounded.selected_dose is None
    assert bounded.reason == "no_boundary_eligible"

    # Partial boundMTD filtering: dose 2 exceeds lambda_d while dose 1 is <= lambda_d.
    partial_unbounded = select_iboin_mtd_native(
        d_bound, [6, 6, 0], [1, 2, 0], incorporate_prior=False, bound_mtd=False
    )
    partial_bounded = select_iboin_mtd_native(
        d_bound, [6, 6, 0], [1, 2, 0], incorporate_prior=False, bound_mtd=True
    )
    # 1.05/6.1 = 0.1721 (dist 0.0779) vs 2.05/6.1 = 0.3361 (dist 0.0861) -> dose 1 either way;
    # test n=[9, 6, 0], y=[1, 2, 0]: 1.05/9.1 = 0.1154 (dist 0.1346) vs 0.3361 (dist 0.0861)
    assert (
        select_iboin_mtd_native(
            d_bound, [9, 6, 0], [1, 2, 0], incorporate_prior=False, bound_mtd=False
        ).selected_dose
        == 2
    )
    assert (
        select_iboin_mtd_native(
            d_bound, [9, 6, 0], [1, 2, 0], incorporate_prior=False, bound_mtd=True
        ).selected_dose
        == 1
    )
    assert partial_unbounded.selected_dose == 1 and partial_bounded.selected_dose == 1
