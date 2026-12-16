"""Numerical equivalence and RNG-invariance checks for performance optimizations."""

from __future__ import annotations

from math import comb, exp, log, pi, sqrt
from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad
from scipy.special import betainc, betaincc, gammaln

from mdanderson_stats._rounded_tte_likelihood import (
    _family_log_tails,
    _log_difference,
    rounded_tte_log_probabilities,
)
from mdanderson_stats.beta_binomial import BetaBinomialPosterior
from mdanderson_stats.beta_comparison import compare_beta_binomial, compare_beta_difference
from mdanderson_stats.bfmonitor_calibration import (
    _imom_ess_batch,
    calibrate_imom_shape,
    imom_morita_ess,
)
from mdanderson_stats.bmacrm import (
    _logistic_t_log_failure,
    _logistic_t_r_curv,
    _logistic_terms,
    fit_bmacrm,
)
from mdanderson_stats.bmacrm_calibration import calibrate_bmacrm_skeletons
from mdanderson_stats.bmacrm_decision import _nearest_dose
from mdanderson_stats.boin import BOINDesign
from mdanderson_stats.boin12 import BOIN12Design
from mdanderson_stats.boin_combination import BOINCombDesign
from mdanderson_stats.boin_combination_simulation import simulate_boin_combination
from mdanderson_stats.imom_prior import IMOMBinaryPrior
from mdanderson_stats.keyboard_combination import KeyboardCombDesign, _biviso, _pava
from mdanderson_stats.keyboard_combination_simulation import simulate_keyboard_combination
from mdanderson_stats.rbop2_binary import _kernel, _look_surface, _probability
from mdanderson_stats.rbop2_paired import (
    _convolve_paired_state,
    _multinomial_2d_pmf,
    calibrate_rbop2_paired,
    rbop2_dirichlet_prior,
    rbop2_paired_design,
    rbop2_paired_probabilities,
)
from mdanderson_stats.rbop2_parametric import calibrate_rbop2_binary_parametric
from mdanderson_stats.rounded_tte_bayesian_gof import rounded_tte_bayesian_gof
from mdanderson_stats.tite_boin import tite_boin_estimate
from mdanderson_stats.tite_boin12_calendar import (
    _run_tite_boin12_calendar_trial_impl,
    run_tite_boin12_calendar_trial,
)
from mdanderson_stats.tite_boin12_simulation import (
    simulate_tite_boin12,
    tite_boin12_gumbel_probabilities,
)
from mdanderson_stats.tite_boin_simulation import simulate_tite_boin
from mdanderson_stats.tte_family_bayesian_gof import _log_regularized_gamma_tail


def _naive_bmacrm_single_model(
    skeleton: np.ndarray,
    events: np.ndarray,
    subjects: np.ndarray,
    target: float,
    prior_sd: float,
) -> tuple[float, np.ndarray, np.ndarray, float, float]:
    """Independent scalar scipy.integrate.quad reference for one BMA-CRM model."""
    log_binom = float(
        np.sum(gammaln(subjects + 1) - gammaln(events + 1) - gammaln(subjects - events + 1))
    )
    log_neglog = np.log(-np.log(skeleton))
    norm_const = -log(prior_sd) - 0.5 * log(2.0 * pi)

    log_skel = np.log(skeleton)

    def logpost(alpha: float) -> float:
        ea = exp(alpha)
        ll = log_binom
        for ev, sub, ls in zip(events, subjects, log_skel, strict=True):
            lp = ea * float(ls)
            if ev > 0:
                ll += float(ev) * lp
            if sub > ev:
                if lp < -700.0:
                    ll += 0.0
                else:
                    ll += float(sub - ev) * log(-np.expm1(lp))
        return ll - 0.5 * (alpha / prior_sd) ** 2 + norm_const

    # Locate mode on a fine grid for shift stability.
    grid = np.linspace(-10.0, 10.0, 2001)
    shift = max(logpost(float(a)) for a in grid)

    def unnorm(alpha: float) -> float:
        if abs(alpha) > 60.0:
            return 0.0
        lp = logpost(alpha) - shift
        return 0.0 if lp < -745.0 else exp(lp)

    mass, _ = quad(unnorm, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13, limit=300)
    log_ev = shift + log(mass)
    mean_a, _ = quad(
        lambda a: a * unnorm(a), -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13, limit=300
    )
    mean_a /= mass
    var_a, _ = quad(
        lambda a: (a - mean_a) ** 2 * unnorm(a),
        -np.inf,
        np.inf,
        epsabs=1e-13,
        epsrel=1e-13,
        limit=300,
    )
    sd_a = sqrt(var_a / mass)
    means = np.empty(skeleton.size)
    overdose = np.empty(skeleton.size)
    thresholds = np.log(-np.log(target)) - log_neglog
    for j in range(skeleton.size):
        mj, _ = quad(
            lambda a, s=float(skeleton[j]): 0.0 if (w := unnorm(a)) == 0.0 else (s ** exp(a)) * w,
            -np.inf,
            np.inf,
            epsabs=1e-13,
            epsrel=1e-13,
            limit=300,
        )
        means[j] = mj / mass
        oj, _ = quad(unnorm, -np.inf, float(thresholds[j]), epsabs=1e-13, epsrel=1e-13, limit=300)
        overdose[j] = oj / mass
    return log_ev, means, overdose, mean_a, sd_a


def test_bmacrm_vectorized_gk21_matches_independent_quad_reference() -> None:
    skeletons = np.array(
        [
            [0.05, 0.15, 0.30, 0.45, 0.60],
            [0.10, 0.25, 0.40, 0.55, 0.70],
        ]
    )
    cases = [
        ([0, 1, 2, 1, 0], [3, 6, 9, 3, 0], 0.30, sqrt(2.0)),
        ([0, 0, 0, 0, 0], [3, 3, 3, 0, 0], 0.25, 1.0),
        ([3, 3, 0, 0, 0], [3, 3, 0, 0, 0], 0.20, 1.5),
    ]
    for ev, sub, target, sd in cases:
        ev_arr = np.asarray(ev, dtype=float)
        sub_arr = np.asarray(sub, dtype=float)
        res = fit_bmacrm(skeletons, ev_arr, sub_arr, target=target, prior_sd=sd)
        for k in range(skeletons.shape[0]):
            ref_le, ref_m, ref_od, ref_am, ref_asd = _naive_bmacrm_single_model(
                skeletons[k], ev_arr, sub_arr, target, sd
            )
            assert_allclose(res.model_log_evidence[k], ref_le, rtol=1e-11, atol=1e-12)
            assert_allclose(res.model_dose_mean[k], ref_m, rtol=1e-11, atol=1e-12)
            assert_allclose(res.model_overdose_probability[k], ref_od, rtol=1e-11, atol=1e-12)
            assert_allclose(res.alpha_mean[k], ref_am, rtol=1e-11, atol=1e-12)
            assert_allclose(res.alpha_sd[k], ref_asd, rtol=1e-11, atol=1e-12)


def test_bmacrm_logistic_helpers_and_nearest_dose_equivalence() -> None:
    log_t = np.array([-40.0, -15.0, -12.0, -5.0, -1.0, 0.0, 2.0, 3.8, 4.5, 600.0, 800.0])
    t_full, lf_full, r_full, curv_full = _logistic_terms(log_t)
    t_lf, lf = _logistic_t_log_failure(log_t)
    t_rc, r, curv = _logistic_t_r_curv(log_t)
    assert_array_equal(t_full, t_lf)
    assert_array_equal(t_full, t_rc)
    assert_array_equal(lf_full, lf)
    assert_array_equal(r_full, r)
    assert_array_equal(curv_full, curv)

    # Exact tie and roundoff tie handling in _nearest_dose.
    means = np.array([0.1, 0.2, 0.4, 0.5])
    eligible = np.arange(4)
    assert _nearest_dose(means, 0.3, eligible) == 1
    assert _nearest_dose(np.array([0.2, 0.4 - 1e-16]), 0.3, np.arange(2)) == 0


def test_bmacrm_calibration_rng_invariance() -> None:
    scens = np.array([[0.05, 0.15, 0.30, 0.45], [0.15, 0.30, 0.45, 0.60]])
    policies: tuple[Literal["jasa", "crm_suite"], ...] = ("jasa", "crm_suite")
    aggs: tuple[tuple[Literal["bma", "bms", "occam"], float | None], ...] = (
        ("bma", None),
        ("bms", None),
        ("occam", 0.25),
    )
    for policy in policies:
        for agg, thr in aggs:
            a = calibrate_bmacrm_skeletons(
                scens,
                target=0.3,
                n_skeletons=2,
                halfwidths=[0.04, 0.06, 0.08],
                top_n=2,
                conduct_policy=policy,
                aggregation=agg,
                occam_threshold=thr,
                cohorts=6,
                cohort_size=3,
                trials=20,
                rng=99,
            )
            b = calibrate_bmacrm_skeletons(
                scens,
                target=0.3,
                n_skeletons=2,
                halfwidths=[0.04, 0.06, 0.08],
                top_n=2,
                conduct_policy=policy,
                aggregation=agg,
                occam_threshold=thr,
                cohorts=6,
                cohort_size=3,
                trials=20,
                rng=99,
            )
            assert a.recommended_index == b.recommended_index
            assert_array_equal(a.recommended.scenario_pcs, b.recommended.scenario_pcs)
            assert_array_equal(a.recommended.scenario_early_stop, b.recommended.scenario_early_stop)


def test_beta_comparison_and_rbop2_surfaces_match_scalar_quad() -> None:
    a = np.array([0.5, 2.3, 15.0, 0.1, 40.0])
    b = np.array([0.5, 4.7, 5.0, 10.0, 20.0])
    c = np.array([1.5, 3.1, 12.0, 0.2, 35.0])
    d = np.array([2.5, 2.9, 8.0, 8.0, 25.0])

    # Margin = 0 against independent scipy.integrate.quad in x in (0, 1).
    res0 = compare_beta_binomial(
        BetaBinomialPosterior(a, b), BetaBinomialPosterior(c, d), absolute_tolerance=1e-11
    )
    for idx in range(a.size):
        aa, bb, cc, dd = float(a[idx]), float(b[idx]), float(c[idx]), float(d[idx])
        norm_cd = gammaln(cc + dd) - gammaln(cc) - gammaln(dd)
        ref, _ = quad(
            lambda x: (
                float(betainc(aa, bb, x)) * exp((cc - 1) * log(x) + (dd - 1) * log(1 - x) + norm_cd)
            ),
            0.0,
            1.0,
            epsabs=1e-13,
            epsrel=1e-13,
            limit=300,
        )
        assert_allclose(res0.treatment_greater[idx], ref, atol=1e-11, rtol=0.0)
        assert_allclose(res0.control_greater[idx], 1.0 - ref, atol=1e-11, rtol=0.0)

    # Nonzero margins (+0.15 and -0.15).
    for margin in (0.15, -0.15):
        res_m = compare_beta_difference(
            BetaBinomialPosterior(a[1:3], b[1:3]),
            BetaBinomialPosterior(c[1:3], d[1:3]),
            margin=margin,
            absolute_tolerance=1e-11,
        )
        for idx in range(2):
            aa, bb = float(a[idx + 1]), float(b[idx + 1])
            cc, dd = float(c[idx + 1]), float(d[idx + 1])
            norm_cd = gammaln(cc + dd) - gammaln(cc) - gammaln(dd)

            def integrand(x: float) -> float:
                y = x - margin
                if y <= 0.0:
                    return 0.0
                cdf = 1.0 if y >= 1.0 else float(betainc(aa, bb, y))
                return cdf * exp((cc - 1) * log(x) + (dd - 1) * log(1 - x) + norm_cd)

            pts = [p for p in (margin, 1.0 + margin) if 0.0 < p < 1.0]
            ref, _ = quad(
                integrand, 0.0, 1.0, points=pts or None, epsabs=1e-13, epsrel=1e-13, limit=300
            )
            assert_allclose(res_m.above_margin[idx], ref, atol=1e-11, rtol=0.0)

    # rBOP2 symmetric and asymmetric _look_surface vs cell-by-cell _probability.
    for endpoint in ("efficacy", "toxicity"):
        for prior, ne, nc, margin in (
            (np.array([[0.3, 0.7], [0.3, 0.7]]), 6, 6, 0.0),
            (np.array([[0.3, 0.7], [0.5, 0.5]]), 6, 5, 0.0),
            (np.array([[0.3, 0.7], [0.3, 0.7]]), 5, 5, 0.1),
        ):
            surf_p, _ = _look_surface(endpoint, prior, ne, nc, margin, 1e-10)
            for e_i in range(ne + 1):
                for c_i in range(nc + 1):
                    p_ref, _ = _probability(endpoint, prior, e_i, c_i, ne, nc, margin, 1e-10)
                    assert_allclose(surf_p[e_i, c_i], p_ref, atol=1e-13, rtol=0.0)


def test_rbop2_kernel_and_paired_4d_convolution_match_naive() -> None:
    for old, new, prob in ((0, 5, 0.3), (4, 10, 0.25), (3, 7, 0.0), (2, 6, 1.0)):
        fast_k = _kernel(old, new, prob)
        naive_k = np.zeros((new + 1, old + 1))
        dn = new - old
        for j in range(old + 1):
            for add in range(dn + 1):
                if prob == 0.0:
                    w = float(add == 0)
                elif prob == 1.0:
                    w = float(add == dn)
                else:
                    w = comb(dn, add) * (prob**add) * ((1.0 - prob) ** (dn - add))
                naive_k[j + add, j] = w
        assert_allclose(fast_k, naive_k, atol=1e-15, rtol=0.0)

    rng = np.random.default_rng(7)
    alive = rng.random((4, 4, 3, 3))
    alive /= alive.sum()
    pe = rbop2_paired_probabilities(0.35, 0.25, 0.12)
    pc = rbop2_paired_probabilities(0.20, 0.30, 0.08)
    pmf_e = _multinomial_2d_pmf(4, pe)
    pmf_c = _multinomial_2d_pmf(3, pc)
    fast_out = _convolve_paired_state(alive, pmf_e, pmf_c)

    # Naive 4D shift-and-add convolution.
    oe1, oe2, oc1, oc2 = alive.shape
    de1, de2 = pmf_e.shape
    dc1, dc2 = pmf_c.shape
    mid = np.zeros((oe1 + de1 - 1, oe2 + de2 - 1, oc1, oc2))
    for u in range(de1):
        for v in range(de2):
            mid[u : u + oe1, v : v + oe2, :, :] += pmf_e[u, v] * alive
    naive_out = np.zeros((oe1 + de1 - 1, oe2 + de2 - 1, oc1 + dc1 - 1, oc2 + dc2 - 1))
    for u in range(dc1):
        for v in range(dc2):
            naive_out[:, :, u : u + oc1, v : v + oc2] += pmf_c[u, v] * mid
    assert_allclose(fast_out, naive_out, atol=1e-14, rtol=0.0)

    # Calibration selected design matches independent operating_characteristics.
    cal = calibrate_rbop2_binary_parametric(
        [[10, 10], [20, 20]],
        calibration_prior=[[0.2, 0.8], [0.2, 0.8]],
        endpoint="efficacy",
        control_rate=0.2,
        alternative_experimental_rate=0.5,
        lam_grid=[0.7, 0.8, 0.9],
        gamma_grid=[0.5, 0.8],
        alpha=0.15,
    )
    assert cal.selected_design is not None
    oc = cal.selected_design.operating_characteristics([0.2, 0.5], [0.2, 0.2])
    bi = int(np.flatnonzero(cal.lam_grid == cal.selected_lam)[0])
    bj = int(np.flatnonzero(cal.gamma_grid == cal.selected_gamma)[0])
    assert_allclose(oc.overall_positive[0], cal.calibration_type_i_error[bi, bj], atol=1e-13)
    assert_allclose(oc.overall_positive[1], cal.calibration_power[bi, bj], atol=1e-13)

    # Paired MC calibration deterministic replay invariance.
    dprior = rbop2_dirichlet_prior(pc, pc)
    pcal_a = calibrate_rbop2_paired(
        [[8, 8], [16, 16]],
        calibration_prior=dprior,
        endpoint="efficacy_toxicity",
        control_probs=pc,
        alternative_experimental_probs=pe,
        lam_grid=[0.75, 0.85],
        gamma_grid=[0.6, 0.9],
        method="monte_carlo",
        repetitions=500,
        seed=101,
    )
    pcal_b = calibrate_rbop2_paired(
        [[8, 8], [16, 16]],
        calibration_prior=dprior,
        endpoint="efficacy_toxicity",
        control_probs=pc,
        alternative_experimental_probs=pe,
        lam_grid=[0.75, 0.85],
        gamma_grid=[0.6, 0.9],
        method="monte_carlo",
        repetitions=500,
        seed=101,
    )
    assert_array_equal(pcal_a.calibration_type_i_error, pcal_b.calibration_type_i_error)
    assert_array_equal(pcal_a.calibration_power, pcal_b.calibration_power)
    assert pcal_a.selected_lam == pcal_b.selected_lam
    assert pcal_a.selected_gamma == pcal_b.selected_gamma
    # Check exact paired OC matches design.
    pdes = rbop2_paired_design(
        [[4, 4], [8, 8]],
        prior=dprior,
        endpoint="efficacy_toxicity",
        lower_cutoffs=[0.3, 0.85],
        upper_cutoffs=[0.95, 0.85],
    )
    eoc = pdes.exact_operating_characteristics(pe, pc)
    assert_allclose(eoc.overall_positive + eoc.overall_negative, 1.0, atol=1e-13)


def test_biviso_fast_matches_numpy_reference() -> None:
    def naive_biviso(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        res = np.asarray(values, dtype=float).copy()
        w = np.asarray(weights, dtype=float)
        rc = np.zeros_like(res)
        cc = np.zeros_like(res)
        for _ in range(50_000):
            prev = res.copy()
            for i in range(res.shape[0]):
                before = res[i] - rc[i]
                ordered = _pava(before, w[i])
                rc[i] = ordered - before
                res[i] = ordered
            for j in range(res.shape[1]):
                before = res[:, j] - cc[:, j]
                ordered = _pava(before, w[:, j])
                cc[:, j] = ordered - before
                res[:, j] = ordered
            rv = float(np.max(res[:, :-1] - res[:, 1:]))
            cv = float(np.max(res[:-1, :] - res[1:, :]))
            if float(np.max(np.abs(res - prev))) <= 2e-12 and max(rv, cv) <= 2e-12:
                return res
        raise ArithmeticError("did not converge")

    rng = np.random.default_rng(123)
    for shape in ((2, 2), (3, 4), (4, 5)):
        for _ in range(5):
            vals = rng.random(shape)
            wts = rng.uniform(0.1, 20.0, size=shape)
            assert_allclose(_biviso(vals, wts), naive_biviso(vals, wts), atol=1e-13, rtol=0.0)


def test_boin_boundary_cache_and_combination_sim_bit_for_bit_rng_invariance() -> None:
    # Verify BOINDesign boundary cache across grow/shrink slices and from_boundaries.
    for design in (
        BOINDesign(target=0.25, stay_at_one_of_three=True, extra_safe=True),
        BOINDesign(target=0.30, deescalate_at_two_of_six=True),
        BOINDesign.from_boundaries(0.3, 0.23, 0.36, extra_safe=True),
    ):
        t10 = design.boundary_table(10)
        t60 = design.boundary_table(60)
        t15 = design.boundary_table(15)
        assert_array_equal(t10.escalate_max, t60.escalate_max[:10])
        assert_array_equal(t10.deescalate_min, t60.deescalate_min[:10])
        assert_array_equal(t10.eliminate_min, t60.eliminate_min[:10])
        assert_array_equal(t10.lowest_stop_min, t60.lowest_stop_min[:10])
        assert_array_equal(t15.eliminate_min, t60.eliminate_min[:15])
        assert not t15.escalate_max.flags.writeable
        # Direct uncached check on eliminate_min.
        for n_val in range(3, 21):
            ys = np.arange(n_val + 1)
            ov = betaincc(ys + 1, n_val - ys + 1, design.target)
            unsafe = np.flatnonzero(ov > design.elimination_probability)
            expected = int(unsafe[0]) if unsafe.size else n_val + 1
            assert int(t60.eliminate_min[n_val - 1]) == expected

    # Compare BOINCombDesign fast simulator vs uncached subclass slow path + RNG state.
    class _SlowBOINComb(BOINCombDesign):
        pass

    p_tox = np.array([[0.05, 0.15, 0.30], [0.15, 0.30, 0.50], [0.30, 0.50, 0.70]])
    for extra_safe in (False, True):
        for titration in (False, True):
            rng_fast = np.random.default_rng(2025)
            rng_slow = np.random.default_rng(2025)
            fast = simulate_boin_combination(
                BOINCombDesign(target=0.3, extra_safe=extra_safe, early_stop_patients=12),
                p_tox,
                cohorts=10,
                cohort_size=3,
                trials=80,
                titration=titration,
                rng=rng_fast,
            )
            slow = simulate_boin_combination(
                _SlowBOINComb(target=0.3, extra_safe=extra_safe, early_stop_patients=12),
                p_tox,
                cohorts=10,
                cohort_size=3,
                trials=80,
                titration=titration,
                rng=rng_slow,
            )
            assert_array_equal(fast.patients, slow.patients)
            assert_array_equal(fast.toxicities, slow.toxicities)
            assert_array_equal(fast.eliminated, slow.eliminated)
            assert_array_equal(fast.selected_dose, slow.selected_dose)
            assert fast.stop_reason == slow.stop_reason
            assert fast.titration_end_reason == slow.titration_end_reason
            assert rng_fast.random() == rng_slow.random()

    # Compare KeyboardCombDesign fast simulator vs subclass slow path across all 4 algorithms.
    class _SlowKBComb(KeyboardCombDesign):
        pass

    for algo in ("key1", "key2", "key3", "key4"):
        for extra_safe in (False, True):
            rng_fast = np.random.default_rng(3030)
            rng_slow = np.random.default_rng(3030)
            fast_k = simulate_keyboard_combination(
                KeyboardCombDesign(
                    target=0.3,
                    extra_safe=extra_safe,
                    movement_algorithm=algo,
                    early_stop_patients=12,
                ),
                p_tox,
                cohorts=10,
                cohort_size=3,
                trials=80,
                rng=rng_fast,
            )
            slow_k = simulate_keyboard_combination(
                _SlowKBComb(
                    target=0.3,
                    extra_safe=extra_safe,
                    movement_algorithm=algo,
                    early_stop_patients=12,
                ),
                p_tox,
                cohorts=10,
                cohort_size=3,
                trials=80,
                rng=rng_slow,
            )
            assert_array_equal(fast_k.patients, slow_k.patients)
            assert_array_equal(fast_k.toxicities, slow_k.toxicities)
            assert_array_equal(fast_k.eliminated, slow_k.eliminated)
            assert_array_equal(fast_k.selected_dose, slow_k.selected_dose)
            assert fast_k.stop_reason == slow_k.stop_reason
            assert rng_fast.random() == rng_slow.random()


def test_tite_boin_and_tite_boin12_fast_paths_match_reference_bit_for_bit() -> None:
    # Scalar fast path vs 1-element array path for tite_boin_estimate.
    for design in (
        BOINDesign(target=0.25, stay_at_one_of_three=True),
        BOINDesign(target=0.30, deescalate_at_two_of_six=True),
    ):
        for n_v, y_v, c_v, s_v in ((3, 1, 0, 0.0), (6, 2, 1, 0.4), (9, 2, 3, 1.75)):
            sc = tite_boin_estimate(design, n_v, y_v, c_v, s_v)
            ar = tite_boin_estimate(design, [n_v], [y_v], [c_v], [s_v])
            assert sc.posterior_mean.shape == ()
            assert_allclose(sc.posterior_mean, ar.posterior_mean[0], atol=1e-15)
            assert_allclose(sc.imputed_toxicities, ar.imputed_toxicities[0], atol=1e-15)
            assert_allclose(sc.estimated_rate, ar.estimated_rate[0], atol=1e-15)
            assert_allclose(sc.escalate_stft, ar.escalate_stft[0], atol=1e-15)
            assert_allclose(sc.deescalate_stft, ar.deescalate_stft[0], atol=1e-15)
            assert int(sc.move) == int(ar.move[0])

    # TITE-BOIN fast simulator vs subclass slow path + RNG state.
    class _SlowBOIN(BOINDesign):
        pass

    for extra_safe, trim, arr_mode in (
        (False, None, "fixed"),
        (True, [0.2, 0.3, 0.5], "exponential"),
    ):
        rng_fast = np.random.default_rng(4040)
        rng_slow = np.random.default_rng(4040)
        fast = simulate_tite_boin(
            BOINDesign(target=0.3, extra_safe=extra_safe, deescalate_at_two_of_six=True),
            [0.05, 0.15, 0.30, 0.45, 0.60],
            window=3.0,
            accrual_rate=2.0,
            cohorts=8,
            cohort_size=3,
            trials=80,
            arrival=arr_mode,
            trimester_probabilities=trim,
            rng=rng_fast,
        )
        slow = simulate_tite_boin(
            _SlowBOIN(target=0.3, extra_safe=extra_safe, deescalate_at_two_of_six=True),
            [0.05, 0.15, 0.30, 0.45, 0.60],
            window=3.0,
            accrual_rate=2.0,
            cohorts=8,
            cohort_size=3,
            trials=80,
            arrival=arr_mode,
            trimester_probabilities=trim,
            rng=rng_slow,
        )
        assert_array_equal(fast.patients, slow.patients)
        assert_array_equal(fast.toxicities, slow.toxicities)
        assert_array_equal(fast.selected_dose, slow.selected_dose)
        assert_allclose(fast.duration, slow.duration, atol=1e-14)
        assert_allclose(fast.suspension_time, slow.suspension_time, atol=1e-14)
        assert fast.stop_reason == slow.stop_reason
        assert rng_fast.random() == rng_slow.random()

    # TITE-BOIN12 record_steps=False fast path vs full calendar replay.
    b12 = BOIN12Design(toxicity_limit=0.25, efficacy_limit=0.2, utilities=(100, 60, 40, 0))
    rng = np.random.default_rng(5050)
    gaps = rng.exponential(0.5, size=24)
    tox_tape = np.where(rng.random((24, 4)) < 0.25, rng.random((24, 4)) * 3.0, np.inf)
    eff_tape = np.where(rng.random((24, 4)) < 0.45, rng.random((24, 4)) * 3.0, np.inf)
    for run_in in (False, True):
        full = run_tite_boin12_calendar_trial(
            b12,
            gaps,
            tox_tape,
            eff_tape,
            toxicity_window=3.0,
            efficacy_window=3.0,
            cohort_size=3,
            decision_lag=0.1,
            run_in_3plus3=run_in,
        )
        fast_12 = _run_tite_boin12_calendar_trial_impl(
            b12,
            gaps,
            tox_tape,
            eff_tape,
            toxicity_window=3.0,
            efficacy_window=3.0,
            cohort_size=3,
            decision_lag=0.1,
            run_in_3plus3=run_in,
            record_steps=False,
        )
        assert_array_equal(fast_12.patients, full.patients)
        assert_array_equal(fast_12.observed_toxicities, full.observed_toxicities)
        assert_array_equal(fast_12.observed_efficacies, full.observed_efficacies)
        assert fast_12.selected_obd == full.selected_obd
        assert fast_12.stop_reason == full.stop_reason
        assert fast_12.final_time == full.final_time
        assert fast_12.accrual_stop_time == full.accrual_stop_time
        assert len(fast_12.steps) == 0

    # TITE-BOIN12 simulation replay invariance.
    jprob = tite_boin12_gumbel_probabilities(
        [0.05, 0.15, 0.25, 0.40], [0.20, 0.40, 0.55, 0.60], association=0.0
    )
    sim1 = simulate_tite_boin12(
        b12, jprob, accrual_rate=2.0, toxicity_window=3.0, efficacy_window=3.0, trials=40, seed=77
    )
    sim2 = simulate_tite_boin12(
        b12,
        jprob,
        accrual_rate=2.0,
        toxicity_window=3.0,
        efficacy_window=3.0,
        trials=40,
        trial_seed_triplets=sim1.trial_seed_triplets,
    )
    assert_array_equal(sim1.patients_by_dose, sim2.patients_by_dose)
    assert_array_equal(sim1.selected_obd, sim2.selected_obd)
    assert_array_equal(sim1.final_duration, sim2.final_duration)


@pytest.mark.parametrize(
    ("family", "coords"),
    [
        ("exponential", [0.3]),
        ("weibull", [0.2, 0.1]),
        ("gamma", [0.4, -0.2]),
        ("inverse_gamma", [0.3, 0.2]),
        ("log_logistic", [0.5, -0.1]),
        ("lognormal", [0.1, -0.3]),
        ("log_odds_rate", [0.2, 0.0, 0.4]),
    ],
)
def test_rounded_tte_vectorized_matches_scalar_reference(family: str, coords: list[float]) -> None:
    lower = np.array([-np.inf, -2.5, -1.0, -0.2, 0.0, 0.5, 1.5, 3.0])
    upper = np.array([-2.5, -1.5, -0.5, 0.0, 0.3, 1.0, 2.0, 4.0])
    mass, lo_cdf, hi_cdf = rounded_tte_log_probabilities(lower, upper, coords, family)

    # Verify against scalar element-by-element _log_difference selecting the wider tail gap.
    params = np.asarray(coords, dtype=np.float64)
    lo_c, lo_s = _family_log_tails(lower, params, family, work_counter=None, work_limit=0)
    hi_c, hi_s = _family_log_tails(upper, params, family, work_counter=None, work_limit=0)
    for idx in range(lower.size):
        m_one, lc_one, hc_one = rounded_tte_log_probabilities(
            lower[idx : idx + 1], upper[idx : idx + 1], coords, family
        )
        assert_allclose(mass[idx], m_one[0], atol=1e-15, rtol=0.0)
        assert_allclose(lo_cdf[idx], lc_one[0], atol=1e-15, rtol=0.0)
        assert_allclose(hi_cdf[idx], hc_one[0], atol=1e-15, rtol=0.0)
        dc = _log_difference(float(hi_c[idx]), float(lo_c[idx])) if hi_c[idx] > lo_c[idx] else None
        ds = _log_difference(float(lo_s[idx]), float(hi_s[idx])) if lo_s[idx] > hi_s[idx] else None
        ref_m: float | None
        if dc is not None and ds is not None:
            ref_m = dc if (hi_c[idx] - lo_c[idx]) >= (lo_s[idx] - hi_s[idx]) else ds
        else:
            ref_m = dc if dc is not None else ds
        assert ref_m is not None
        assert_allclose(mass[idx], ref_m, atol=1e-14, rtol=0.0)


def test_gamma_tail_vectorized_edge_cases_and_rounded_tte_rng_invariance() -> None:
    log_x = np.array([-np.inf, -900.0, -50.0, -5.0, 0.0, 3.0, 6.0, 800.0])
    for shape in (0.3, 1.5, 25.0):
        for lower in (True, False):
            vec = _log_regularized_gamma_tail(shape, log_x, lower=lower)
            for i in range(log_x.size):
                single = _log_regularized_gamma_tail(shape, log_x[i : i + 1], lower=lower)
                assert_allclose(vec[i], single[0], atol=1e-14, rtol=0.0)

    rng = np.random.default_rng(12)
    t_data = rng.exponential(8.0, size=25)
    lo_t = np.maximum(0.0, np.floor(t_data))
    hi_t = lo_t + 1.0
    fit1 = rounded_tte_bayesian_gof(
        lo_t,
        hi_t,
        family="gamma",
        prior_mean=[0.0, 2.0],
        prior_covariance=np.eye(2),
        rng=np.random.default_rng(77),
        draws=40,
        warmup=20,
        chains=2,
    )
    fit2 = rounded_tte_bayesian_gof(
        lo_t,
        hi_t,
        family="gamma",
        prior_mean=[0.0, 2.0],
        prior_covariance=np.eye(2),
        rng=np.random.default_rng(77),
        draws=40,
        warmup=20,
        chains=2,
    )
    assert_array_equal(fit1.parameters, fit2.parameters)
    assert_array_equal(fit1.log_likelihood, fit2.log_likelihood)
    assert fit1.diagnostic is not None and fit2.diagnostic is not None
    assert_array_equal(fit1.diagnostic.statistic, fit2.diagnostic.statistic)


def test_imom_ess_batch_matches_scalar_imom_morita_ess() -> None:
    ks = np.geomspace(0.1, 100.0, 48)
    for p0, m in ((0.2, 0.4), (0.05, 0.25), (0.5, 0.85), (0.1, 0.9)):
        batch = _imom_ess_batch(p0, m, ks, 1e-4)
        scalar_vals = np.array(
            [imom_morita_ess(IMOMBinaryPrior(p0, m, float(k)), reference_ess=1e-4).ess for k in ks]
        )
        assert_allclose(batch, scalar_vals, rtol=1e-12, atol=1e-12)

    # Verify Zhou et al. (2021) Table 1 benchmarks remain exact.
    cal5 = calibrate_imom_shape(0.2, 0.4, 5.0, rounding="nearest_0.01")
    cal20 = calibrate_imom_shape(0.2, 0.4, 20.0, rounding="nearest_0.01")
    assert cal5.k == 1.24
    assert cal20.k == 2.04
