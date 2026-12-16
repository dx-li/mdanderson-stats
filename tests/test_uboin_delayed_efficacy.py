import numpy as np
import pytest

from mdanderson_stats.uboin_conduct import UBOINDesign
from mdanderson_stats.uboin_imputation import (
    fit_uboin_delayed_efficacy_model,
    uboin_immune_admissibility,
    uboin_stage2_multiple_imputation,
)


def test_immune_admissibility_matches_base_r_student_t_exact():
    # Reference values from tools/reference_uboin_delayed_efficacy.R (Part 1).
    doses = [1, 1, 1, 1, 2, 2, 2, 3, 3, 4]
    yi = [1.0, 1.4, 1.2, 0.8, 3.0, 3.5, 4.0, 2.0, 2.0, 5.0]
    result = uboin_immune_admissibility(doses, yi, n_doses=5, lower_mean=2.0, cutoff=0.90)

    assert not result.n.flags.writeable
    assert not result.insufficient_activity_probability.flags.writeable
    assert not result.admissible.flags.writeable

    np.testing.assert_array_equal(result.n, [4, 3, 2, 1, 0])
    assert result.sample_mean[0] == pytest.approx(1.1)
    assert result.sample_sd[0] == pytest.approx(0.2581988897471611, rel=1e-12)
    assert result.insufficient_activity_probability[0] == pytest.approx(
        0.99697157560204586, rel=1e-12, abs=1e-14
    )
    assert result.insufficient_activity_probability[1] == pytest.approx(
        0.017549359322992328, rel=1e-12, abs=1e-14
    )
    assert result.insufficient_activity_probability[2] == 0.0
    assert np.isnan(result.insufficient_activity_probability[3])
    assert np.isnan(result.insufficient_activity_probability[4])
    np.testing.assert_array_equal(result.admissible, [False, True, True, True, True])

    # Degenerate zero-variance sample strictly below lower_mean -> probability 1.0 -> inadmissible.
    low_const = uboin_immune_admissibility([1, 1], [1.5, 1.5], n_doses=1, lower_mean=2.0)
    assert low_const.insufficient_activity_probability[0] == 1.0
    assert not low_const.admissible[0]


def test_scaled_logistic_delayed_efficacy_fit_matches_r_3d_quadrature_within_mcse():
    # Reference posterior means from tools/reference_uboin_delayed_efficacy.R (Part 2).
    obs_yi = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    obs_ye = [0, 0, 0, 1, 0, 1, 1, 1]
    pend_yi = [2.5, 6.5]
    fit = fit_uboin_delayed_efficacy_model(
        obs_yi,
        obs_ye,
        pending_immune=pend_yi,
        imputations=200,
        chains=4,
        warmup=800,
        draws=2000,
        rng=np.random.default_rng(142),
    )
    assert fit.standardization_mean == pytest.approx(4.5)
    assert fit.standardization_scale == pytest.approx(4.8989794855663558, rel=1e-12)
    assert not fit.beta0_draws.flags.writeable
    assert fit.predictive_probabilities is not None
    assert not fit.predictive_probabilities.flags.writeable
    assert fit.predictive_probabilities.shape == (200, 2)
    assert np.all(fit.diagnostics.split_rhat < 1.05)

    r_means = np.array([0.420907674644, 1.453270600245, 0.738500664732])
    z_scores = np.abs(fit.diagnostics.mean - r_means) / fit.diagnostics.batch_mean_mcse
    assert np.all(z_scores < 3.5)

    pred_mean = fit.predictive_probabilities.mean(axis=0)
    assert pred_mean[0] == pytest.approx(0.329330459163, abs=0.025)
    assert pred_mean[1] == pytest.approx(0.510883411682, abs=0.025)
    assert pred_mean[1] > pred_mean[0]


def test_delayed_efficacy_fit_feeds_stage2_multiple_imputation_end_to_end():
    fit = fit_uboin_delayed_efficacy_model(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [0, 0, 0, 1, 1, 1],
        pending_immune=[2.0, 5.5],
        imputations=20,
        chains=2,
        warmup=300,
        draws=400,
        rng=np.random.default_rng(2026),
    )
    assert fit.predictive_probabilities is not None
    design = UBOINDesign(
        prior=[[0.25, 0.25], [0.25, 0.25]],
        utilities=[[30, 0], [100, 50]],
        candidate_scope="tried",
        s1=6,
        s2=18,
        max_patients=36,
    )
    observed = np.array(
        [
            [[3, 0], [1, 0]],
            [[0, 0], [2, 0]],
        ]
    )
    decision = uboin_stage2_multiple_imputation(
        design,
        observed,
        pending_dose=[1, 2],
        pending_toxicity=[1, 1],
        efficacy_probabilities=fit.predictive_probabilities,
        current_dose=2,
        rng=np.random.default_rng(2027),
    )
    assert decision.stage == 2
    assert decision.mean_utility.shape == (2,)
    assert np.all(np.isfinite(decision.mean_utility))


def test_delayed_efficacy_and_immune_validation():
    with pytest.raises(ValueError, match="constant"):
        fit_uboin_delayed_efficacy_model([2.0, 2.0, 2.0], [0, 1, 0], rng=np.random.default_rng(1))
    with pytest.raises(ValueError, match="binary"):
        fit_uboin_delayed_efficacy_model([1.0, 2.0], [0, 2], rng=np.random.default_rng(1))
    with pytest.raises(ValueError, match="max_work"):
        fit_uboin_delayed_efficacy_model(
            [1.0, 2.0],
            [0, 1],
            chains=2,
            warmup=100,
            draws=100,
            max_work=10,
            rng=np.random.default_rng(1),
        )
    with pytest.raises(ValueError, match="cutoff"):
        uboin_immune_admissibility([1, 1], [1.0, 2.0], n_doses=1, lower_mean=1.0, cutoff=1.0)
