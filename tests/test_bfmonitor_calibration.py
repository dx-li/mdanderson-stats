"""Tests for Morita (2008) ESS and iMOM shape calibration (Zhou et al., 2021)."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import gamma

from mdanderson_stats.bayes_factor_binary import bayes_factor_binary_design
from mdanderson_stats.bfmonitor_calibration import (
    IMOMMoritaESS,
    IMOMShapeCalibration,
    calibrate_imom_shape,
    imom_morita_ess,
    imom_prior_mean,
)
from mdanderson_stats.imom_prior import IMOMBinaryPrior

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bfmonitor-ess-reference.json"


def _load_reference() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_direct_ess_against_independent_r_reference() -> None:
    ref = _load_reference()
    assert len(ref["direct_ess"]) >= 12
    for row in ref["direct_ess"]:
        prior = IMOMBinaryPrior(row["null_rate"], row["mode"], row["shape"])
        result = imom_morita_ess(prior, reference_ess=row["reference_ess"])
        assert isinstance(result, IMOMMoritaESS)
        assert_allclose(result.prior_mean, row["prior_mean"], rtol=0, atol=1e-13)
        assert_allclose(imom_prior_mean(prior), row["prior_mean"], rtol=0, atol=1e-13)
        assert_allclose(result.prior_information, row["prior_information"], rtol=1e-11, atol=1e-9)
        assert_allclose(
            result.reference_information, row["reference_information"], rtol=1e-12, atol=1e-12
        )
        assert_allclose(
            result.fisher_information, row["fisher_information"], rtol=1e-12, atol=1e-12
        )
        assert_allclose(result.ess, row["ess"], rtol=1e-11, atol=1e-9)
        assert result.nearest_integer_ess == max(0, int(np.floor(row["ess"] + 0.5)))


def test_calibration_against_independent_r_reference() -> None:
    ref = _load_reference()
    assert len(ref["calibrations"]) >= 10
    for row in ref["calibrations"]:
        exact = calibrate_imom_shape(
            row["null_rate"],
            row["mode"],
            row["target_ess"],
            reference_ess=row["reference_ess"],
            rounding="none",
        )
        assert isinstance(exact, IMOMShapeCalibration)
        assert_allclose(exact.exact_shape, row["exact_shape"], rtol=0, atol=1e-11)
        assert exact.shape == exact.exact_shape
        assert exact.k == exact.shape
        assert_allclose(exact.nu, row["exact_nu"], rtol=0, atol=2e-11)
        assert_allclose(exact.tau, row["exact_tau"], rtol=0, atol=1e-13)
        assert_allclose(exact.prior_mean, row["exact_prior_mean"], rtol=0, atol=1e-13)
        assert_allclose(exact.ess, row["exact_ess"], rtol=1e-10, atol=1e-9)
        assert_allclose(exact.ess, row["target_ess"], rtol=1e-10, atol=1e-9)
        assert exact.prior == IMOMBinaryPrior(row["null_rate"], row["mode"], exact.shape)

        for policy, key in (("nearest_0.01", "rounded_0_01"), ("nearest_0.05", "rounded_0_05")):
            rounded = calibrate_imom_shape(
                row["null_rate"],
                row["mode"],
                row["target_ess"],
                reference_ess=row["reference_ess"],
                rounding=policy,
            )
            expected = row[key]
            assert rounded.shape == expected["shape"]
            assert_allclose(rounded.nu, expected["nu"], rtol=0, atol=1e-14)
            assert_allclose(rounded.tau, expected["tau"], rtol=0, atol=1e-13)
            assert_allclose(rounded.prior_mean, expected["prior_mean"], rtol=0, atol=1e-13)
            assert_allclose(rounded.ess, expected["ess"], rtol=1e-10, atol=1e-9)
            assert_allclose(rounded.exact_shape, row["exact_shape"], rtol=0, atol=1e-11)


def test_zhou_2021_table1_benchmarks_and_live_app_distinction() -> None:
    cal5 = calibrate_imom_shape(0.2, 0.4, 5.0, rounding="nearest_0.01")
    assert cal5.shape == 1.24
    assert cal5.k == 1.24
    assert_allclose(cal5.nu, 2.48, atol=1e-14, rtol=0)
    assert_allclose(cal5.tau, 0.0526, atol=5e-5, rtol=0)

    cal20 = calibrate_imom_shape(0.2, 0.4, 20.0, rounding="nearest_0.01")
    assert cal20.shape == 2.04
    assert_allclose(cal20.nu, 4.08, atol=1e-14, rtol=0)
    assert_allclose(cal20.tau, 0.0445, atol=5e-5, rtol=0)

    # Explicit 0.05 rounding produces k=1.25 (matching live app V2.0.1.0 display),
    # kept separate from Zhou et al. Table 1's 0.01 convention.
    cal5_05 = calibrate_imom_shape(0.2, 0.4, 5.0, rounding="nearest_0.05")
    assert cal5_05.shape == 1.25
    assert_allclose(cal5_05.nu, 2.5, atol=1e-14, rtol=0)
    assert_allclose(cal5_05.tau, 0.0524, atol=5e-5, rtol=0)

    with pytest.raises(FrozenInstanceError):
        cal5.shape = 2.0  # type: ignore[misc]


def test_zhou_2021_table2_operating_characteristics_from_calibrated_prior() -> None:
    cal20 = calibrate_imom_shape(0.2, 0.4, 20.0, rounding="nearest_0.01")
    # Zhou et al. (2021) Table 2 (10,000 simulated trials, N=50, gamma_e=3, gamma_f=9).
    published = [
        # (min_n, cohort, p02_sup, p02_fut, p02_n, p04_sup, p04_fut, p04_n)
        (10, 5, 0.10, 0.85, 21.0, 0.88, 0.09, 19.0),
        (10, 10, 0.07, 0.85, 25.0, 0.87, 0.07, 23.0),
        (20, 5, 0.08, 0.86, 28.0, 0.90, 0.05, 26.0),
        (20, 10, 0.05, 0.85, 31.0, 0.88, 0.04, 28.0),
    ]
    for min_n, cohort, p02_sup, p02_fut, p02_n, p04_sup, p04_fut, p04_n in published:
        design = bayes_factor_binary_design(
            50,
            null_rate=0.2,
            alternative_mode=0.4,
            imom_shape=cal20.shape,
            inferiority_cutoff=1.0 / 10.0,
            superiority_cutoff=3.0 / 4.0,
            min_subjects=min_n,
            cohort_size=cohort,
            strict_thresholds=False,
        )
        oc = design.operating_characteristics([0.2, 0.4])
        # Paper rounds probabilities to 2 decimals and mean N to integers (10k reps).
        assert abs(oc.superiority[0] - p02_sup) < 0.015
        assert abs(oc.inferiority[0] - p02_fut) < 0.015
        assert abs(oc.expected_sample_size[0] - p02_n) < 1.0
        assert abs(oc.superiority[1] - p04_sup) < 0.015
        assert abs(oc.inferiority[1] - p04_fut) < 0.015
        assert abs(oc.expected_sample_size[1] - p04_n) < 1.0


def test_nonmonotonic_small_k_dip_selects_increasing_branch() -> None:
    # At (p0=0.2, mode=0.3), Morita ESS dips negative around k=0.8 before increasing strictly.
    ess_low = imom_morita_ess(IMOMBinaryPrior(0.2, 0.3, 0.1)).ess
    ess_dip = imom_morita_ess(IMOMBinaryPrior(0.2, 0.3, 0.8)).ess
    assert ess_low > 1.5
    assert ess_dip < 0.0

    cal = calibrate_imom_shape(0.2, 0.3, 1.5)
    assert cal.shape > 1.0
    assert_allclose(cal.ess, 1.5, atol=1e-10, rtol=0)
    # Confirm positive local slope on the concentrating branch.
    ess_plus = imom_morita_ess(IMOMBinaryPrior(0.2, 0.3, cal.shape + 1e-3)).ess
    ess_minus = imom_morita_ess(IMOMBinaryPrior(0.2, 0.3, cal.shape - 1e-3)).ess
    assert ess_minus < cal.ess < ess_plus


@pytest.mark.parametrize(
    ("p0", "mode", "shape"),
    [
        (0.001, 0.004, 50.0),
        (0.001, 0.004, 100.0),
        (1e-6, 2e-6, 25.0),
        (0.5, 0.5001, 100.0),
        (0.8, 0.95, 100.0),
    ],
)
def test_extreme_domain_prior_mean_and_ess_no_warnings(
    p0: float, mode: float, shape: float
) -> None:
    prior = IMOMBinaryPrior(p0, mode, shape)
    res = imom_morita_ess(prior)
    assert p0 < res.prior_mean < 1.0
    assert np.isfinite(res.ess) and res.ess > 0.0
    _, c = prior._constants()
    if c < 1e-30:
        untruncated_mean = p0 + float(
            np.exp(0.5 * prior.log_tau) * gamma(1.0 - 1.0 / (2.0 * shape))
        )
        assert_allclose(res.prior_mean, untruncated_mean, rtol=1e-13, atol=0)


def test_calibration_and_ess_validation_errors() -> None:
    prior = IMOMBinaryPrior(0.2, 0.4, 1.24)
    with pytest.raises(ValueError, match="IMOMBinaryPrior"):
        imom_morita_ess("not a prior")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="IMOMBinaryPrior"):
        imom_prior_mean("not a prior")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reference_ess"):
        imom_morita_ess(prior, reference_ess=0.0)
    with pytest.raises(ValueError, match="reference_ess"):
        imom_morita_ess(prior, reference_ess=1.5)
    with pytest.raises(ValueError, match="null_rate"):
        calibrate_imom_shape(0.4, 0.2, 5.0)
    with pytest.raises(ValueError, match="target_ess"):
        calibrate_imom_shape(0.2, 0.4, 0.0)
    with pytest.raises(ValueError, match="target_ess"):
        calibrate_imom_shape(0.2, 0.4, float("nan"))
    with pytest.raises(ValueError, match="rounding"):
        calibrate_imom_shape(0.2, 0.4, 5.0, rounding="nearest_0.1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape_bounds"):
        calibrate_imom_shape(0.2, 0.4, 5.0, shape_bounds=(0.05, 10.0))
    with pytest.raises(ValueError, match="shape_bounds"):
        calibrate_imom_shape(0.2, 0.4, 5.0, shape_bounds=(2.0, 1.0))
    with pytest.raises(ValueError, match="xtol"):
        calibrate_imom_shape(0.2, 0.4, 5.0, xtol=0.0)
    # Unachievably low ESS for (0.2, 0.4) where minimum ESS on [0.1, 100] is ~2.25.
    with pytest.raises(ValueError, match="achievable Morita ESS range"):
        calibrate_imom_shape(0.2, 0.4, 1.0)
    # Unachievably high ESS above k=100.
    with pytest.raises(ValueError, match="achievable Morita ESS range"):
        calibrate_imom_shape(0.2, 0.4, 1e9)
