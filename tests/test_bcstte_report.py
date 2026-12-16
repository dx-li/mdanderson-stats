"""Tests for the BCSTTE 7-family comparison orchestrator and 3-table reports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.bcstte_report import (
    BCSTTE_FAMILIES,
    BCSTTEReport,
    CompleteFamilyPrior,
    ExponentialPrior,
    GaussianLogPrior,
    LognormalNIGPrior,
    bcstte_integer_rounding_intervals,
    compare_bcstte_complete,
    compare_bcstte_rounded,
    load_bcstte_report,
    parse_bcstte_data,
)


def _complete_priors() -> dict[str, CompleteFamilyPrior]:
    cov2 = np.diag([1.0, 1.5])
    cov3 = np.diag([1.0, 1.5, 1.0])
    return {
        "exponential": ExponentialPrior(prior_shape=1.0, prior_rate=2.0),
        "gamma": GaussianLogPrior(np.array([0.0, 1.0]), cov2),
        "inverse_gamma": GaussianLogPrior(np.array([0.5, 1.5]), cov2),
        "weibull": GaussianLogPrior(np.array([0.0, 1.0]), cov2),
        "lognormal": LognormalNIGPrior(
            prior_location=1.0,
            prior_location_precision=0.5,
            prior_variance_shape=2.0,
            prior_variance_scale=1.0,
        ),
        "log_logistic": GaussianLogPrior(np.array([0.3, 1.0]), cov2),
        "log_odds_rate": GaussianLogPrior(np.array([0.3, 1.0, 0.0]), cov3),
    }


def _rounded_priors() -> dict[str, GaussianLogPrior]:
    cov1 = np.array([[1.5]])
    cov2 = np.diag([1.0, 1.5])
    cov3 = np.diag([1.0, 1.5, 1.0])
    return {
        "exponential": GaussianLogPrior(np.array([1.0]), cov1),
        "gamma": GaussianLogPrior(np.array([0.0, 1.0]), cov2),
        "inverse_gamma": GaussianLogPrior(np.array([0.5, 1.5]), cov2),
        "weibull": GaussianLogPrior(np.array([0.0, 1.0]), cov2),
        "lognormal": GaussianLogPrior(np.array([1.0, 0.0]), cov2),
        "log_logistic": GaussianLogPrior(np.array([0.3, 1.0]), cov2),
        "log_odds_rate": GaussianLogPrior(np.array([0.3, 1.0, 0.0]), cov3),
    }


def test_complete_seven_family_comparison_sorted_and_reproducible() -> None:
    """All 7 families run on complete data, sort ascending by mean BCS, and replay identically."""
    rng = np.random.default_rng(66)
    times = rng.weibull(2.0, size=35) * 4.0
    priors = _complete_priors()

    report_a = compare_bcstte_complete(
        times,
        priors=priors,
        draws=24,
        warmup=24,
        chains=2,
        bins=4,
        seed=12345,
        comments=("Synthetic Weibull(2, 4) sample",),
    )
    report_b = compare_bcstte_complete(
        times,
        priors=priors,
        draws=24,
        warmup=24,
        chains=2,
        bins=4,
        seed=12345,
        comments=("Synthetic Weibull(2, 4) sample",),
    )

    assert report_a == report_b
    assert report_a.mode == "complete"
    assert report_a.n_observations == 35
    assert report_a.bins == 4
    assert report_a.degrees_of_freedom == 3
    assert len(report_a.families) == 7
    assert {f.family for f in report_a.families} == set(BCSTTE_FAMILIES)

    # Sorted ascending by mean Bayesian chi-square statistic.
    stats = [f.mean_statistic for f in report_a.families]
    assert stats == sorted(stats)

    by_family = {f.family: f for f in report_a.families}
    for fam in report_a.families:
        assert fam.posterior_draws == 48
        assert 0.0 < fam.rychlik_minimum_diagnostic <= fam.rychlik_search_adjusted_bound <= 1.0
        for p in fam.parameter_summaries:
            assert p.lower <= p.median <= p.upper
            assert p.sd >= 0.0

    # Check guide Section 4 parameter counts and names.
    assert len(by_family["exponential"].parameter_summaries) == 1
    assert "beta" in by_family["exponential"].parameter_summaries[0].name
    assert [p.name for p in by_family["log_logistic"].parameter_summaries] == [
        "k (shape)",
        "theta (-k*log(scale))",
    ]
    assert [p.name for p in by_family["log_odds_rate"].parameter_summaries] == [
        "phi (shape)",
        "lambda (scale)",
        "c (odds-rate)",
    ]


def test_rounded_seven_family_comparison() -> None:
    """All 7 families run on integer-rounded intervals with explicit Gaussian log priors."""
    rng = np.random.default_rng(77)
    rounded = np.maximum(1, np.rint(rng.gamma(2.5, 2.0, size=30)))
    lower, upper = bcstte_integer_rounding_intervals(rounded)
    assert not lower.flags.writeable
    assert not upper.flags.writeable
    np.testing.assert_allclose(upper - lower, 1.0)

    report = compare_bcstte_rounded(
        lower,
        upper,
        priors=_rounded_priors(),
        draws=20,
        warmup=20,
        chains=2,
        bins=4,
        seed=99,
    )
    assert report.mode == "rounded"
    assert len(report.families) == 7
    stats = [f.mean_statistic for f in report.families]
    assert stats == sorted(stats)
    for fam in report.families:
        assert fam.posterior_draws == 40
        assert 0.0 < fam.rychlik_minimum_diagnostic <= fam.rychlik_search_adjusted_bound <= 1.0


def test_censored_observations_explicitly_rejected() -> None:
    """Unverified censored diagnostics are rejected for both complete and rounded modes."""
    text = "# Example cohort\n# All times in months\n1.5 1\n2.3 0\n4.1 1\n5.0 1\n"
    parsed_event = parse_bcstte_data(text, censor_indicator=False)
    assert parsed_event.comments == ("Example cohort", "All times in months")
    assert parsed_event.event.tolist() == [True, False, True, True]
    assert not parsed_event.times.flags.writeable

    parsed_censor = parse_bcstte_data(text, censor_indicator=True)
    assert parsed_censor.event.tolist() == [False, True, False, False]

    with pytest.raises(ValueError, match="right-censored observations are rejected"):
        compare_bcstte_complete(
            parsed_event.times,
            priors=_complete_priors(),
            event=parsed_event.event,
            draws=16,
            warmup=16,
            chains=2,
        )

    lower, upper = bcstte_integer_rounding_intervals([2, 3, 4, 5])
    with pytest.raises(ValueError, match="right-censored observations are rejected"):
        compare_bcstte_rounded(
            lower,
            upper,
            priors=_rounded_priors(),
            event=[True, False, True, True],
            draws=16,
            warmup=16,
            chains=2,
        )


def test_missing_or_mismatched_priors_rejected() -> None:
    """Caller must supply explicit priors matching each requested family."""
    times = [1.0, 2.0, 3.0, 4.0, 5.0]
    priors = _complete_priors()
    del priors["weibull"]
    with pytest.raises(ValueError, match="missing explicit prior"):
        compare_bcstte_complete(times, priors=priors, draws=16, warmup=16, chains=2)

    wrong_dim = _rounded_priors()
    wrong_dim["log_odds_rate"] = GaussianLogPrior(np.array([0.0, 1.0]), np.eye(2))
    lo, hi = bcstte_integer_rounding_intervals([1, 2, 3, 4, 5])
    with pytest.raises(TypeError, match="3-D GaussianLogPrior"):
        compare_bcstte_rounded(lo, hi, priors=wrong_dim, draws=16, warmup=16, chains=2)


def test_report_json_roundtrip_and_three_table_html(tmp_path: Path) -> None:
    """Saved JSON round-trips cleanly and HTML renders all three BCSTTE tables safely."""
    times = [0.8, 1.4, 2.1, 2.7, 3.5, 4.2, 5.8, 6.9, 8.1, 10.4]
    report = compare_bcstte_complete(
        times,
        priors=_complete_priors(),
        families=("exponential", "weibull", "lognormal"),
        draws=16,
        warmup=16,
        chains=2,
        bins=3,
        seed=5,
        comments=("Source <comment> #1",),
        title="BCSTTE <Complete> Comparison",
    )

    json_path = report.save_json(tmp_path / "bcstte.json")
    loaded = load_bcstte_report(json_path)
    assert loaded == report

    html_path = report.save_html(tmp_path / "bcstte.html")
    html = html_path.read_text(encoding="utf-8")
    assert "BCSTTE &lt;Complete&gt; Comparison" in html
    assert "Source &lt;comment&gt; #1" in html
    assert "Table 1: Echoed Inputs and Settings" in html
    assert "Table 2: Bayesian Chi-Square Goodness-of-Fit" in html
    assert "Table 3: Posterior Parameter Summaries" in html
    assert "Rychlik" in html

    bad = json.loads(json_path.read_text(encoding="utf-8"))
    bad["unexpected"] = True
    with pytest.raises(ValueError, match="missing or unexpected"):
        BCSTTEReport.from_dict(bad)

    dup = tmp_path / "dup.json"
    dup.write_text('{"format": "a", "format": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_bcstte_report(dup)
