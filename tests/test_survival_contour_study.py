"""Tests for unified multi-family SurvivalContourStudy and marginal histogram plots."""

from __future__ import annotations

import builtins
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.fine_gray_contour import FineGrayContour, fine_gray_contour
from mdanderson_stats.interval_competing_risk_contour import IntervalCompetingRiskContour
from mdanderson_stats.interval_survival_contour import IntervalSurvivalContour
from mdanderson_stats.parametric_survival_contour import (
    ParametricSurvivalContour,
    parametric_survival_contour,
)
from mdanderson_stats.random_survival_forest_contour import RandomSurvivalForestContour
from mdanderson_stats.survival_contour import (
    SurvivalCoxContour,
    SurvivalStratifiedCoxContour,
    plot_survival_contour_2d,
    plot_survival_contour_3d,
    survival_cox_contour,
)
from mdanderson_stats.survival_contour_study import (
    StratifiedIntervalSurvivalContour,
    SurvivalContourStudy,
    encode_survival_covariates,
    plot_survival_contour_study_2d,
)


def _right_censored_data() -> tuple[np.ndarray, np.ndarray, dict[str, list[object]]]:
    rng = np.random.default_rng(166)
    n = 48
    age = np.linspace(35.0, 75.0, n) + rng.normal(0.0, 1.5, n)
    # 30 "B", 18 "A" -> modal level is "B" (non-reference since "A" < "B")
    arm = ["A" if i % 3 == 0 else "B" for i in range(n)]
    # 20 "stage1", 20 "stage2", 8 "stage3" -> tie between stage1 & stage2 -> sorted modal "stage1"
    stage = ["stage1"] * 20 + ["stage2"] * 20 + ["stage3"] * 8
    linpred = 0.04 * (age - 55.0) + np.array([0.4 if a == "B" else 0.0 for a in arm])
    time = np.round(rng.exponential(scale=np.exp(-linpred) * 10.0) + 0.5, 4)
    event = (rng.uniform(size=n) < 0.8).astype(int)
    event[:4] = 1
    covariates: dict[str, list[object]] = {
        "age": age.tolist(),
        "arm": arm,
        "stage": stage,
    }
    return time, event, covariates


def test_encode_survival_covariates_modal_defaults_and_overrides() -> None:
    _, _, covs = _right_censored_data()
    enc = encode_survival_covariates(covs, "age")
    assert enc.continuous_covariate == "age"
    assert enc.continuous_column == 0
    assert enc.column_names == ("age", "arm[B]", "stage[stage2]", "stage[stage3]")
    assert enc.categorical_levels["arm"] == ("A", "B")
    assert enc.categorical_levels["stage"] == ("stage1", "stage2", "stage3")
    # Modal level for arm is "B" (indicator=1); tied stage1/stage2 breaks to sorted "stage1" (0, 0)
    assert enc.modal_levels["arm"] == "B"
    assert enc.modal_levels["stage"] == "stage1"
    np.testing.assert_allclose(enc.profile, [enc.continuous_means["age"], 1.0, 0.0, 0.0])
    assert enc.design.flags.writeable is False
    assert enc.profile.flags.writeable is False

    # Override adjustment explicitly
    enc_override = encode_survival_covariates(
        covs, "age", adjustment={"arm": "A", "stage": "stage3"}
    )
    np.testing.assert_allclose(enc_override.profile, [enc.continuous_means["age"], 0.0, 0.0, 1.0])

    # Validation errors
    with pytest.raises(ValueError, match="must be one of"):
        encode_survival_covariates(covs, "age", adjustment={"arm": "C"})
    with pytest.raises(ValueError, match="at least two distinct"):
        encode_survival_covariates({"x": [1.0, 2.0, 3.0], "c": ["a", "a", "a"]}, "x")
    with pytest.raises(ValueError, match="unknown covariate"):
        encode_survival_covariates(covs, "age", adjustment={"missing": 1.0})


def test_right_censored_families_cox_stratified_aft_gengamma_spline_rsf_fine_gray(
    tmp_path: Path,
) -> None:
    time, event, covs = _right_censored_data()
    strata = ["early" if i % 2 == 0 else "late" for i in range(time.size)]

    # 1. Cox matches direct survival_cox_contour with encoded matrix & modal profile
    cox_study = SurvivalContourStudy(
        family="cox",
        title="Cox <Study>",
        covariates=covs,
        continuous_covariate="age",
        time=time,
        event=event,
        n_grid=10,
    )
    cox_res = cox_study.run()
    assert isinstance(cox_res.contour, SurvivalCoxContour)
    assert cox_res.quantity == "survival"
    direct_cox = survival_cox_contour(
        time,
        event,
        cox_res.encoding.design,
        cox_res.encoding.continuous_column,
        profile=cox_res.encoding.profile,
        n_grid=10,
    )
    np.testing.assert_allclose(cox_res.contour.survival, direct_cox.survival)

    # JSON roundtrip and HTML report
    json_path = tmp_path / "cox.json"
    cox_study.write_json(json_path)
    restored = SurvivalContourStudy.read_json(json_path)
    np.testing.assert_allclose(restored.run().contour.survival, cox_res.contour.survival)  # type: ignore[union-attr]
    html = cox_res.to_html()
    assert "Cox &lt;Study&gt;" in html
    assert "mode=B" in html

    # 2. Stratified Cox
    scox_res = SurvivalContourStudy(
        family="stratified_cox",
        covariates={"age": covs["age"], "arm": covs["arm"]},
        continuous_covariate="age",
        time=time,
        event=event,
        strata=strata,
        n_grid=8,
    ).run()
    assert isinstance(scox_res.contour, SurvivalStratifiedCoxContour)
    assert scox_res.contour.stratum_labels == ("early", "late")
    assert "Strata" in scox_res.to_html()

    # 3. Fine-Gray (use % 4 so both arms have cause-1 and cause-2 events)
    status = np.where(event == 0, 0, np.where(np.arange(time.size) % 4 == 0, 2, 1))
    fg_study = SurvivalContourStudy(
        family="fine_gray",
        covariates={"age": covs["age"], "arm": covs["arm"]},
        continuous_covariate="age",
        time=time,
        status=status,
        n_grid=8,
    )
    fg_res = fg_study.run()
    assert isinstance(fg_res.contour, FineGrayContour)
    assert fg_res.quantity == "cumulative_incidence"
    direct_fg = fine_gray_contour(
        time,
        status,
        fg_res.encoding.design,
        fg_res.encoding.continuous_column,
        profile=fg_res.encoding.profile,
        n_grid=8,
    )
    np.testing.assert_allclose(fg_res.contour.cumulative_incidence, direct_fg.cumulative_incidence)

    # 4. Parametric AFT (Weibull)
    aft_res = SurvivalContourStudy(
        family="aft",
        distribution="weibull",
        covariates={"age": covs["age"], "arm": covs["arm"]},
        continuous_covariate="age",
        time=time,
        event=event,
        n_grid=8,
    ).run()
    assert isinstance(aft_res.contour, ParametricSurvivalContour)
    direct_aft = parametric_survival_contour(
        time,
        event,
        aft_res.encoding.design,
        aft_res.encoding.continuous_column,
        distribution="weibull",
        profile=aft_res.encoding.profile,
        n_grid=8,
    )
    np.testing.assert_allclose(aft_res.contour.survival, direct_aft.survival)

    # 5. Generalized gamma
    gg_res = SurvivalContourStudy(
        family="generalized_gamma",
        distribution="gengamma",
        covariates={"age": covs["age"]},
        continuous_covariate="age",
        time=time,
        event=event,
        n_grid=8,
    ).run()
    assert isinstance(gg_res.contour, ParametricSurvivalContour)
    assert gg_res.contour.survival.shape[0] == 8

    # 6. Royston-Parmar spline
    sp_res = SurvivalContourStudy(
        family="spline",
        distribution="spline_hazard",
        covariates={"age": covs["age"], "arm": covs["arm"]},
        continuous_covariate="age",
        time=time,
        event=event,
        n_grid=8,
        family_options={"spline_k": 2},
    ).run()
    assert isinstance(sp_res.contour, ParametricSurvivalContour)
    assert sp_res.contour.survival.shape[0] == 8

    # 7. Random survival forest
    rsf_res = SurvivalContourStudy(
        family="rsf",
        covariates={"age": covs["age"], "arm": covs["arm"]},
        continuous_covariate="age",
        time=time,
        event=event,
        n_grid=8,
        family_options={"n_trees": 20, "nodesize": 6, "random_state": 166},
    ).run()
    assert isinstance(rsf_res.contour, RandomSurvivalForestContour)
    assert rsf_res.contour.survival.shape[0] == 8


def test_interval_censored_families_and_inf_json_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(167)
    n = 36
    x_cont = np.linspace(-1.5, 1.5, n)
    grp = ["ctrl" if i % 2 == 0 else "trt" for i in range(n)]
    true_t = rng.exponential(scale=np.exp(-0.4 * x_cont) * 4.0)
    # Create mixed interval-censored and right-censored (+inf) observations
    lower = np.floor(true_t)
    upper = np.where(true_t > 6.0, np.inf, lower + 1.5)
    lower = np.where(np.isposinf(upper), 6.0, lower)
    covs: dict[str, list[object]] = {"biomarker": x_cont.tolist(), "group": grp}

    # 8. Interval-PH with +inf upper bounds serialized safely to JSON
    iph_study = SurvivalContourStudy(
        family="interval_ph",
        covariates=covs,
        continuous_covariate="biomarker",
        lower=lower,
        upper=upper,
        n_grid=6,
    )
    iph_res = iph_study.run()
    assert isinstance(iph_res.contour, IntervalSurvivalContour)
    assert iph_res.contour.survival_lower.shape[0] == 6

    json_text = iph_study.to_json()
    assert '"inf"' in json_text
    restored_iph = SurvivalContourStudy.from_json(json_text)
    np.testing.assert_allclose(
        restored_iph.run().contour.survival_lower,  # type: ignore[union-attr]
        iph_res.contour.survival_lower,
    )

    # 9. Stratified interval-PH
    strata = ["s1" if i < n // 2 else "s2" for i in range(n)]
    siph_res = SurvivalContourStudy(
        family="stratified_interval_ph",
        covariates={"biomarker": x_cont.tolist()},
        continuous_covariate="biomarker",
        lower=lower,
        upper=upper,
        strata=strata,
        n_grid=6,
    ).run()
    assert isinstance(siph_res.contour, StratifiedIntervalSurvivalContour)
    assert siph_res.contour.stratum_labels == ("s1", "s2")
    assert siph_res.contour.for_stratum("s2").survival_upper.shape[0] == 6

    # 10. Interval competing risks
    icr_event = np.where(
        np.isposinf(upper),
        0,
        np.where(np.arange(n) % 2 == 0, 1, 2),
    )
    icr_res = SurvivalContourStudy(
        family="interval_competing_risk",
        covariates={"biomarker": x_cont.tolist()},
        continuous_covariate="biomarker",
        lower=lower,
        upper=upper,
        event=icr_event,
        n_grid=6,
        family_options={"cause": 1, "max_iterations": 500},
    ).run()
    assert isinstance(icr_res.contour, IntervalCompetingRiskContour)
    assert icr_res.quantity == "cumulative_incidence"
    assert icr_res.contour.cif1.shape[0] == 6
    report_path = tmp_path / "icr.html"
    icr_res.write_html(report_path)
    assert "interval_competing_risk" in report_path.read_text(encoding="utf-8")


def test_marginal_histogram_2d_plots_and_missing_matplotlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    time, event, covs = _right_censored_data()
    cox_study = SurvivalContourStudy(
        family="cox",
        covariates=covs,
        continuous_covariate="age",
        time=time,
        event=event,
        n_grid=10,
    )
    cox_res = cox_study.run()
    assert isinstance(cox_res.contour, SurvivalCoxContour)

    # Backwards-compatible plot_survival_contour_2d without histogram
    ax_plain = plot_survival_contour_2d(cox_res.contour)
    assert len(ax_plain.figure.axes) == 2  # contour + colorbar
    plt.close(ax_plain.figure)

    # plot_survival_contour_2d with draw_histogram=True
    ax_hist = plot_survival_contour_2d(
        cox_res.contour,
        draw_histogram=True,
        covariate_values=cox_res.encoding.continuous_values,
        covariate_name="age",
    )
    assert ax_hist.get_xlabel() == "age"
    labels = [a.get_label() for a in ax_hist.figure.axes]
    assert "covariate_histogram" in labels
    plt.close(ax_hist.figure)

    # Unified study plotter defaults to draw_histogram=True
    ax_study = plot_survival_contour_study_2d(cox_res)
    assert "covariate_histogram" in [a.get_label() for a in ax_study.figure.axes]
    plt.close(ax_study.figure)

    # Unified study plotter with draw_histogram=False
    ax_study_no_hist = plot_survival_contour_study_2d(cox_res, draw_histogram=False)
    assert "covariate_histogram" not in [a.get_label() for a in ax_study_no_hist.figure.axes]
    plt.close(ax_study_no_hist.figure)

    # Validation error when draw_histogram=True lacks covariate_values
    with pytest.raises(ValueError, match="covariate_values is required"):
        plot_survival_contour_2d(cox_res.contour, draw_histogram=True)

    # Lazy matplotlib import raises clear ImportError
    real_import = builtins.__import__

    def block_matplotlib(name: str, *args: object, **kwargs: object) -> object:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("simulated missing matplotlib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_matplotlib)
    with pytest.raises(ImportError, match=r"mdanderson-stats\[plot\]"):
        plot_survival_contour_2d(cox_res.contour)
    with pytest.raises(ImportError, match=r"mdanderson-stats\[plot\]"):
        plot_survival_contour_3d(cox_res.contour)
    with pytest.raises(ImportError, match=r"mdanderson-stats\[plot\]"):
        plot_survival_contour_study_2d(cox_res)
