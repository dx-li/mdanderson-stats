"""Tests for BayesESS saved studies, JSON/HTML reports, and 2D/3D sensitivity surfaces."""

from __future__ import annotations

import builtins
from pathlib import Path

import numpy as np
import pytest

from mdanderson_stats.bayes_ess_study import (
    BayesESSStudy,
    evaluate_bayes_ess_surface,
    plot_bayes_ess_surface_2d,
    plot_bayes_ess_surface_3d,
)
from mdanderson_stats.parameter_distribution import ParameterDistribution
from mdanderson_stats.regression_ess import logistic_regression_ess, normal_regression_ess


def test_conjugate_and_survival_studies_and_roundtrip(tmp_path: Path) -> None:
    cases = [
        ("beta_binomial", (3.0, 7.0), "information", 10.0),
        ("gamma_exponential", (2.0, 7.0), "information", 2.0),
        ("gamma_exponential", (2.0, 7.0), "native", 7.0),
        ("gamma_poisson", (4.0, 5.0), "information", 5.0),
        ("dirichlet_multinomial", (1.5, 2.5, 3.0), "information", 7.0),
        ("normal_normal", (-2.0, 12.0, 3.0), "information", 4.0),
        ("inverse_chi_squared_normal", (6.0, 2.0), "information", 6.0),
        ("inverse_gamma_normal", (3.5, 1.2), "information", 7.0),
    ]
    for model, params, convention, expected in cases:
        study = BayesESSStudy(
            model=model,
            title=f"Study <{model}>",
            convention=convention,  # type: ignore[arg-type]
            parameters=params,
        )
        result = study.run()
        assert result.ess == pytest.approx(expected)
        assert result.log_ess == pytest.approx(np.log(expected))
        restored = BayesESSStudy.from_json(study.to_json())
        assert restored == study
        assert restored.run().ess == pytest.approx(expected)

    # Gamma-exponential convention note + HTML escaping
    ge = BayesESSStudy(
        model="gamma_exponential",
        title="Gamma <Exp> & Native",
        convention="native",
        parameters=(2.0, 7.0),
    )
    ge_res = ge.run()
    html_path = tmp_path / "ge.html"
    ge_res.write_html(html_path)
    html = html_path.read_text(encoding="utf-8")
    assert "Gamma &lt;Exp&gt; &amp; Native" in html
    assert "native R/Shiny convention" in html

    # Survival study roundtrip
    surv_study = BayesESSStudy(
        model="survival",
        parameters=(5.0, 10.0),
        censoring_time=3.0,
        max_patients=100,
    )
    surv_res = surv_study.run()
    assert surv_res.grid_ess is not None
    assert surv_res.at_search_boundary is not None
    json_path = tmp_path / "surv.json"
    surv_study.write_json(json_path)
    assert BayesESSStudy.read_json(json_path) == surv_study
    assert "Survival Grid Summary" in surv_res.to_html()


def test_unknown_mean_variance_models_remain_explicitly_blocked() -> None:
    for blocked in (
        "inverse_chi_squared_normal_unknown_mean",
        "inverse_gamma_normal_unknown_mean",
        "normal_unknown_mean_variance",
    ):
        with pytest.raises(ValueError, match="normal-variance-ess-audit"):
            BayesESSStudy(model=blocked, parameters=(2.0, 3.0))
        with pytest.raises(ValueError, match="normal-variance-ess-audit"):
            evaluate_bayes_ess_surface(blocked, [1.0, 2.0], [1.0, 2.0])


def test_regression_studies_and_json_html_reports(tmp_path: Path) -> None:
    lin_study = BayesESSStudy(
        model="linear_regression",
        title="Linear Regression Prior",
        coefficient_priors=(
            ParameterDistribution("normal", 0.0, 4.0),
            ParameterDistribution("normal", 0.5, 2.0),
        ),
        precision_prior=ParameterDistribution("gamma", 3.0, 0.5),
        covariate_second_moments=(1.0, 1.0),
        subvectors=((0, 1), (2,)),
    )
    lin_res = lin_study.run()
    direct = normal_regression_ess(
        lin_study.coefficient_priors,  # type: ignore[arg-type]
        lin_study.covariate_second_moments,  # type: ignore[arg-type]
        lin_study.precision_prior,  # type: ignore[arg-type]
    )
    assert lin_res.ess == pytest.approx(direct.ess)
    assert lin_res.subvector_ess[(0, 1)] == pytest.approx(direct.subvector_ess([0, 1]))
    assert lin_res.component_ess is not None and lin_res.component_ess.flags.writeable is False
    assert BayesESSStudy.from_json(lin_study.to_json()) == lin_study
    assert "Subvector ESS" in lin_res.to_html()

    log_study = BayesESSStudy(
        model="logistic_regression",
        coefficient_priors=(
            ParameterDistribution("normal", 0.0, 2.0),
            ParameterDistribution("normal", 0.2, 1.5),
        ),
        covariate_support=np.array([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]]),
        covariate_probabilities=np.array([0.25, 0.5, 0.25]),
        subvectors=((1,),),
    )
    log_res = log_study.run()
    direct_log = logistic_regression_ess(
        log_study.coefficient_priors,  # type: ignore[arg-type]
        log_study.covariate_support,  # type: ignore[arg-type]
        probabilities=log_study.covariate_probabilities,
    )
    assert log_res.ess == pytest.approx(direct_log.ess)
    assert log_res.subvector_ess[(1,)] == pytest.approx(direct_log.subvector_ess([1]))
    restored_log = BayesESSStudy.from_json(log_study.to_json())
    assert restored_log.run().ess == pytest.approx(log_res.ess)
    result_path = tmp_path / "log_result.json"
    log_res.write_json(result_path)
    assert '"ess"' in result_path.read_text(encoding="utf-8")


def test_sensitivity_surfaces_all_five_app_models() -> None:
    x = np.array([1.0, 2.0, 4.0])
    y = np.array([2.0, 5.0, 8.0, 10.0])

    # 1. Beta-binomial
    bb = evaluate_bayes_ess_surface("beta_binomial", x, y)
    assert bb.ess_surface.shape == (3, 4)
    assert bb.ess_surface.flags.writeable is False
    np.testing.assert_allclose(bb.ess_surface, x[:, None] + y[None, :])

    # 2. Gamma-exponential (both conventions)
    ge_info = evaluate_bayes_ess_surface("gamma_exponential", x, y, convention="information")
    ge_native = evaluate_bayes_ess_surface("gamma_exponential", x, y, convention="native")
    np.testing.assert_allclose(ge_info.ess_surface, np.broadcast_to(x[:, None], (3, 4)))
    np.testing.assert_allclose(ge_native.ess_surface, np.broadcast_to(y[None, :], (3, 4)))

    # 3. Gamma-Poisson
    gp = evaluate_bayes_ess_surface("gamma_poisson", x, y)
    np.testing.assert_allclose(gp.ess_surface, np.broadcast_to(y[None, :], (3, 4)))

    # 4. Linear regression (varying coefficient variance and precision shape)
    lin_study = BayesESSStudy(
        model="linear_regression",
        coefficient_priors=(
            ParameterDistribution("normal", 0.0, 2.0),
            ParameterDistribution("normal", 0.0, 2.0),
        ),
        precision_prior=ParameterDistribution("gamma", 3.0, 0.5),
        covariate_second_moments=(1.0, 1.0),
    )
    lin_surface = evaluate_bayes_ess_surface(
        lin_study,
        [1.0, 4.0, 9.0],
        [2.0, 5.0],
        x_parameter=(0, "variance"),
        y_parameter=("precision", "shape"),
        subvector=(0, 1),
    )
    assert lin_surface.ess_surface.shape == (3, 2)
    assert lin_surface.x_name == "coefficient_0.variance"
    assert lin_surface.y_name == "precision.shape"
    expected_01 = normal_regression_ess(
        [ParameterDistribution("normal", 0.0, 4.0), ParameterDistribution("normal", 0.0, 2.0)],
        [1.0, 1.0],
        ParameterDistribution("gamma", 5.0, 0.5),
    ).subvector_ess([0, 1])
    assert lin_surface.ess_surface[1, 1] == pytest.approx(expected_01)

    # 5. Logistic regression (varying two coefficient variances)
    log_study = BayesESSStudy(
        model="logistic_regression",
        coefficient_priors=(
            ParameterDistribution("normal", 0.0, 2.0),
            ParameterDistribution("normal", 0.0, 2.0),
        ),
        covariate_support=np.array([[1.0, -1.0], [1.0, 1.0]]),
    )
    log_surface = evaluate_bayes_ess_surface(log_study, [1.0, 3.0], [0.5, 2.0, 5.0])
    assert log_surface.ess_surface.shape == (2, 3)
    expected_log = logistic_regression_ess(
        [ParameterDistribution("normal", 0.0, 3.0), ParameterDistribution("normal", 0.0, 5.0)],
        np.array([[1.0, -1.0], [1.0, 1.0]]),
    ).ess
    assert log_surface.ess_surface[1, 2] == pytest.approx(expected_log)
    assert '"ess_surface"' in log_surface.to_json()
    assert "Prior-Sensitivity ESS Surface Summary" in log_study.run().to_html(surface=log_surface)


def test_sensitivity_surface_2d_and_3d_plots_and_lazy_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    surface = evaluate_bayes_ess_surface(
        "beta_binomial",
        np.linspace(0.5, 5.0, 6),
        np.linspace(0.5, 5.0, 6),
    )

    ax_contour = plot_bayes_ess_surface_2d(surface, kind="contour", levels=8)
    assert ax_contour.get_xlabel() == "alpha"
    assert ax_contour.get_ylabel() == "beta"
    plt.close(ax_contour.figure)

    ax_lines = plot_bayes_ess_surface_2d(
        surface, kind="lines", slice_indices=[0, 2, 5], log_scale=True
    )
    assert len(ax_lines.lines) == 3
    assert ax_lines.get_ylabel() == "log(ESS)"
    plt.close(ax_lines.figure)

    ax_3d = plot_bayes_ess_surface_3d(surface)
    assert ax_3d.get_xlabel() == "alpha"
    assert ax_3d.get_ylabel() == "beta"
    assert ax_3d.get_zlabel() == "Prior ESS"
    plt.close(ax_3d.figure)

    # Verify clean ImportError when matplotlib is unavailable
    real_import = builtins.__import__

    def block_matplotlib(name: str, *args: object, **kwargs: object) -> object:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("simulated missing matplotlib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_matplotlib)
    with pytest.raises(ImportError, match=r"mdanderson-stats\[plot\]"):
        plot_bayes_ess_surface_2d(surface)
    with pytest.raises(ImportError, match=r"mdanderson-stats\[plot\]"):
        plot_bayes_ess_surface_3d(surface)
