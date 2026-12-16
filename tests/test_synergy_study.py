"""Tests for SYNERGY semiparametric surface plots and combined JSON/HTML study reports."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from scipy.special import expit, logit

from mdanderson_stats.synergy_parametric import (
    fit_synergy_parametric,
    synergy_parametric_response,
)
from mdanderson_stats.synergy_study import (
    SynergyStudy,
    build_synergy_study,
    read_synergy_study_report_json,
    synergy_study_report_html,
    synergy_study_report_json,
)
from mdanderson_stats.synergy_surface import fit_synergy_surface
from mdanderson_stats.synergy_surface_bootstrap import bootstrap_synergy_surface
from mdanderson_stats.synergy_surface_plot import (
    plot_synergy_surface,
    plot_synergy_surface_departure,
)


def _combined_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic dataset supporting all four parametric models and both surface baselines."""
    single = np.array([0.2, 0.5, 1.0, 2.0, 4.0], dtype=float)
    combo_grid = np.array([0.4, 1.0, 2.0], dtype=float)
    dose1 = np.r_[single, np.zeros(5), np.tile(combo_grid, 3), 1.0]
    dose2 = np.r_[np.zeros(5), single, np.repeat(combo_grid, 3), 1.0]
    expected = synergy_parametric_response("machado", [-0.9, -1.1, 1.2, 1.4, 0.75], dose1, dose2)
    rng = np.random.default_rng(18001)
    y_logit = logit(expected) + rng.normal(0.0, 0.04, size=dose1.size)
    surviving = expit(y_logit)
    return dose1, dose2, surviving, y_logit


def _raw_surface_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    index = np.r_[np.arange(9), 0, 2, 4, 8]
    dose1 = np.tile([0.0, 0.5, 1.0], 3)[index]
    dose2 = np.repeat([0.0, 0.75, 1.5], 3)[index]
    response = (
        1.1
        - 0.2 * dose1
        - 0.15 * dose2
        - 0.3 * dose1 * dose2
        + 0.025 * np.sin(np.arange(1, len(index) + 1))
    )
    return dose1, dose2, response


@pytest.mark.parametrize("baseline", ["raw", "log"])
def test_surface_and_departure_plots_export_png_and_validate(baseline):
    pyplot = pytest.importorskip("matplotlib.pyplot")
    if baseline == "raw":
        d1, d2, y = _raw_surface_dataset()
    else:
        d1, d2, _, y = _combined_dataset()
    fit = fit_synergy_surface(d1, d2, y, baseline=baseline)
    boot = bootstrap_synergy_surface(d1, d2, y, baseline=baseline, replicates=4, rng=18002)

    fig_surface = plot_synergy_surface(fit, resolution=18, contour_levels=8)
    fig_dep_only = plot_synergy_surface_departure(fit, resolution=18, contour_levels=8)
    fig_dep_boot = plot_synergy_surface_departure(
        fit, bootstrap=boot, resolution=18, contour_levels=8
    )
    try:
        # 3 panels + 1 colorbar axis = 4 axes
        assert len(fig_surface.axes) == 4
        # 1 panel + 1 colorbar axis = 2 axes
        assert len(fig_dep_only.axes) == 2
        # 2 panels + 1 colorbar axis = 3 axes
        assert len(fig_dep_boot.axes) == 3
        assert "not CI" in fig_dep_boot.axes[1].get_title()

        for fig in (fig_surface, fig_dep_only, fig_dep_boot):
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            assert len(buf.getvalue()) > 3000

        before = pyplot.get_fignums()
        for bad in (
            {"resolution": 9},
            {"resolution": 151},
            {"contour_levels": 1},
            {"contour_levels": [0.5, 0.2]},
            {"view_elev": 95.0},
        ):
            with pytest.raises(ValueError):
                plot_synergy_surface(fit, **bad)
        # Mismatched bootstrap fit rejected without leaking figures
        other_d1, other_d2, other_y = _raw_surface_dataset()
        other_boot = bootstrap_synergy_surface(
            other_d1, other_d2, other_y + 0.5, baseline="raw", replicates=2, rng=18003
        )
        with pytest.raises(ValueError, match="bootstrap.fit must match"):
            plot_synergy_surface_departure(fit, bootstrap=other_boot, resolution=15)
        assert pyplot.get_fignums() == before
    finally:
        pyplot.close(fig_surface)
        pyplot.close(fig_dep_only)
        pyplot.close(fig_dep_boot)


def test_combined_synergy_study_connects_all_models_and_discloses_unresolved_ci():
    d1, d2, surviving, y_logit = _combined_dataset()
    study = build_synergy_study(
        d1,
        d2,
        parametric_response=surviving,
        parametric_models=("greco", "machado", "plummer", "carter"),
        surface_response=y_logit,
        surface_baseline="log",
        surface_response_transform="logit(fraction surviving)",
        bootstrap_replicates=4,
        bootstrap_rng=18004,
        label="SYNERGY Combined <Test> Study",
        notes=("Illustrative combined parametric + semiparametric study.",),
    )
    assert set(study.parametric_fits) == {"greco", "machado", "plummer", "carter"}
    assert study.surface_fit is not None and study.surface_fit.baseline == "log"
    assert study.surface_bootstrap is not None and study.surface_bootstrap.replicates == 4
    assert not study.dose1.flags.writeable
    assert study.parametric_response is not None and not study.parametric_response.flags.writeable

    report_json = synergy_study_report_json(study)
    assert study.to_json() == report_json
    parsed = read_synergy_study_report_json(report_json)
    assert parsed["schema"] == "mdanderson-stats.synergy-study-report"
    assert parsed["version"] == 1
    assert len(parsed["parametric_comparison"]) == 4  # type: ignore[arg-type]
    models_block = parsed["parametric_models"]
    assert isinstance(models_block, dict)
    assert set(models_block) == {"greco", "machado", "plummer", "carter"}
    assert models_block["machado"]["interaction_summary"]["additive_null_value"] == 1.0
    assert models_block["greco"]["interaction_summary"]["additive_null_value"] == 0.0

    wb_block = parsed["wild_bootstrap"]
    assert isinstance(wb_block, dict)
    assert wb_block["confidence_intervals_computed"] is False
    assert wb_block["sd_convention"] == "descriptive_sample_sd_draw_mean_ddof_1"

    contracts = parsed["unresolved_source_contracts"]
    assert isinstance(contracts, dict)
    assert contracts["kong_lee_2008_wild_bootstrap_ci_convention_verified"] is False
    assert "centering" in contracts["kong_lee_2008_wild_bootstrap_ci_note"]
    assert "denominator" in contracts["kong_lee_2008_wild_bootstrap_ci_note"]

    report_html = synergy_study_report_html(study, title="SYNERGY <script> Report")
    assert "<!doctype html>" in report_html
    assert "<script>" not in report_html
    assert "&lt;script&gt;" in report_html
    for name in ("Greco", "Machado", "Plummer", "Carter"):
        assert name in report_html
    assert "Kong &amp; Lee" in report_html
    assert "ddof=1" in report_html
    assert "NOT a confidence interval" in report_html


def test_synergy_study_raw_baseline_and_validation_rejections():
    d1, d2, y = _raw_surface_dataset()
    # Raw baseline surface + bootstrap without parametric fits
    study_surface_only = build_synergy_study(
        d1,
        d2,
        surface_response=y,
        surface_baseline="raw",
        bootstrap_replicates=3,
        bootstrap_rng=18005,
        bootstrap_store_draws=False,
    )
    parsed = read_synergy_study_report_json(study_surface_only.to_json())
    assert parsed["parametric_models"] == {}
    assert parsed["wild_bootstrap"]["draws_stored"] is False  # type: ignore[index]
    html_out = study_surface_only.to_html()
    assert "Semiparametric Response Surface" in html_out

    # Direct SynergyStudy validation rejections
    with pytest.raises(ValueError, match="at least one"):
        SynergyStudy(dose1=d1, dose2=d2)

    cd1, cd2, surviving, _ = _combined_dataset()
    carter_fit = fit_synergy_parametric(cd1, cd2, surviving, model="carter")
    with pytest.raises(ValueError, match="doses do not match"):
        SynergyStudy(dose1=d1, dose2=d2, parametric_fits={"carter": carter_fit})

    with pytest.raises(ValueError, match="bootstrap_replicates requires surface_response"):
        build_synergy_study(cd1, cd2, parametric_response=surviving, bootstrap_replicates=3)

    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_synergy_study_report_json(
            '{"schema":"mdanderson-stats.synergy-study-report","schema":"dup"}'
        )

    tampered = json.loads(study_surface_only.to_json())
    tampered["unresolved_source_contracts"][
        "kong_lee_2008_wild_bootstrap_ci_convention_verified"
    ] = True
    with pytest.raises(ValueError, match="unresolved-source-contract"):
        read_synergy_study_report_json(json.dumps(tampered))
