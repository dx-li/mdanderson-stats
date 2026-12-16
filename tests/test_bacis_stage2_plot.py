"""Tests for BaCIS Stage-2 posterior response-rate density plots."""

from __future__ import annotations

import builtins
import sys

import numpy as np
import pytest

from mdanderson_stats.bacis import bacis_fit
from mdanderson_stats.bacis_stage2_plot import (
    bacis_cluster_prior_density,
    bacis_cluster_rate_samples,
    plot_bacis_cluster_response_posterior,
    plot_bacis_group_response_posterior,
    plot_bacis_stage2_posteriors,
)
from mdanderson_stats.bacis_study import BaCISInputTemplate, run_bacis_study
from mdanderson_stats.bacis_trial import bacis_one_trial


def test_cluster_rate_samples_multi_arm_singleton_and_empty() -> None:
    # Two arms in low cluster, two arms in high cluster
    trial = bacis_one_trial(
        [2, 3, 7, 8],
        [25, 25, 25, 25],
        precision_rate=10,
        draws=64,
        warmup=32,
        chains=2,
        seed=153,
    )
    low, high = bacis_cluster_rate_samples(trial)
    assert low.flags.writeable is False
    assert high.flags.writeable is False
    assert trial.fit.cluster_fits[0] is not None
    assert trial.fit.cluster_fits[1] is not None
    np.testing.assert_array_equal(low, trial.fit.cluster_fits[0].overall_probability.ravel())
    np.testing.assert_array_equal(high, trial.fit.cluster_fits[1].overall_probability.ravel())

    # Singleton low cluster + multi-arm high cluster
    singleton_fit = bacis_fit(
        [1, 8, 9],
        [25, 25, 25],
        draws=64,
        warmup=32,
        chains=2,
        seed=154,
    )
    assert int(np.count_nonzero(singleton_fit.classification.cluster == 1)) == 1
    low_s, high_s = bacis_cluster_rate_samples(singleton_fit)
    member = int(np.flatnonzero(singleton_fit.classification.cluster == 1)[0])
    np.testing.assert_array_equal(low_s, singleton_fit.probability_samples[:, :, member].ravel())
    assert singleton_fit.cluster_fits[1] is not None
    np.testing.assert_array_equal(high_s, singleton_fit.cluster_fits[1].overall_probability.ravel())

    # All subgroups in low cluster -> high cluster sample array is empty
    all_low = bacis_fit(
        [1, 2],
        [25, 25],
        classification_cutoff=0.99,
        draws=32,
        warmup=16,
        chains=2,
        seed=155,
    )
    low_only, empty_high = bacis_cluster_rate_samples(all_low)
    assert low_only.size == 64
    assert empty_high.size == 0


def test_cluster_prior_density_normalization_and_boundaries() -> None:
    grid = np.linspace(0.0, 1.0, 4001)
    density = bacis_cluster_prior_density(grid, phi=0.3, mean_precision=2.0)
    assert density.flags.writeable is False
    assert density[0] == 0.0
    assert density[-1] == 0.0
    assert np.all(density[1:-1] >= 0.0)
    integral = float(np.trapezoid(density, grid))
    assert integral == pytest.approx(1.0, rel=1e-3)


def test_stage2_group_cluster_and_combined_plots() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    template = BaCISInputTemplate(
        responses=(2, 2, 1, 7, 8),  # includes a tie at 2/25 to test marker stacking
        sample_sizes=(25, 25, 25, 25, 25),
    )
    study = run_bacis_study(template, draws=64, warmup=32, chains=2, seed=153, include_dic=False)

    ax_groups = plot_bacis_group_response_posterior(study, points=128)
    assert ax_groups.get_title() == "Response Rates of All Groups"
    assert ax_groups.get_xlabel() == "Response Rate"
    assert ax_groups.get_ylabel() == "Density"
    assert len(ax_groups.lines) == 5
    # Five scatter collections for observed-rate cluster markers, with tied arms stacked vertically
    assert len(ax_groups.collections) == 5
    y0 = float(ax_groups.collections[0].get_offsets()[0, 1])
    y1 = float(ax_groups.collections[1].get_offsets()[0, 1])
    assert y1 > y0
    plt.close(ax_groups.figure)

    ax_clusters = plot_bacis_cluster_response_posterior(study, show_prior=True, points=128)
    assert ax_clusters.get_title() == "Response Rates of Two Clusters"
    # 2 cluster KDEs + 2 analytical prior overlays
    assert len(ax_clusters.lines) == 4
    plt.close(ax_clusters.figure)

    # Combined 1x2 layout
    g_ax, c_ax = plot_bacis_stage2_posteriors(study, show_prior=True, points=128)
    assert g_ax.figure is c_ax.figure
    assert len(g_ax.lines) == 5
    assert len(c_ax.lines) == 4
    plt.close(g_ax.figure)

    # Caller-supplied axes preserve custom labels and limits
    fig, supplied = plt.subplots()
    supplied.set_xlim(0.05, 0.85)
    supplied.set_ylim(0.0, 18.0)
    supplied.set_title("Custom Title")
    plot_bacis_group_response_posterior(study.trial, ax=supplied, points=128)
    assert supplied.get_xlim() == (0.05, 0.85)
    assert supplied.get_ylim() == (0.0, 18.0)
    assert supplied.get_title() == "Custom Title"
    plt.close(fig)


def test_stage2_plot_missing_matplotlib_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = bacis_fit([2, 3, 7, 8], [25, 25, 25, 25], draws=32, warmup=16, chains=2, seed=153)
    real_import = builtins.__import__

    def block_matplotlib(name: str, *args: object, **kwargs: object) -> object:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("simulated missing matplotlib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_matplotlib)
    with pytest.raises(ImportError, match=r"mdanderson-stats\[plot\]"):
        plot_bacis_group_response_posterior(fit, points=64)
    with pytest.raises(ImportError, match=r"mdanderson-stats\[plot\]"):
        plot_bacis_cluster_response_posterior(fit, points=64)
    assert "bacis_stage2_plot" in "".join(sys.modules.keys())
