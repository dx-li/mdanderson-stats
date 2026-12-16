"""Optional Stage-2 response-rate posterior density plots for BaCIS.

Implements the two Stage-2 plots from ``bacistool`` (``R/internal.R`` L361-426):

1. ``"Response Rates of All Groups"`` — per-subgroup posterior response-rate
   kernel density curves with observed-rate cluster markers (filled triangle for
   the low-response cluster, filled circle for the high-response cluster,
   vertically stacked on ties).
2. ``"Response Rates of Two Clusters"`` — cluster-level response-rate densities
   (``pp1T`` and ``pp2T``) with an optional analytical Stage-2 cluster-center
   prior overlay.

Matplotlib is imported lazily so core numerical workflows remain usable without
the optional ``plot`` extra.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit, logit
from scipy.stats import gaussian_kde

from ._validation import FloatArray, finite, scalar
from .bacis import BaCISFit, _readonly
from .bacis_study import BaCISStudy, translate_r_color
from .bacis_trial import BaCISOneTrialResult

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_NATIVE_SUBGROUP_COLORS = ("brown", "red", "orange", "blue", "green")
_NATIVE_CLUSTER_COLORS = ("magenta", "dodgerblue")
_MAX_POINTS = 5_001


def _import_pyplot() -> Any:
    try:
        from matplotlib import pyplot as plt
    except ImportError as exc:
        raise ImportError("install mdanderson-stats[plot] for BaCIS stage-2 figures") from exc
    return plt


def _unwrap_fit(
    result: BaCISFit | BaCISOneTrialResult | BaCISStudy,
) -> tuple[BaCISFit, FloatArray | None, BaCISStudy | None]:
    if isinstance(result, BaCISStudy):
        obs = np.asarray(result.trial.successes, dtype=float) / np.asarray(
            result.trial.trials, dtype=float
        )
        return result.trial.fit, _readonly(obs), result
    if isinstance(result, BaCISOneTrialResult):
        obs = np.asarray(result.successes, dtype=float) / np.asarray(result.trials, dtype=float)
        return result.fit, _readonly(obs), None
    if isinstance(result, BaCISFit):
        return result, None, None
    raise TypeError("result must be a BaCISFit, BaCISOneTrialResult, or BaCISStudy")


def _check_points(points: int) -> int:
    if isinstance(points, (bool, np.bool_)) or not isinstance(points, (int, np.integer)):
        raise ValueError("points must be an integer")
    val = int(points)
    if not 64 <= val <= _MAX_POINTS:
        raise ValueError(f"points must lie in [64, {_MAX_POINTS}]")
    return val


def _check_bounds(bounds: tuple[float, float] | None, name: str) -> tuple[float, float] | None:
    if bounds is None:
        return None
    if np.iscomplexobj(bounds):
        raise ValueError(f"{name} must be real")
    arr = np.asarray(bounds)
    if arr.shape != (2,) or arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a finite increasing pair")
    vals = np.asarray(arr, dtype=float)
    if not np.isfinite(vals).all() or vals[0] >= vals[1]:
        raise ValueError(f"{name} must be a finite increasing pair")
    return (float(vals[0]), float(vals[1]))


def _kde_density(samples: FloatArray, grid: FloatArray) -> FloatArray:
    flat = np.asarray(samples, dtype=float).ravel()
    if flat.size < 2 or not np.isfinite(flat).all():
        raise ValueError("posterior samples must contain at least two finite values")
    if float(np.std(flat)) == 0.0:
        raise ValueError("cannot estimate density from constant posterior samples")
    kde = gaussian_kde(flat)
    density = np.asarray(kde(grid), dtype=float)
    return _readonly(np.maximum(density, 0.0))


def bacis_cluster_rate_samples(
    result: BaCISFit | BaCISOneTrialResult | BaCISStudy,
) -> tuple[FloatArray, FloatArray]:
    """Extract low- and high-cluster response-rate draws (``pp1T``, ``pp2T``).

    Matches ``bacistool/R/internal.R`` L286-358:
    - An empty cluster returns an empty one-dimensional array.
    - A singleton cluster returns that subgroup's Beta posterior draws.
    - A multi-arm cluster returns ``expit(mu)`` from that cluster's Stage-2
      hierarchical fit.
    """
    fit, _, _ = _unwrap_fit(result)
    clusters = fit.classification.cluster
    outputs: list[FloatArray] = []
    for cluster_index in (1, 2):
        members = np.flatnonzero(clusters == cluster_index)
        if members.size == 0:
            outputs.append(_readonly(np.empty(0, dtype=float)))
        elif members.size == 1:
            member = int(members[0])
            outputs.append(_readonly(fit.probability_samples[:, :, member].ravel()))
        else:
            cluster_fit = fit.cluster_fits[cluster_index - 1]
            if cluster_fit is None:
                raise ValueError(f"missing hierarchical fit for multi-arm cluster {cluster_index}")
            outputs.append(_readonly(cluster_fit.overall_probability.ravel()))
    return outputs[0], outputs[1]


def bacis_cluster_prior_density(
    grid: ArrayLike,
    *,
    phi: float,
    mean_precision: float = 0.1,
) -> FloatArray:
    """Evaluate the analytical Stage-2 cluster-center prior density on ``[0, 1]``.

    Under ``logit(p) = mu ~ Normal(logit(phi), variance=1/mean_precision)``,
    the transformed density on ``(0, 1)`` is
    ``sqrt(tau4 / (2*pi)) / (p * (1 - p)) * exp(-0.5 * tau4 * (logit(p) - logit(phi))**2)``
    with boundary value 0 at exact endpoints 0 and 1.
    """
    if np.iscomplexobj(grid):
        raise ValueError("grid must be real")
    p = finite(grid, "grid")
    if p.ndim != 1 or p.size == 0 or p.size > _MAX_POINTS:
        raise ValueError(f"grid must be a 1D vector of 1..{_MAX_POINTS} values")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("grid probabilities must lie in [0, 1]")
    center = scalar(phi, "phi")
    if not 0.0 < center < 1.0:
        raise ValueError("phi must lie strictly between 0 and 1")
    tau4 = scalar(mean_precision, "mean_precision")
    if not 0.0 < tau4 <= 1e12:
        raise ValueError("mean_precision must lie in (0, 1e12]")

    density = np.zeros_like(p, dtype=float)
    interior = (p > 0.0) & (p < 1.0)
    if np.any(interior):
        pi = p[interior]
        mu0 = float(logit(center))
        eta = logit(pi)
        log_dens = (
            0.5 * (np.log(tau4) - np.log(2.0 * np.pi))
            - np.log(pi)
            - np.log1p(-pi)
            - 0.5 * tau4 * (eta - mu0) ** 2
        )
        with np.errstate(under="ignore"):
            density[interior] = np.exp(log_dens)
    return _readonly(density)


def _default_xlim(observed_rates: FloatArray | None) -> tuple[float, float]:
    if observed_rates is None or observed_rates.size == 0:
        return (0.0, 1.0)
    # Matches bacisOneTrial.R's xLim <- max(xDat / nDat) + 0.3, clamped to 1.0.
    upper = min(1.0, float(np.max(observed_rates)) + 0.3)
    return (0.0, max(upper, 0.1))


def plot_bacis_group_response_posterior(
    result: BaCISFit | BaCISOneTrialResult | BaCISStudy,
    *,
    observed_rates: ArrayLike | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    points: int = 512,
    ax: Axes | None = None,
    labels: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    show_markers: bool = True,
) -> Axes:
    """Plot Stage-2 per-subgroup posterior response-rate densities.

    Mirrors the left panel of ``bacistool/R/internal.R`` L361-411
    (``"Response Rates of All Groups"``): Gaussian KDE curves for each arm plus
    observed-rate markers below the horizontal axis (filled triangle for
    cluster 1, filled circle for cluster 2, stacked vertically when observed
    rates tie).
    """
    fit, inferred_obs, study = _unwrap_fit(result)
    n_points = _check_points(points)
    req_xlim = _check_bounds(xlim, "xlim")
    req_ylim = _check_bounds(ylim, "ylim")
    if not isinstance(show_markers, (bool, np.bool_)):
        raise ValueError("show_markers must be boolean")

    groups = int(fit.probability_samples.shape[2])
    obs: FloatArray | None
    if observed_rates is not None:
        if np.iscomplexobj(observed_rates):
            raise ValueError("observed_rates must be real")
        obs_arr = finite(observed_rates, "observed_rates")
        if obs_arr.ndim != 1 or obs_arr.size != groups or np.any((obs_arr < 0.0) | (obs_arr > 1.0)):
            raise ValueError("observed_rates must have one value in [0, 1] per subgroup")
        obs = obs_arr
    else:
        obs = inferred_obs

    if labels is None:
        group_labels = tuple(f"Arm {i + 1}" for i in range(groups))
    else:
        if (
            isinstance(labels, str)
            or len(labels) != groups
            or any(not isinstance(s, str) for s in labels)
        ):
            raise ValueError("labels must contain one string per subgroup")
        group_labels = tuple(labels)

    if colors is None:
        if study is not None and study.template.graph is not None:
            group_colors = study.template.graph.matplotlib_subgroup_colors
        else:
            group_colors = tuple(
                translate_r_color(_NATIVE_SUBGROUP_COLORS[i % len(_NATIVE_SUBGROUP_COLORS)])
                for i in range(groups)
            )
    else:
        if (
            isinstance(colors, str)
            or len(colors) != groups
            or any(not isinstance(c, str) for c in colors)
        ):
            raise ValueError("colors must contain one color string per subgroup")
        group_colors = tuple(translate_r_color(c) for c in colors)

    window = _default_xlim(obs) if req_xlim is None else req_xlim
    grid = np.linspace(max(0.0, window[0]), min(1.0, window[1]), n_points)
    if grid.size < 2 or grid[0] >= grid[-1]:
        grid = np.linspace(0.0, 1.0, n_points)

    densities = [_kde_density(fit.probability_samples[:, :, i], grid) for i in range(groups)]
    max_density = max(float(np.max(d)) for d in densities) if densities else 1.0

    created_axes = ax is None
    if ax is None:
        plt = _import_pyplot()
        _, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")

    supplied_xlim = ax.get_xlim() if not created_axes else None
    supplied_ylim = ax.get_ylim() if not created_axes else None
    supplied_labels = (
        (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) if not created_axes else None
    )

    for i in range(groups):
        ax.plot(grid, densities[i], color=group_colors[i], linewidth=2.5, label=group_labels[i])

    y_upper = (
        req_ylim[1] if req_ylim is not None else (max_density * 1.08 if max_density > 0.0 else 1.0)
    )
    if show_markers and obs is not None:
        base_y = -y_upper / 80.0
        step_y = y_upper * (0.8 / 22.0)
        for i in range(groups):
            ties_before = int(np.sum(obs[:i] == obs[i]))
            marker_y = base_y + ties_before * step_y
            marker_shape = "o" if int(fit.classification.cluster[i]) == 2 else "^"
            ax.scatter(
                [float(obs[i])],
                [marker_y],
                color=group_colors[i],
                marker=marker_shape,
                s=64,
                zorder=5,
                clip_on=False,
            )

    if req_xlim is not None or created_axes:
        ax.set_xlim(window)
    elif supplied_xlim is not None:
        ax.set_xlim(supplied_xlim)

    if req_ylim is not None:
        ax.set_ylim(req_ylim)
    elif created_axes:
        ax.set_ylim(0.0, y_upper)
    elif supplied_ylim is not None:
        ax.set_ylim(supplied_ylim)

    if created_axes:
        ax.set_title("Response Rates of All Groups")
        ax.set_xlabel("Response Rate")
        ax.set_ylabel("Density")
    elif supplied_labels is not None:
        ax.set_xlabel(supplied_labels[0])
        ax.set_ylabel(supplied_labels[1])
        ax.set_title(supplied_labels[2])

    ax.legend(loc="upper right", fontsize=8)
    return ax


def plot_bacis_cluster_response_posterior(
    result: BaCISFit | BaCISOneTrialResult | BaCISStudy,
    *,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    points: int = 512,
    ax: Axes | None = None,
    cluster_labels: Sequence[str] = ("Low cluster", "High cluster"),
    cluster_colors: Sequence[str] | None = None,
    show_prior: bool = False,
    phi_low: float | None = None,
    phi_high: float | None = None,
    mean_precision: float | None = None,
    prior_color: str | None = None,
) -> Axes:
    """Plot Stage-2 cluster-level response-rate densities (``pp1T``, ``pp2T``).

    Mirrors the right panel of ``bacistool/R/internal.R`` L413-426
    (``"Response Rates of Two Clusters"``), with an optional analytical prior
    overlay for the Stage-2 cluster-center priors (``mu ~ Normal(logit(phi_j), 1/tau4)``
    transformed via ``expit``, or uniform ``Beta(1, 1)`` density 1 for a
    singleton cluster).
    """
    fit, inferred_obs, study = _unwrap_fit(result)
    n_points = _check_points(points)
    req_xlim = _check_bounds(xlim, "xlim")
    req_ylim = _check_bounds(ylim, "ylim")
    if not isinstance(show_prior, (bool, np.bool_)):
        raise ValueError("show_prior must be boolean")

    if (
        isinstance(cluster_labels, str)
        or len(cluster_labels) != 2
        or any(not isinstance(s, str) for s in cluster_labels)
    ):
        raise ValueError("cluster_labels must contain two strings (low, high)")

    if cluster_colors is None:
        if study is not None and study.template.graph is not None:
            resolved_colors = study.template.graph.matplotlib_cluster_colors
        else:
            resolved_colors = (
                translate_r_color(_NATIVE_CLUSTER_COLORS[0]),
                translate_r_color(_NATIVE_CLUSTER_COLORS[1]),
            )
    else:
        if (
            isinstance(cluster_colors, str)
            or len(cluster_colors) != 2
            or any(not isinstance(c, str) for c in cluster_colors)
        ):
            raise ValueError("cluster_colors must contain two color strings (low, high)")
        resolved_colors = (
            translate_r_color(cluster_colors[0]),
            translate_r_color(cluster_colors[1]),
        )

    if prior_color is None:
        resolved_prior_color = (
            study.template.graph.matplotlib_prior_color
            if study is not None and study.template.graph is not None
            else "darkgray"
        )
    else:
        resolved_prior_color = translate_r_color(prior_color)

    low_samples, high_samples = bacis_cluster_rate_samples(fit)
    window = _default_xlim(inferred_obs) if req_xlim is None else req_xlim
    grid = np.linspace(max(0.0, window[0]), min(1.0, window[1]), n_points)
    if grid.size < 2 or grid[0] >= grid[-1]:
        grid = np.linspace(0.0, 1.0, n_points)

    cluster_densities: list[tuple[int, FloatArray]] = []
    for idx, samples in enumerate((low_samples, high_samples)):
        if samples.size > 0:
            cluster_densities.append((idx, _kde_density(samples, grid)))

    prior_curves: list[tuple[str, FloatArray]] = []
    if show_prior:
        explicit_phis = (phi_low, phi_high)
        for idx in (0, 1):
            cluster_fit = fit.cluster_fits[idx]
            member_count = int(np.count_nonzero(fit.classification.cluster == (idx + 1)))
            if member_count == 0:
                continue
            if cluster_fit is None:
                # Native singleton fallback uses Beta(1, 1) prior (density 1 on [0, 1]).
                prior_curves.append(
                    (f"{cluster_labels[idx]} prior (Beta(1,1))", np.ones_like(grid))
                )
            else:
                explicit_phi = explicit_phis[idx]
                phi_val = (
                    float(explicit_phi)
                    if explicit_phi is not None
                    else float(expit(cluster_fit.prior_mean))
                )
                tau4_val = (
                    float(mean_precision)
                    if mean_precision is not None
                    else float(cluster_fit.prior_mean_precision)
                )
                prior_curves.append(
                    (
                        f"{cluster_labels[idx]} prior",
                        bacis_cluster_prior_density(grid, phi=phi_val, mean_precision=tau4_val),
                    )
                )

    max_density = 0.0
    for _, dens in cluster_densities:
        max_density = max(max_density, float(np.max(dens)))
    for _, pdens in prior_curves:
        max_density = max(max_density, float(np.max(pdens)))

    created_axes = ax is None
    if ax is None:
        plt = _import_pyplot()
        _, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")

    supplied_xlim = ax.get_xlim() if not created_axes else None
    supplied_ylim = ax.get_ylim() if not created_axes else None
    supplied_labels = (
        (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) if not created_axes else None
    )

    for idx, dens in cluster_densities:
        ax.plot(
            grid,
            dens,
            color=resolved_colors[idx],
            linewidth=2.5,
            label=cluster_labels[idx],
        )

    for prior_label, pdens in prior_curves:
        ax.plot(
            grid,
            pdens,
            color=resolved_prior_color,
            linestyle="--",
            linewidth=1.5,
            label=prior_label,
        )

    if req_xlim is not None or created_axes:
        ax.set_xlim(window)
    elif supplied_xlim is not None:
        ax.set_xlim(supplied_xlim)

    if req_ylim is not None:
        ax.set_ylim(req_ylim)
    elif created_axes:
        upper = max_density * 1.08 if max_density > 0.0 else 1.0
        ax.set_ylim(0.0, upper)
    elif supplied_ylim is not None:
        ax.set_ylim(supplied_ylim)

    if created_axes:
        ax.set_title("Response Rates of Two Clusters")
        ax.set_xlabel("Response Rate")
        ax.set_ylabel("Density")
    elif supplied_labels is not None:
        ax.set_xlabel(supplied_labels[0])
        ax.set_ylabel(supplied_labels[1])
        ax.set_title(supplied_labels[2])

    if cluster_densities or prior_curves:
        ax.legend(loc="upper right", fontsize=8)
    return ax


def plot_bacis_stage2_posteriors(
    result: BaCISFit | BaCISOneTrialResult | BaCISStudy,
    *,
    observed_rates: ArrayLike | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    points: int = 512,
    axes: tuple[Axes, Axes] | None = None,
    labels: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    cluster_labels: Sequence[str] = ("Low cluster", "High cluster"),
    cluster_colors: Sequence[str] | None = None,
    show_markers: bool = True,
    show_prior: bool = False,
    phi_low: float | None = None,
    phi_high: float | None = None,
    mean_precision: float | None = None,
    prior_color: str | None = None,
) -> tuple[Axes, Axes]:
    """Draw both BaCIS Stage-2 posterior density panels side by side.

    Matches the ``par(mfrow = c(1, 2))`` layout of ``bacistool/R/internal.R``
    L361-426, returning ``(groups_ax, clusters_ax)``.
    """
    _unwrap_fit(result)
    _check_points(points)
    _check_bounds(xlim, "xlim")
    _check_bounds(ylim, "ylim")

    if axes is None:
        plt = _import_pyplot()
        _, grid_axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        ax_groups, ax_clusters = grid_axes[0], grid_axes[1]
        # Set default titles/labels when we created the figure.
        ax_groups.set_title("Response Rates of All Groups")
        ax_groups.set_xlabel("Response Rate")
        ax_groups.set_ylabel("Density")
        ax_clusters.set_title("Response Rates of Two Clusters")
        ax_clusters.set_xlabel("Response Rate")
        ax_clusters.set_ylabel("Density")
        # Let inner plotters autoscale limits by passing fresh axes via direct creation?
        # Compute limits explicitly so our newly created axes are cleanly scaled.
        plot_bacis_group_response_posterior(
            result,
            observed_rates=observed_rates,
            xlim=xlim,
            ylim=ylim,
            points=points,
            ax=ax_groups,
            labels=labels,
            colors=colors,
            show_markers=show_markers,
        )
        plot_bacis_cluster_response_posterior(
            result,
            xlim=xlim,
            ylim=ylim,
            points=points,
            ax=ax_clusters,
            cluster_labels=cluster_labels,
            cluster_colors=cluster_colors,
            show_prior=show_prior,
            phi_low=phi_low,
            phi_high=phi_high,
            mean_precision=mean_precision,
            prior_color=prior_color,
        )
        if xlim is None:
            _, inferred_obs, _ = _unwrap_fit(result)
            obs_arr = (
                finite(observed_rates, "observed_rates")
                if observed_rates is not None
                else inferred_obs
            )
            default_window = _default_xlim(obs_arr)
            ax_groups.set_xlim(default_window)
            ax_clusters.set_xlim(default_window)
        if ylim is None:
            for panel in (ax_groups, ax_clusters):
                panel.relim()
                panel.autoscale_view(scalex=False, scaley=True)
                _, top = panel.get_ylim()
                panel.set_ylim(0.0, max(top * 1.05, 1e-6))
        return (ax_groups, ax_clusters)

    if len(axes) != 2:
        raise ValueError("axes must be a pair (groups_ax, clusters_ax)")
    ax_groups, ax_clusters = axes
    plot_bacis_group_response_posterior(
        result,
        observed_rates=observed_rates,
        xlim=xlim,
        ylim=ylim,
        points=points,
        ax=ax_groups,
        labels=labels,
        colors=colors,
        show_markers=show_markers,
    )
    plot_bacis_cluster_response_posterior(
        result,
        xlim=xlim,
        ylim=ylim,
        points=points,
        ax=ax_clusters,
        cluster_labels=cluster_labels,
        cluster_colors=cluster_colors,
        show_prior=show_prior,
        phi_low=phi_low,
        phi_high=phi_high,
        mean_precision=mean_precision,
        prior_color=prior_color,
    )
    return (ax_groups, ax_clusters)
