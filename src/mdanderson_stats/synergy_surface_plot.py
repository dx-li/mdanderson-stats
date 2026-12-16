"""Semiparametric response surface, contour, and additivity-departure figures.

Plots the Kong and Lee (2008) semiparametric response surface on the caller's
transformed scale ``Y = g(E)``. Optional bootstrap panels display descriptive
draw mean and ordinary sample SD (``ddof=1``), never confidence intervals,
because the primary source's pointwise CI SD centering and denominator remain
unverified. Matplotlib is imported lazily when a figure is constructed.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray
from .synergy_surface import SynergySurfaceFit, predict_synergy_surface
from .synergy_surface_bootstrap import SynergySurfaceBootstrap
from .wfmm_model import _finite_real


def _validate_resolution(resolution: int) -> int:
    if (
        isinstance(resolution, (bool, np.bool_))
        or not isinstance(resolution, (int, np.integer))
        or not 10 <= int(resolution) <= 150
    ):
        raise ValueError("resolution must be an integer from 10 to 150")
    return int(resolution)


def _validate_contour_levels(contour_levels: int | ArrayLike) -> int | FloatArray:
    if isinstance(contour_levels, (bool, np.bool_)):
        raise ValueError("contour_levels must be an integer in [2,30] or increasing values")
    if isinstance(contour_levels, (int, np.integer)):
        count = int(contour_levels)
        if not 2 <= count <= 30:
            raise ValueError("integer contour_levels must lie in [2, 30]")
        return count
    levels = _finite_real(contour_levels, "contour_levels")
    if levels.ndim != 1 or not 2 <= levels.size <= 30 or np.any(np.diff(levels) <= 0.0):
        raise ValueError("contour_levels must contain 2 to 30 strictly increasing finite values")
    return levels


def _validate_view_angle(value: float, name: str, low: float, high: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite scalar in [{low}, {high}]")
    angle = float(_finite_real(value, name))
    if not low <= angle <= high:
        raise ValueError(f"{name} must lie in [{low}, {high}]")
    return angle


def _evaluate_grid(
    fit: SynergySurfaceFit, resolution: int
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    d1_max = float(np.max(fit.knots[:, 0]))
    d2_max = float(np.max(fit.knots[:, 1]))
    if d1_max <= 0.0 or d2_max <= 0.0:
        raise ValueError("surface fit requires positive maximum doses for both drugs")
    x = np.linspace(0.0, d1_max, resolution)
    y = np.linspace(0.0, d2_max, resolution)
    xx, yy = np.meshgrid(x, y)
    if fit.baseline == "raw":
        pred = predict_synergy_surface(fit, xx, yy)
        return x, y, np.asarray(pred.response, dtype=float), np.asarray(pred.surface, dtype=float)
    # Log-dose baseline is undefined at (0, 0); mask only that origin without guessing an offset.
    valid = ~((xx == 0.0) & (yy == 0.0))
    pred = predict_synergy_surface(fit, xx[valid], yy[valid])
    response = np.full(xx.shape, np.nan, dtype=float)
    surface = np.full(xx.shape, np.nan, dtype=float)
    response[valid] = pred.response
    surface[valid] = pred.surface
    return x, y, response, surface


def _check_matching_bootstrap(fit: SynergySurfaceFit, bootstrap: SynergySurfaceBootstrap) -> None:
    if not isinstance(bootstrap, SynergySurfaceBootstrap):
        raise ValueError("bootstrap must be a SynergySurfaceBootstrap")
    other = bootstrap.fit
    if (
        other.baseline != fit.baseline
        or other.knots.shape != fit.knots.shape
        or not np.allclose(other.knots, fit.knots, rtol=0.0, atol=1e-12)
        or not np.allclose(other.dose_scale, fit.dose_scale, rtol=0.0, atol=1e-12)
        or not np.isclose(other.response_scale, fit.response_scale, rtol=0.0, atol=1e-12)
        or other.fitted_surface.shape != fit.fitted_surface.shape
        or not np.allclose(other.fitted_surface, fit.fitted_surface, rtol=1e-12, atol=1e-12)
    ):
        raise ValueError("bootstrap.fit must match the supplied SynergySurfaceFit")


def _draw_departure_contour(
    ax,
    x: FloatArray,
    y: FloatArray,
    departure: FloatArray,
    knots: FloatArray,
    contour_levels: int | FloatArray,
    *,
    title: str,
):
    finite_vals = departure[np.isfinite(departure)]
    max_abs = float(np.max(np.abs(finite_vals))) if finite_vals.size else 1.0
    if max_abs == 0.0:
        max_abs = 1.0
    if isinstance(contour_levels, int):
        levels = np.linspace(-max_abs, max_abs, contour_levels)
    else:
        levels = contour_levels
    filled = ax.contourf(
        x, y, departure, levels=levels, cmap="RdBu_r", vmin=-max_abs, vmax=max_abs, extend="both"
    )
    lines = ax.contour(x, y, departure, levels=levels, colors="#333333", linewidths=0.6)
    if np.asarray(lines.levels).size:
        ax.clabel(lines, inline=True, fontsize=7, fmt="%g")
    if float(np.nanmin(departure)) < 0.0 < float(np.nanmax(departure)):
        ax.contour(x, y, departure, levels=[0.0], colors="black", linewidths=1.5, linestyles="--")
    ax.scatter(knots[:, 0], knots[:, 1], color="black", s=18, marker="o", zorder=5, label="Knots")
    ax.set(xlabel="Drug 1 dose", ylabel="Drug 2 dose", title=title)
    return filled


def plot_synergy_surface(
    fit: SynergySurfaceFit,
    *,
    resolution: int = 50,
    contour_levels: int | ArrayLike = 10,
    view_elev: float = 28.0,
    view_azim: float = -130.0,
):
    """Plot 3D response surface, 2D response contour, and additivity-departure contour.

    All plotted quantities are on the caller's transformed response scale
    ``Y = g(E)``. For ``baseline='log'``, the undefined ``(0, 0)`` origin is
    masked rather than filled with an assumed offset. The caller owns the
    returned matplotlib ``Figure`` and should close it when finished.
    """
    if not isinstance(fit, SynergySurfaceFit):
        raise ValueError("fit must be a SynergySurfaceFit")
    res = _validate_resolution(resolution)
    levels = _validate_contour_levels(contour_levels)
    elev = _validate_view_angle(view_elev, "view_elev", -90.0, 90.0)
    azim = _validate_view_angle(view_azim, "view_azim", -360.0, 360.0)
    x, y, response, departure = _evaluate_grid(fit, res)
    xx, yy = np.meshgrid(x, y)

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("install mdanderson-stats[plot] for SYNERGY figures") from exc

    figure = plt.figure(figsize=(15, 4.4))
    try:
        ax_surface = figure.add_subplot(1, 3, 1, projection="3d")
        # For log-dose surfaces, drop the single NaN vertex at (0, 0) cleanly via finite z-grid.
        surface_z = np.where(np.isfinite(response), response, np.nan)
        ax_surface.plot_surface(xx, yy, surface_z, cmap="viridis", alpha=0.88, linewidth=0.2)
        ax_surface.view_init(elev=elev, azim=azim)
        ax_surface.set(
            xlabel="Drug 1 dose",
            ylabel="Drug 2 dose",
            zlabel="Transformed response Y",
            title=f"Semiparametric surface ({fit.baseline} baseline)",
        )

        ax_contour = figure.add_subplot(1, 3, 2)
        contour = ax_contour.contour(x, y, response, levels=levels)
        if np.asarray(contour.levels).size:
            ax_contour.clabel(contour, inline=True, fontsize=8, fmt="%g")
        ax_contour.scatter(fit.knots[:, 0], fit.knots[:, 1], color="black", s=18, marker="o")
        ax_contour.set(
            xlabel="Drug 1 dose",
            ylabel="Drug 2 dose",
            title="Predicted response contour (Y)",
        )

        ax_departure = figure.add_subplot(1, 3, 3)
        filled = _draw_departure_contour(
            ax_departure,
            x,
            y,
            departure,
            fit.knots,
            levels,
            title="Additivity departure f(d1, d2)",
        )
        figure.colorbar(filled, ax=ax_departure, label="Departure from additivity")
        figure.tight_layout()
    except BaseException:
        plt.close(figure)
        raise
    return figure


def plot_synergy_surface_departure(
    fit: SynergySurfaceFit,
    *,
    bootstrap: SynergySurfaceBootstrap | None = None,
    resolution: int = 50,
    contour_levels: int | ArrayLike = 10,
):
    """Plot the additivity-departure contour and optional descriptive bootstrap spread.

    When ``bootstrap`` is provided, the second panel shows the original fitted
    departure alongside the bootstrap draw mean and ±1 ordinary sample SD
    (``ddof=1``, draw-mean centered). This is explicitly a descriptive spread
    summary, not a confidence interval, because Kong and Lee's (2008) wild-
    bootstrap pointwise CI SD centering and denominator remain unverified.
    """
    if not isinstance(fit, SynergySurfaceFit):
        raise ValueError("fit must be a SynergySurfaceFit")
    if bootstrap is not None:
        _check_matching_bootstrap(fit, bootstrap)
    res = _validate_resolution(resolution)
    levels = _validate_contour_levels(contour_levels)
    x, y, _, departure = _evaluate_grid(fit, res)

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("install mdanderson-stats[plot] for SYNERGY figures") from exc

    if bootstrap is None:
        figure, ax_left = plt.subplots(1, 1, figsize=(6.2, 4.6))
        ax_right = None
    else:
        figure, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    try:
        filled = _draw_departure_contour(
            ax_left,
            x,
            y,
            departure,
            fit.knots,
            levels,
            title=f"Additivity departure ({fit.baseline} baseline)",
        )
        figure.colorbar(filled, ax=ax_left, label="Departure from additivity")

        if bootstrap is not None and ax_right is not None:
            idx = np.arange(1, bootstrap.original_departure.size + 1)
            ax_right.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
            ax_right.errorbar(
                idx,
                bootstrap.departure_mean,
                yerr=bootstrap.departure_standard_deviation,
                fmt="o",
                capsize=3,
                label="Bootstrap mean ± 1 sample SD (ddof=1, not CI)",
            )
            ax_right.scatter(
                idx,
                bootstrap.original_departure,
                marker="x",
                color="#b30000",
                s=40,
                zorder=5,
                label="Original fitted departure",
            )
            ax_right.set(
                xlabel="Observation index (1-based)",
                ylabel="Spline departure from additivity",
                title=f"Wild-bootstrap spread (B={bootstrap.replicates}; descriptive SD, not CI)",
            )
            ax_right.legend(fontsize=8)
        figure.tight_layout()
    except BaseException:
        plt.close(figure)
        raise
    return figure
