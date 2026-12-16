"""Parametric (lambda, gamma) cutoff rules and automatic calibration for binary rBOP2.

Recovers the two-arm BOP2 parametric stopping boundary curves, allocation-ratio
splitting rules, compact boundary table formatting, and native (lambda, gamma)
calibration grids from Zhao et al. (2022) and the official rBOP2 v1.1.1.0 source
(Figshare DOI 10.6084/m9.figshare.19329384).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from ._cdflib import _freeze
from ._validation import finite, scalar
from .rbop2_binary import (
    Rbop2BinaryDesign,
    _kernel,
    _prior,
    rbop2_binary_design,
)
from .rbop2_calibration import _decision_probability, _freeze_bool, _state_work, _surface

MonitoringMode = Literal["futility", "superiority_and_futility"]
GridPreset = Literal["shiny", "script"]


def _validate_monitoring(monitoring: str) -> MonitoringMode:
    mode = str(monitoring).lower()
    if mode not in ("futility", "superiority_and_futility"):
        raise ValueError("monitoring must be 'futility' or 'superiority_and_futility'")
    return cast(MonitoringMode, mode)


def rbop2_arm_looks(total_looks: ArrayLike, allocation_ratio: float = 1.0) -> np.ndarray:
    """Split cumulative total look sizes into exact integer [experimental, control] arm sizes.

    Matches the native rBOP2 Shiny validation rule: ``allocation_ratio`` is the
    experimental-to-control ratio ``r > 0``, and every cumulative look ``n`` must
    split cleanly into exact positive integers ``n_control = n / (1 + r)`` and
    ``n_experimental = n - n_control = r * n_control`` without implicit rounding.
    """
    raw = np.asarray(total_looks)
    if np.iscomplexobj(raw) or raw.dtype.kind == "b":
        raise ValueError("total_looks must contain positive integers")
    totals = finite(raw, "total_looks")
    if totals.ndim != 1 or not 1 <= totals.size <= 200 or np.any(totals != np.floor(totals)):
        raise ValueError("total_looks must be a 1D sequence of 1..200 integers")
    if np.any(totals < 2) or np.any(np.diff(totals) <= 0):
        raise ValueError("total_looks must be strictly increasing integers >= 2")
    ratio = scalar(allocation_ratio, "allocation_ratio")
    if ratio <= 0:
        raise ValueError("allocation_ratio must be strictly positive")

    n_control_float = totals / (1.0 + ratio)
    n_control = np.rint(n_control_float).astype(np.int64)
    n_total = totals.astype(np.int64)
    n_experimental = n_total - n_control
    if (
        np.any(np.abs(n_control_float - n_control) > 1e-9 * np.maximum(1.0, n_total))
        or np.any(np.abs(n_experimental - n_control * ratio) > 1e-9 * np.maximum(1.0, n_total))
        or np.any(n_control < 1)
        or np.any(n_experimental < 1)
        or np.any(n_control > 200)
        or np.any(n_experimental > 200)
    ):
        raise ValueError(
            "allocation_ratio must yield exact integer arm sizes in [1, 200] at every look"
        )
    if np.any(np.diff(n_experimental) <= 0) or np.any(np.diff(n_control) <= 0):
        raise ValueError("per-arm look sizes must be strictly increasing")
    return _freeze(np.column_stack((n_experimental, n_control)))


def rbop2_beta_prior(
    experimental_mean: float,
    control_mean: float,
    *,
    experimental_ess: float = 1.0,
    control_ess: float = 1.0,
) -> np.ndarray:
    """Build explicit (2, 2) Beta prior shapes [experimental, control] from mean and ESS."""
    pe = scalar(experimental_mean, "experimental_mean")
    pc = scalar(control_mean, "control_mean")
    ne = scalar(experimental_ess, "experimental_ess")
    nc = scalar(control_ess, "control_ess")
    if not (0 < pe < 1 and 0 < pc < 1):
        raise ValueError("prior means must lie strictly in (0, 1)")
    if ne <= 0 or nc <= 0:
        raise ValueError("prior effective sample sizes must be strictly positive")
    return _freeze(np.array([[pe * ne, (1.0 - pe) * ne], [pc * nc, (1.0 - pc) * nc]]))


def _total_look_sizes(looks: ArrayLike) -> np.ndarray:
    raw = np.asarray(looks)
    if np.iscomplexobj(raw) or raw.dtype.kind == "b":
        raise ValueError("looks must contain positive integers")
    arr = finite(raw, "looks")
    if arr.ndim == 1:
        totals = arr
    elif arr.ndim == 2 and arr.shape[1] == 2:
        if np.any(arr < 1) or np.any(arr != np.floor(arr)):
            raise ValueError("looks must contain positive integer arm sizes")
        if np.any(np.diff(arr[:, 0]) <= 0) or np.any(np.diff(arr[:, 1]) <= 0):
            raise ValueError("per-arm look sizes must be strictly increasing")
        totals = arr[:, 0] + arr[:, 1]
    else:
        raise ValueError("looks must be a 1D total-size vector or Kx2 [experimental, control]")
    if not 1 <= totals.size <= 200 or np.any(totals < 1) or np.any(totals != np.floor(totals)):
        raise ValueError("looks must contain 1..200 positive integer sizes")
    if np.any(np.diff(totals) <= 0):
        raise ValueError("look sizes must be strictly increasing")
    return totals.astype(np.int64)


@dataclass(frozen=True)
class Rbop2ParametricCutoffs:
    """Parametric (lambda, gamma) lower and upper posterior probability cutoffs."""

    lam: float
    gamma: float
    monitoring: MonitoringMode
    information_fraction: np.ndarray
    lower_cutoffs: np.ndarray
    upper_cutoffs: np.ndarray


def rbop2_parametric_cutoffs(
    looks: ArrayLike,
    *,
    lam: float,
    gamma: float,
    monitoring: MonitoringMode = "superiority_and_futility",
) -> Rbop2ParametricCutoffs:
    """Compute rBOP2 lower and upper stopping cutoffs for declared look sizes.

    Uses the recovered Zhao et al. (2022) / rBOP2 v1.1.1.0 parametric rules:
    ``P_L(n_l) = lam * (n_l / N) ** gamma`` for futility/toxicity stopping, and
    ``P_U(n_l) = 2 * Phi(Z_{(1 + lam) / 2} / sqrt(n_l / N)) - 1`` for early
    superiority stopping when ``monitoring == 'superiority_and_futility'``.
    Under ``monitoring == 'futility'``, interim upper cutoffs are ``1.0`` (no
    early superiority stopping) and the final cutoff equals ``lam``.
    """
    mode = _validate_monitoring(monitoring)
    lam_val = scalar(lam, "lam")
    gamma_val = scalar(gamma, "gamma")
    if not 0 < lam_val < 1:
        raise ValueError("lam must lie strictly in (0, 1)")
    if gamma_val <= 0:
        raise ValueError("gamma must be strictly positive")
    totals = _total_look_sizes(looks)
    info = totals.astype(np.float64) / float(totals[-1])
    lower = lam_val * np.power(info, gamma_val)
    lower[-1] = lam_val
    if mode == "futility":
        upper = np.ones_like(lower)
        upper[-1] = lam_val
    else:
        z_crit = float(norm.ppf(0.5 + lam_val / 2.0))
        upper = np.empty_like(lower)
        if totals.size > 1:
            upper[:-1] = 2.0 * norm.cdf(z_crit / np.sqrt(info[:-1])) - 1.0
            upper[:-1] = np.clip(upper[:-1], lower[:-1], 1.0)
        upper[-1] = lam_val
    return Rbop2ParametricCutoffs(
        lam=lam_val,
        gamma=gamma_val,
        monitoring=mode,
        information_fraction=_freeze(info),
        lower_cutoffs=_freeze(lower),
        upper_cutoffs=_freeze(upper),
    )


def _unique_sorted(values: np.ndarray) -> np.ndarray:
    rounded = np.round(values, 12)
    unique = np.unique(rounded)
    return _freeze(unique.astype(np.float64))


def rbop2_native_grid(
    *, alpha: float = 0.1, preset: GridPreset = "shiny"
) -> tuple[np.ndarray, np.ndarray]:
    """Return the recovered native (lambda, gamma) calibration search grid.

    ``preset='shiny'`` matches the four Shiny endpoint modules (``EndPt_*.R``):
    44 ``lambda`` candidates and 21 ``gamma`` candidates
    ``log(seq(0.7, 0.5, by=-0.01)) / log(0.5)``.

    ``preset='script'`` matches the standalone ``rBOP2()`` function in
    ``Boundary.R``: ``alpha``-adaptive ``lambda`` candidates and 5 ``gamma``
    candidates ``log(seq(0.7, 0.5, by=-0.05)) / log(0.5)``.
    """
    alpha_val = scalar(alpha, "alpha")
    if not 0 < alpha_val < 1:
        raise ValueError("alpha must lie strictly in (0, 1)")
    preset_key = str(preset).lower()
    if preset_key == "shiny":
        lam_parts = (
            np.round(np.arange(0.5, 0.975 + 1e-12, 0.025), 12),
            np.round(np.arange(0.90, 0.99 + 1e-12, 0.01), 12),
            np.round(np.arange(0.80, 0.90 + 1e-12, 0.005), 12),
        )
        lam_grid = _unique_sorted(np.concatenate(lam_parts))
        gamma_base = np.round(np.arange(0.70, 0.50 - 1e-12, -0.01), 12)
        gamma_grid = _freeze(np.log(gamma_base) / np.log(0.5))
        return lam_grid, gamma_grid
    if preset_key == "script":
        adaptive = np.arange(0.9 - alpha_val, 1.0 - alpha_val + 1e-12, 0.005)
        adaptive = adaptive[(adaptive > 0.0) & (adaptive < 1.0)]
        lam_parts = (
            np.round(np.arange(0.5, 0.95 + 1e-12, 0.025), 12),
            np.round(np.arange(0.90, 0.99 + 1e-12, 0.01), 12),
            np.round(adaptive, 12),
        )
        lam_grid = _unique_sorted(np.concatenate(lam_parts))
        gamma_base = np.round(np.arange(0.70, 0.50 - 1e-12, -0.05), 12)
        gamma_grid = _freeze(np.log(gamma_base) / np.log(0.5))
        return lam_grid, gamma_grid
    raise ValueError("preset must be 'shiny' or 'script'")


@dataclass(frozen=True)
class Rbop2BoundaryRow:
    """Compact stopping-boundary row matching the rBOP2 ``tablebd()`` display format."""

    look: int
    n_experimental: int
    n_control: int
    control_events_min: int
    control_events_max: int
    futility_diff_cutoff: int | None
    superiority_diff_cutoff: int | None


def _compact_rows_from_masks(
    looks: np.ndarray,
    masks: tuple[tuple[np.ndarray, np.ndarray], ...],
    *,
    endpoint: str,
    monitoring: MonitoringMode,
    allow_interim_superiority: bool = True,
) -> tuple[Rbop2BoundaryRow, ...]:
    rows: list[Rbop2BoundaryRow] = []
    n_looks = len(looks)
    for idx, (ne0, nc0) in enumerate(looks):
        ne, nc = int(ne0), int(nc0)
        futile_mask, superior_mask = masks[idx]
        is_final = idx == n_looks - 1
        show_sup = (
            allow_interim_superiority and monitoring == "superiority_and_futility"
        ) or is_final

        per_c: list[tuple[int | None, int | None]] = []
        for c in range(nc + 1):
            f_idx = np.flatnonzero(futile_mask[:, c])
            s_idx = np.flatnonzero(superior_mask[:, c])
            if endpoint == "efficacy":
                f_diff = int(f_idx[-1]) - c if f_idx.size else None
                s_diff = (int(s_idx[0]) - c if s_idx.size else None) if show_sup else None
            else:
                f_diff = int(f_idx[0]) - c if f_idx.size else None
                s_diff = (int(s_idx[-1]) - c if s_idx.size else None) if show_sup else None
            per_c.append((f_diff, s_diff))

        start = 0
        for c in range(1, nc + 1):
            if per_c[c] != per_c[start]:
                rows.append(
                    Rbop2BoundaryRow(
                        look=idx + 1,
                        n_experimental=ne,
                        n_control=nc,
                        control_events_min=start,
                        control_events_max=c - 1,
                        futility_diff_cutoff=per_c[start][0],
                        superiority_diff_cutoff=per_c[start][1],
                    )
                )
                start = c
        rows.append(
            Rbop2BoundaryRow(
                look=idx + 1,
                n_experimental=ne,
                n_control=nc,
                control_events_min=start,
                control_events_max=nc,
                futility_diff_cutoff=per_c[start][0],
                superiority_diff_cutoff=per_c[start][1],
            )
        )
    return tuple(rows)


def rbop2_compact_boundary_table(
    design: Rbop2BinaryDesign,
    *,
    monitoring: MonitoringMode = "superiority_and_futility",
) -> tuple[Rbop2BoundaryRow, ...]:
    """Summarize binary rBOP2 stopping boundaries as ``experimental - control`` cutoffs.

    For efficacy, futility stops when ``x_E - x_C <= futility_diff_cutoff`` and
    superiority stops when ``x_E - x_C >= superiority_diff_cutoff``. For toxicity,
    toxicity stopping occurs when ``x_E - x_C >= futility_diff_cutoff`` and
    superiority stops when ``x_E - x_C <= superiority_diff_cutoff``. ``None``
    corresponds to ``"Never"`` in the Shiny display.
    """
    if not isinstance(design, Rbop2BinaryDesign):
        raise TypeError("design must be an Rbop2BinaryDesign")
    mode = _validate_monitoring(monitoring)
    return _compact_rows_from_masks(
        design.looks,
        design._tables(),
        endpoint=design.endpoint,
        monitoring=mode,
    )


def _precompute_kernels(
    looks: np.ndarray, pe: float, pc: float
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    kernels = []
    old_e = old_c = 0
    for ne0, nc0 in looks:
        ne, nc = int(ne0), int(nc0)
        kernels.append((_kernel(old_e, ne, pe), _kernel(old_c, nc, pc).T))
        old_e, old_c = ne, nc
    return tuple(kernels)


def _oc_with_kernels(
    looks: np.ndarray,
    kernels: tuple[tuple[np.ndarray, np.ndarray], ...],
    tables: tuple[tuple[np.ndarray, np.ndarray], ...],
    *,
    monitoring: MonitoringMode,
) -> tuple[float, float]:
    alive = np.ones((1, 1))
    n_looks = len(looks)
    positive = 0.0
    expected_total = 0.0
    for idx, (ne0, nc0) in enumerate(looks):
        ne, nc = int(ne0), int(nc0)
        ke, kc_t = kernels[idx]
        current = ke @ alive @ kc_t
        futile, superior = tables[idx]
        if idx == n_looks - 1:
            reached = float(current.sum())
            positive += float(current[superior].sum())
            expected_total += (ne + nc) * reached
        else:
            if monitoring == "futility":
                stopped_mask = futile
            else:
                positive += float(current[superior].sum())
                stopped_mask = futile | superior
            stopped = float(current[stopped_mask].sum())
            expected_total += (ne + nc) * stopped
            alive = current
            alive[stopped_mask] = 0.0
    return positive, expected_total


def _validate_grid_1d(
    value: ArrayLike, name: str, *, upper_bound: float | None = None
) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype.kind == "b":
        raise ValueError(f"{name} must contain real numbers")
    arr = finite(raw, name)
    if arr.ndim != 1 or not 1 <= arr.size <= 500:
        raise ValueError(f"{name} must be a 1D array with 1..500 values")
    if np.any(arr <= 0):
        raise ValueError(f"{name} values must be strictly positive")
    if upper_bound is not None and np.any(arr >= upper_bound):
        raise ValueError(f"{name} values must be strictly less than {upper_bound}")
    return _freeze(arr.astype(np.float64))


@dataclass(frozen=True)
class Rbop2BinaryParametricCalibration:
    """Results of automatic exact parametric (lambda, gamma) calibration."""

    endpoint: str
    monitoring: MonitoringMode
    margin: float
    alpha: float
    looks: np.ndarray
    calibration_prior: np.ndarray
    analysis_prior: np.ndarray
    null_rates: tuple[float, float]
    alternative_rates: tuple[float, float]
    lam_grid: np.ndarray
    gamma_grid: np.ndarray
    selected_lam: float | None
    selected_gamma: float | None
    selected_cutoffs: Rbop2ParametricCutoffs | None
    selected_design: Rbop2BinaryDesign | None
    feasible: np.ndarray
    calibration_type_i_error: np.ndarray
    calibration_power: np.ndarray
    calibration_expected_null_sample_size: np.ndarray
    calibration_expected_alt_sample_size: np.ndarray
    analysis_type_i_error: np.ndarray
    analysis_power: np.ndarray
    analysis_expected_null_sample_size: np.ndarray
    analysis_expected_alt_sample_size: np.ndarray
    max_posterior_probability_error: float


def _fast_tables(
    design: Rbop2BinaryDesign,
    probabilities: tuple[np.ndarray, ...],
    errors: tuple[np.ndarray, ...],
    exact: dict[tuple[int, int, int], Fraction],
    refined: dict[tuple[int, int, int], tuple[float, float]],
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    result: list[tuple[np.ndarray, np.ndarray]] = []
    for idx in range(len(design.looks)):
        p = probabilities[idx]
        err = errors[idx]
        lower, upper = float(design.lower_cutoffs[idx]), float(design.upper_cutoffs[idx])
        check_lower = not (lower == 0.0 and design.margin < 1.0)
        check_upper = not (upper == 1.0 and design.margin > -1.0)
        futile = (p < lower) if check_lower else np.zeros(p.shape, dtype=bool)
        superior = (p >= upper) if check_upper else np.zeros(p.shape, dtype=bool)
        near = np.zeros(p.shape, dtype=bool)
        if check_lower:
            near |= (err > 0) & (np.abs(p - lower) <= err)
        if check_upper:
            near |= (err > 0) & (np.abs(p - upper) <= err)
        if np.any(near):
            for e, c in np.argwhere(near):
                p_val, _, exact_val = _decision_probability(
                    design,
                    probabilities,
                    errors,
                    exact,
                    refined,
                    idx,
                    int(e),
                    int(c),
                )
                if exact_val is None:
                    futile[e, c] = check_lower and p_val < lower
                    superior[e, c] = check_upper and p_val >= upper
                else:
                    futile[e, c] = check_lower and exact_val < Fraction(str(lower))
                    superior[e, c] = check_upper and exact_val >= Fraction(str(upper))
        result.append((futile, superior))
    return tuple(result)


def calibrate_rbop2_binary_parametric(
    looks: ArrayLike,
    *,
    calibration_prior: ArrayLike,
    endpoint: str,
    control_rate: float,
    alternative_experimental_rate: float,
    margin: float = 0.0,
    null_experimental_rate: float | None = None,
    alpha: float = 0.1,
    monitoring: MonitoringMode = "superiority_and_futility",
    analysis_prior: ArrayLike | None = None,
    lam_grid: ArrayLike | None = None,
    gamma_grid: ArrayLike | None = None,
    grid_preset: GridPreset = "shiny",
    absolute_tolerance: float = 1e-9,
    max_work: int = 1_000_000_000,
) -> Rbop2BinaryParametricCalibration:
    """Calibrate binary rBOP2 parametric ``(lam, gamma)`` cutoffs by exact DP.

    Maximizes power under ``(alternative_experimental_rate, control_rate)``
    subject to ``calibration_type_i_error <= alpha`` under
    ``(null_experimental_rate, control_rate)``. When ``null_experimental_rate``
    is omitted, it uses the boundary null ``control_rate + margin`` for efficacy
    and ``control_rate - margin`` for toxicity (correcting a missing sign flip
    in the upstream ``Bintox`` grid search for nonzero margins).

    Ties in power prefer smaller expected total sample size under the
    calibration null, then earlier ``(lam, gamma)`` grid index.
    """
    ep = str(endpoint).lower()
    if ep not in ("efficacy", "toxicity"):
        raise ValueError("endpoint must be 'efficacy' or 'toxicity'")
    mode = _validate_monitoring(monitoring)
    delta = scalar(margin, "margin")
    if not -1.0 <= delta <= 1.0:
        raise ValueError("margin must lie in [-1, 1]")
    pc = scalar(control_rate, "control_rate")
    pe_alt = scalar(alternative_experimental_rate, "alternative_experimental_rate")
    if not (0.0 <= pc <= 1.0 and 0.0 <= pe_alt <= 1.0):
        raise ValueError("rates must lie in [0, 1]")
    if null_experimental_rate is None:
        pe_null = pc + delta if ep == "efficacy" else pc - delta
    else:
        pe_null = scalar(null_experimental_rate, "null_experimental_rate")
    if not 0.0 <= pe_null <= 1.0:
        raise ValueError(
            "null experimental rate lies outside [0, 1]; check control_rate and margin"
        )
    alpha_val = scalar(alpha, "alpha")
    if not 0.0 < alpha_val < 1.0:
        raise ValueError("alpha must lie strictly in (0, 1)")
    budget = scalar(max_work, "max_work")
    if int(budget) != budget or budget < 1:
        raise ValueError("max_work must be a positive integer")

    cal_prior = _prior(calibration_prior)
    ana_prior = cal_prior if analysis_prior is None else _prior(analysis_prior)

    default_lam, default_gamma = rbop2_native_grid(alpha=alpha_val, preset=grid_preset)
    lams = (
        default_lam
        if lam_grid is None
        else _validate_grid_1d(lam_grid, "lam_grid", upper_bound=1.0)
    )
    gammas = default_gamma if gamma_grid is None else _validate_grid_1d(gamma_grid, "gamma_grid")

    sample_cutoffs = rbop2_parametric_cutoffs(
        looks, lam=float(lams[0]), gamma=float(gammas[0]), monitoring=mode
    )
    template = rbop2_binary_design(
        looks,
        prior=cal_prior,
        endpoint=ep,
        margin=delta,
        lower_cutoffs=sample_cutoffs.lower_cutoffs,
        upper_cutoffs=sample_cutoffs.upper_cutoffs,
        absolute_tolerance=absolute_tolerance,
    )
    states, transition_work = _state_work(template.looks)
    n_candidates = int(lams.size * gammas.size)
    n_priors = 1 if np.array_equal(cal_prior, ana_prior) else 2
    estimated_work = 2 * n_priors * states + n_candidates * n_priors * (
        states + 2 * transition_work
    )
    if estimated_work > budget:
        raise ValueError(
            f"parametric calibration work ({estimated_work}) exceeds max_work={int(budget)}"
        )

    cal_surface = _surface(template)
    max_err = max(float(np.max(x)) for x in cal_surface[1])
    ana_surface = cal_surface
    if n_priors == 2:
        ana_template = rbop2_binary_design(
            template.looks,
            prior=ana_prior,
            endpoint=ep,
            margin=delta,
            lower_cutoffs=sample_cutoffs.lower_cutoffs,
            upper_cutoffs=sample_cutoffs.upper_cutoffs,
            absolute_tolerance=absolute_tolerance,
        )
        ana_surface = _surface(ana_template)
        max_err = max(max_err, *(float(np.max(x)) for x in ana_surface[1]))

    null_kernels = _precompute_kernels(template.looks, pe_null, pc)
    alt_kernels = _precompute_kernels(template.looks, pe_alt, pc)

    shape = (lams.size, gammas.size)
    feasible = np.zeros(shape, dtype=bool)
    cal_t1 = np.empty(shape, dtype=np.float64)
    cal_pwr = np.empty(shape, dtype=np.float64)
    cal_en_null = np.empty(shape, dtype=np.float64)
    cal_en_alt = np.empty(shape, dtype=np.float64)
    ana_t1 = np.empty(shape, dtype=np.float64)
    ana_pwr = np.empty(shape, dtype=np.float64)
    ana_en_null = np.empty(shape, dtype=np.float64)
    ana_en_alt = np.empty(shape, dtype=np.float64)

    best_key: tuple[float, float, int, int] | None = None
    best_pair: tuple[int, int] | None = None

    totals = template.looks[:, 0] + template.looks[:, 1]
    info = totals.astype(np.float64) / float(totals[-1])
    sqrt_info_interim = np.sqrt(info[:-1]) if totals.size > 1 else np.empty(0, dtype=np.float64)
    z_crits = norm.ppf(0.5 + lams / 2.0) if mode != "futility" else None
    n_looks = totals.size
    cal_prior_frozen = template.prior
    ana_prior_frozen = _freeze(ana_prior) if n_priors == 2 else cal_prior_frozen

    for i, lam_val in enumerate(lams):
        lam_f = float(lam_val)
        if mode == "futility":
            upper_base = np.ones(n_looks, dtype=np.float64)
            upper_base[-1] = lam_f
        else:
            assert z_crits is not None
            upper_base = np.empty(n_looks, dtype=np.float64)
            if n_looks > 1:
                upper_base[:-1] = 2.0 * norm.cdf(float(z_crits[i]) / sqrt_info_interim) - 1.0
            upper_base[-1] = lam_f
        for j, gamma_val in enumerate(gammas):
            lower = lam_f * np.power(info, float(gamma_val))
            lower[-1] = lam_f
            if mode == "futility":
                upper = upper_base
            else:
                upper = upper_base.copy()
                if n_looks > 1:
                    upper[:-1] = np.clip(upper[:-1], lower[:-1], 1.0)
            cal_design = Rbop2BinaryDesign(
                template.looks,
                cal_prior_frozen,
                ep,
                delta,
                lower,
                upper,
                absolute_tolerance,
            )
            cal_tabs = _fast_tables(cal_design, *cal_surface)
            t1, en0 = _oc_with_kernels(template.looks, null_kernels, cal_tabs, monitoring=mode)
            pwr, en1 = _oc_with_kernels(template.looks, alt_kernels, cal_tabs, monitoring=mode)
            cal_t1[i, j] = t1
            cal_pwr[i, j] = pwr
            cal_en_null[i, j] = en0
            cal_en_alt[i, j] = en1
            is_feas = t1 <= alpha_val
            feasible[i, j] = is_feas

            if n_priors == 1:
                ana_t1[i, j], ana_pwr[i, j] = t1, pwr
                ana_en_null[i, j], ana_en_alt[i, j] = en0, en1
            else:
                ana_design = Rbop2BinaryDesign(
                    template.looks,
                    ana_prior_frozen,
                    ep,
                    delta,
                    lower,
                    upper,
                    absolute_tolerance,
                )
                ana_tabs = _fast_tables(ana_design, *ana_surface)
                at1, aen0 = _oc_with_kernels(
                    template.looks, null_kernels, ana_tabs, monitoring=mode
                )
                apwr, aen1 = _oc_with_kernels(
                    template.looks, alt_kernels, ana_tabs, monitoring=mode
                )
                ana_t1[i, j], ana_pwr[i, j] = at1, apwr
                ana_en_null[i, j], ana_en_alt[i, j] = aen0, aen1

            if is_feas:
                candidate_key = (-pwr, en0, i, j)
                if best_key is None or candidate_key < best_key:
                    best_key = candidate_key
                    best_pair = (i, j)

    selected_lam: float | None = None
    selected_gamma: float | None = None
    best_cutoffs: Rbop2ParametricCutoffs | None = None
    selected_design: Rbop2BinaryDesign | None = None
    if best_pair is not None:
        bi, bj = best_pair
        selected_lam = float(lams[bi])
        selected_gamma = float(gammas[bj])
        best_cutoffs = rbop2_parametric_cutoffs(
            template.looks, lam=selected_lam, gamma=selected_gamma, monitoring=mode
        )
        selected_design = rbop2_binary_design(
            template.looks,
            prior=ana_prior,
            endpoint=ep,
            margin=delta,
            lower_cutoffs=best_cutoffs.lower_cutoffs,
            upper_cutoffs=best_cutoffs.upper_cutoffs,
            absolute_tolerance=absolute_tolerance,
        )

    return Rbop2BinaryParametricCalibration(
        endpoint=ep,
        monitoring=mode,
        margin=delta,
        alpha=alpha_val,
        looks=template.looks,
        calibration_prior=_freeze(cal_prior),
        analysis_prior=_freeze(ana_prior),
        null_rates=(pe_null, pc),
        alternative_rates=(pe_alt, pc),
        lam_grid=lams,
        gamma_grid=gammas,
        selected_lam=selected_lam,
        selected_gamma=selected_gamma,
        selected_cutoffs=best_cutoffs,
        selected_design=selected_design,
        feasible=_freeze_bool(feasible),
        calibration_type_i_error=_freeze(cal_t1),
        calibration_power=_freeze(cal_pwr),
        calibration_expected_null_sample_size=_freeze(cal_en_null),
        calibration_expected_alt_sample_size=_freeze(cal_en_alt),
        analysis_type_i_error=_freeze(ana_t1),
        analysis_power=_freeze(ana_pwr),
        analysis_expected_null_sample_size=_freeze(ana_en_null),
        analysis_expected_alt_sample_size=_freeze(ana_en_alt),
        max_posterior_probability_error=max_err,
    )
