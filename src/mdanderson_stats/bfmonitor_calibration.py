"""Morita (2008) information-based ESS and shape calibration for one-sided iMOM priors.

Implements the prior effective sample size (ESS) definition specified in Zhou,
Lin, & Lee (2021), Section 3.4 (Pharmaceutical Statistics 20:1012-1025; PMC9308506),
following Morita, Thall, & Müller (2008).

For a one-sided inverse-moment (iMOM) prior ``pi(p)`` on ``(p0, 1)`` with
``nu = 2 * k`` and mode ``m`` (where ``tau = (m - p0)**2 * ((2*k+1)/(2*k))**(1/k)``),
let ``mu = E_pi[p]`` be the prior mean and let ``pi_0(p) = Beta(a0*, b0*)`` be the
same-mean large-variance reference prior with ``a0* + b0* = reference_ess``
(default ``1e-4``, matching Zhou et al. Section 3.4) and ``a0* / (a0* + b0*) = mu``.
Under a binomial model ``Y_m ~ Binom(m, p)``, the expected observed Fisher
information evaluated at ``mu`` is ``m / (mu * (1 - mu))``, yielding the
continuous Morita ESS::

    ESS = mu * (1 - mu) * (i(pi(mu)) - i(pi_0(mu))),

where ``i(f(p)) = -d^2/dp^2 log f(p)`` is evaluated analytically at ``p = mu``.

Rounding and live-app provenance
--------------------------------
With ``reference_ess=1e-4`` and ``rounding="nearest_0.01"``,
``calibrate_imom_shape(0.2, 0.4, target_ess)`` reproduces both Zhou et al. (2021)
Table 1 benchmarks:

- ``ESS = 5``  -> ``k = 1.24``, ``nu = 2.48``, ``tau = 0.0526`` (exact ``k ≈ 1.235745``)
- ``ESS = 20`` -> ``k = 2.04``, ``nu = 4.08``, ``tau = 0.0445`` (exact ``k ≈ 2.036773``)

By contrast, the live BFMonitor Shiny application (PID 1027, version 2.0.1.0,
inspected 2026-09-10) displays ``k = 1.25, nu = 2.5, tau = 0.0524`` for
``(p0 = 0.2, mode = 0.4, ESS = 5)``. While ``rounding="nearest_0.05"`` yields
``k = 1.25`` at that point, the live app's internal grid/rounding convention has
not been recovered from source and is kept explicitly separate from the paper's
verified equations.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp as _exp
from math import log as _log
from math import log1p as _log1p
from typing import Literal

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gamma

from ._validation import FloatArray, scalar
from .beta_comparison import _GK21_X, _gk21_scalar_batch
from .imom_prior import IMOMBinaryPrior

RoundingPolicy = Literal["none", "nearest_0.01", "nearest_0.05"]

_MIN_SHAPE = 0.1
_MAX_SHAPE = 100.0
_DEFAULT_REFERENCE_ESS = 1e-4
_ROUNDING_POLICIES = ("none", "nearest_0.01", "nearest_0.05")


@dataclass(frozen=True)
class IMOMMoritaESS:
    """Morita (2008) information-based ESS evaluation for a one-sided iMOM prior."""

    prior: IMOMBinaryPrior
    prior_mean: float
    prior_information: float
    reference_information: float
    fisher_information: float
    reference_ess: float
    ess: float
    nearest_integer_ess: int


@dataclass(frozen=True)
class IMOMShapeCalibration:
    """Calibrated one-sided iMOM prior matching a target Morita (2008) ESS."""

    null_rate: float
    mode: float
    target_ess: float
    reference_ess: float
    rounding: RoundingPolicy
    exact_shape: float
    exact_ess: float
    shape: float
    nu: float
    tau: float
    ess: float
    prior_mean: float
    prior: IMOMBinaryPrior

    @property
    def k(self) -> float:
        """Alias for ``shape`` matching the ``(k, nu, tau)`` notation in Zhou et al. (2021)."""
        return self.shape


_UPPER_U_MIDS = np.array([0.25, 0.75], dtype=np.float64)
_UPPER_U_HALFS = np.array([0.25, 0.25], dtype=np.float64)
_UPPER_U_NODES = _UPPER_U_MIDS[:, None] + _UPPER_U_HALFS[:, None] * _GK21_X[None, :]  # (2, 21)
_UPPER_X_NODES = (1.0 - _UPPER_U_NODES) / _UPPER_U_NODES
_UPPER_JAC = 1.0 / (_UPPER_U_NODES * _UPPER_U_NODES)
_UPPER_LOG1P_X = np.log1p(_UPPER_X_NODES)


def _imom_mean_gap(prior: IMOMBinaryPrior) -> float:
    """Compute ``E_pi[p - p0]`` via exact transformed adaptive quadrature.

    With ``x = (tau / (p - p0)**2)**k - c >= 0`` and ``c = (tau / (1 - p0)**2)**k``,
    ``x`` follows a standard ``Exponential(1)`` distribution and
    ``p - p0 = sqrt(tau) * (x + c)**(-1 / (2*k))``. Hence::

        E_pi[p - p0] = sqrt(tau) * integral_0^inf (x + c)**(-1 / (2*k)) * exp(-x) dx,

    which is mathematically identical to ``integral_{p0}^1 (p - p0) * pi(p) dp``
    while eliminating endpoint singularities and narrow-spike quadrature misses.
    """
    logc, c = prior._constants()
    k = prior.shape
    half_log_tau = 0.5 * prior.log_tau
    inv_2k = 1.0 / (2.0 * k)

    if c == 0.0:
        if k <= 0.5:
            raise ArithmeticError("iMOM prior mean cannot be represented at extreme truncation")
        mean_gap = float(_exp(half_log_tau) * gamma(1.0 - inv_2k))
    elif c < 1.0:
        # Substitute y = x + c = exp(s) on [c, 1] -> s in [k*logc, 0].
        # Combining half_log_tau inside the exponent prevents overflow when k < 0.5.
        s0 = k * logc
        breakpoints = [x for x in (-40.0, -10.0, -2.0) if s0 < x < 0.0]
        one_minus_inv_2k = 1.0 - inv_2k
        base_c = half_log_tau + c
        base_u = half_log_tau - (1.0 - c)

        def lower_integrand(s: float) -> float:
            return _exp(base_c + s * one_minus_inv_2k - _exp(s))

        def upper_integrand(x: float) -> float:
            return _exp(base_u - _log1p(x) * inv_2k - x)

        lower_val, lower_err = quad(
            lower_integrand,
            s0,
            0.0,
            points=breakpoints or None,
            epsabs=1e-14,
            epsrel=1e-13,
            limit=200,
        )
        upper_val, upper_err = quad(
            upper_integrand,
            0.0,
            np.inf,
            epsabs=1e-14,
            epsrel=1e-13,
            limit=200,
        )
        mean_gap = float(lower_val + upper_val)
        if (lower_err + upper_err) > max(1e-11, abs(mean_gap) * 1e-9):
            raise ArithmeticError("iMOM prior mean quadrature did not meet accuracy tolerance")
    else:

        def tail_integrand(x: float) -> float:
            return _exp(half_log_tau - _log(c + x) * inv_2k - x)

        val, err = quad(
            tail_integrand,
            0.0,
            np.inf,
            epsabs=1e-14,
            epsrel=1e-13,
            limit=200,
        )
        mean_gap = float(val)
        if err > max(1e-11, abs(mean_gap) * 1e-9):
            raise ArithmeticError("iMOM prior mean quadrature did not meet accuracy tolerance")

    if not np.isfinite(mean_gap) or not 0.0 < mean_gap < 1.0 - prior.null_rate:
        raise ArithmeticError("iMOM prior mean lies outside its open support (null_rate, 1)")
    return mean_gap


def _imom_ess_batch(p0: float, m: float, ks: FloatArray, ref: float) -> FloatArray:
    """Vectorized Morita ESS over a 1D array of shape parameters k for fixed (p0, m)."""
    n_k = ks.size
    log_gap_m = _log(m - p0)
    log1m_p0 = _log1p(-p0)
    log_taus = 2.0 * log_gap_m + np.log1p(1.0 / (2.0 * ks)) / ks
    half_log_taus = 0.5 * log_taus
    inv_2ks = 1.0 / (2.0 * ks)
    logcs = log_taus - 2.0 * log1m_p0
    with np.errstate(over="ignore", under="ignore"):
        cs = np.exp(ks * logcs)

    mean_gaps = np.empty(n_k, dtype=np.float64)
    fallback = np.zeros(n_k, dtype=bool)

    # Case 1: c == 0
    zero_c = cs == 0.0
    if np.any(zero_c):
        fallback |= zero_c

    # Case 2: 0 < c < 1 — batch GK21 across all eligible k values simultaneously.
    mid_c = (cs > 0.0) & (cs < 1.0)
    if np.any(mid_c):
        idx_mid = np.flatnonzero(mid_c)
        k_m = ks[idx_mid]
        hlt_m = half_log_taus[idx_mid]
        i2k_m = inv_2ks[idx_mid]
        c_m = cs[idx_mid]
        s0_m = k_m * logcs[idx_mid]

        # Upper integral on [0, inf) via 2 precomputed GK21 panels in u = 1/(1+x).
        with np.errstate(over="ignore", under="ignore"):
            fv_u = (
                np.exp(
                    (hlt_m - (1.0 - c_m))[:, None, None]
                    - _UPPER_LOG1P_X[None, :, :] * i2k_m[:, None, None]
                    - _UPPER_X_NODES[None, :, :]
                )
                * _UPPER_JAC[None, :, :]
            )
        u_vals, u_errs, _ = _gk21_scalar_batch(
            fv_u.reshape(idx_mid.size * 2, 21), np.tile(_UPPER_U_HALFS, idx_mid.size)
        )
        u_val_sum = np.sum(u_vals.reshape(idx_mid.size, 2), axis=1)
        u_err_sum = np.sum(u_errs.reshape(idx_mid.size, 2), axis=1)

        # Lower integral on [s0, 0] with fixed breakpoints (-40, -10, -2) batched across all mid k.
        seg_owner: list[int] = []
        seg_a: list[float] = []
        seg_b: list[float] = []
        for local_i in range(idx_mid.size):
            s0 = float(s0_m[local_i])
            pts = [s0] + [bp for bp in (-40.0, -10.0, -2.0) if s0 < bp < 0.0] + [0.0]
            for j in range(len(pts) - 1):
                seg_owner.append(local_i)
                seg_a.append(pts[j])
                seg_b.append(pts[j + 1])
        owner_arr = np.asarray(seg_owner, dtype=np.int64)
        a_arr = np.asarray(seg_a, dtype=np.float64)
        b_arr = np.asarray(seg_b, dtype=np.float64)
        l_mids = 0.5 * (a_arr + b_arr)
        l_halfs = 0.5 * (b_arr - a_arr)
        s_nodes = l_mids[:, None] + l_halfs[:, None] * _GK21_X[None, :]
        with np.errstate(over="ignore", under="ignore"):
            fv_l = np.exp(
                (hlt_m[owner_arr] + c_m[owner_arr])[:, None]
                + s_nodes * (1.0 - i2k_m[owner_arr])[:, None]
                - np.exp(s_nodes)
            )
        l_vals, l_errs, _ = _gk21_scalar_batch(fv_l, l_halfs)
        l_val_sum = np.bincount(owner_arr, weights=l_vals, minlength=idx_mid.size)
        l_err_sum = np.bincount(owner_arr, weights=l_errs, minlength=idx_mid.size)

        tot_val = l_val_sum + u_val_sum
        tot_err = l_err_sum + u_err_sum
        good = (
            np.isfinite(tot_val)
            & (tot_val > 0.0)
            & (tot_val < 1.0 - p0)
            & (tot_err <= np.maximum(1e-11, np.abs(tot_val) * 1e-9))
        )
        mean_gaps[idx_mid[good]] = tot_val[good]
        fallback[idx_mid[~good]] = True

    # Case 3: c >= 1 — batch GK21 on [0, inf).
    ge_c = cs >= 1.0
    if np.any(ge_c):
        idx_ge = np.flatnonzero(ge_c)
        hlt_g = half_log_taus[idx_ge]
        i2k_g = inv_2ks[idx_ge]
        c_g = cs[idx_ge]
        with np.errstate(over="ignore", under="ignore"):
            fv_g = (
                np.exp(
                    hlt_g[:, None, None]
                    - np.log(c_g[:, None, None] + _UPPER_X_NODES[None, :, :]) * i2k_g[:, None, None]
                    - _UPPER_X_NODES[None, :, :]
                )
                * _UPPER_JAC[None, :, :]
            )
        g_vals, g_errs, _ = _gk21_scalar_batch(
            fv_g.reshape(idx_ge.size * 2, 21), np.tile(_UPPER_U_HALFS, idx_ge.size)
        )
        tot_val = np.sum(g_vals.reshape(idx_ge.size, 2), axis=1)
        tot_err = np.sum(g_errs.reshape(idx_ge.size, 2), axis=1)
        good = (
            np.isfinite(tot_val)
            & (tot_val > 0.0)
            & (tot_val < 1.0 - p0)
            & (tot_err <= np.maximum(1e-11, np.abs(tot_val) * 1e-9))
        )
        mean_gaps[idx_ge[good]] = tot_val[good]
        fallback[idx_ge[~good]] = True

    for idx_val in np.flatnonzero(fallback):
        idx = int(idx_val)
        mean_gaps[idx] = _imom_mean_gap(IMOMBinaryPrior(p0, m, float(ks[idx])))

    mu = p0 + mean_gaps
    if np.any(~np.isfinite(mu)) or np.any((mu <= p0) | (mu >= 1.0)):
        raise ArithmeticError("iMOM prior mean lies outside its open support (null_rate, 1)")
    with np.errstate(over="ignore", under="ignore"):
        z = np.exp(ks * (log_taus - 2.0 * np.log(mean_gaps)))
        prior_info = (2.0 * ks + 1.0) * (2.0 * ks * z - 1.0) / (mean_gaps * mean_gaps)
        a0 = ref * mu
        b0 = ref * (1.0 - mu)
        ref_info = (a0 - 1.0) / (mu * mu) + (b0 - 1.0) / ((1.0 - mu) ** 2)
        fisher_info = 1.0 / (mu * (1.0 - mu))
        ess = (prior_info - ref_info) / fisher_info
    if np.any(~np.isfinite(ess)):
        raise ArithmeticError("Morita ESS quantities cannot be represented in float64")
    return ess


def imom_prior_mean(prior: IMOMBinaryPrior) -> float:
    """Return the exact prior mean ``E_pi[p]`` on ``(prior.null_rate, 1)``."""
    if not isinstance(prior, IMOMBinaryPrior):
        raise ValueError("prior must be an IMOMBinaryPrior")
    mu = float(prior.null_rate + _imom_mean_gap(prior))
    if not np.isfinite(mu) or not prior.null_rate < mu < 1.0:
        raise ArithmeticError("iMOM prior mean lies outside its open support (null_rate, 1)")
    return mu


def _validate_reference_ess(reference_ess: float) -> float:
    ref = scalar(reference_ess, "reference_ess")
    if not 0.0 < ref <= 1.0:
        raise ValueError("reference_ess must lie in (0, 1]")
    return ref


def imom_morita_ess(
    prior: IMOMBinaryPrior,
    *,
    reference_ess: float = _DEFAULT_REFERENCE_ESS,
) -> IMOMMoritaESS:
    """Compute Morita (2008) information-based ESS for a one-sided iMOM prior.

    Parameters
    ----------
    prior:
        Normalized one-sided ``IMOMBinaryPrior(null_rate, mode, shape)`` with
        ``nu = 2 * shape``.
    reference_ess:
        Total pseudo-count ``a0* + b0*`` of the same-mean large-variance
        reference prior ``Beta(mu * reference_ess, (1 - mu) * reference_ess)``.
        Defaults to ``1e-4`` (``c = 10000``), matching Zhou, Lin, & Lee (2021)
        Section 3.4.

    Returns
    -------
    IMOMMoritaESS
        Immutable record containing the prior mean, prior curvature
        ``-d^2/dp^2 log pi(mu)``, reference-prior curvature
        ``-d^2/dp^2 log pi_0(mu)``, unit binomial Fisher information
        ``1 / (mu * (1 - mu))``, continuous Morita ``ess``, and
        ``nearest_integer_ess``.
    """
    if not isinstance(prior, IMOMBinaryPrior):
        raise ValueError("prior must be an IMOMBinaryPrior")
    ref = _validate_reference_ess(reference_ess)

    mean_gap = _imom_mean_gap(prior)
    mu = float(prior.null_rate + mean_gap)
    if not prior.null_rate < mu < 1.0:
        raise ArithmeticError("iMOM prior mean lies outside its open support (null_rate, 1)")

    k = prior.shape
    with np.errstate(over="ignore", under="ignore"):
        z = float(np.exp(k * (prior.log_tau - 2.0 * np.log(mean_gap))))
        prior_info = float((2.0 * k + 1.0) * (2.0 * k * z - 1.0) / (mean_gap * mean_gap))
        a0 = ref * mu
        b0 = ref * (1.0 - mu)
        ref_info = float((a0 - 1.0) / (mu * mu) + (b0 - 1.0) / ((1.0 - mu) ** 2))
        fisher_info = float(1.0 / (mu * (1.0 - mu)))
        ess = float((prior_info - ref_info) / fisher_info)

    if not all(np.isfinite(v) for v in (prior_info, ref_info, fisher_info, ess)):
        raise ArithmeticError("Morita ESS quantities cannot be represented in float64")

    nearest_int = max(0, int(np.floor(ess + 0.5)))
    return IMOMMoritaESS(
        prior=prior,
        prior_mean=mu,
        prior_information=prior_info,
        reference_information=ref_info,
        fisher_information=fisher_info,
        reference_ess=ref,
        ess=ess,
        nearest_integer_ess=nearest_int,
    )


def _apply_rounding(shape: float, rounding: RoundingPolicy) -> float:
    if rounding == "none":
        return float(shape)
    if rounding == "nearest_0.01":
        return float(round(shape, 2))
    if rounding == "nearest_0.05":
        return float(round(round(shape * 20.0) * 0.05, 2))
    raise ValueError(f"rounding must be one of {_ROUNDING_POLICIES}")


def calibrate_imom_shape(
    null_rate: float,
    mode: float,
    target_ess: float,
    *,
    reference_ess: float = _DEFAULT_REFERENCE_ESS,
    rounding: RoundingPolicy = "none",
    shape_bounds: tuple[float, float] = (_MIN_SHAPE, _MAX_SHAPE),
    xtol: float = 1e-12,
) -> IMOMShapeCalibration:
    """Calibrate the iMOM shape parameter ``k`` (``nu = 2*k``) to a target Morita ESS.

    Inverts ``k -> imom_morita_ess(IMOMBinaryPrior(null_rate, mode, k)).ess``
    on its strictly increasing (concentrating) branch via bracketed root-finding
    (``scipy.optimize.brentq``). When ``mode`` is close to ``null_rate``, the
    heavy-tailed small-``k`` region can exhibit a shallow non-monotonic dip where
    the prior mean lies in the log-convex right tail; calibration explicitly
    brackets the unique root on the increasing branch above that minimum.

    Parameters
    ----------
    null_rate:
        Point null response rate ``p0`` in ``(0, 1)``.
    mode:
        Alternative prior mode ``m`` in ``(null_rate, 1)``.
    target_ess:
        Target positive Morita prior effective sample size.
    reference_ess:
        Reference Beta pseudo-count ``a0* + b0*`` (default ``1e-4`` per Zhou
        et al. 2021 Section 3.4).
    rounding:
        Post-inversion rounding policy for ``shape = k``:
        - ``"none"`` (default): exact unrounded root.
        - ``"nearest_0.01"``: rounds ``k`` to ``0.01``, reproducing both Zhou
          et al. (2021) Table 1 benchmarks at ``(0.2, 0.4)`` (``ESS=5 -> k=1.24``,
          ``ESS=20 -> k=2.04``).
        - ``"nearest_0.05"``: explicit 0.05-step rounding (produces ``k=1.25``
          at ``(0.2, 0.4, ESS=5)``, though the live Shiny app V2.0.1.0 native
          rounding convention itself remains unverified).
    shape_bounds:
        Search interval ``(min_shape, max_shape)`` within ``[0.1, 100.0]``.
    xtol:
        Absolute root tolerance for ``brentq`` on ``shape`` (default ``1e-12``).

    Returns
    -------
    IMOMShapeCalibration
        Immutable calibration record with both the unrounded root
        (``exact_shape``, ``exact_ess``) and the resolved prior
        (``shape``, ``nu``, ``tau``, ``ess``, ``prior_mean``, ``prior``).
    """
    p0 = scalar(null_rate, "null_rate")
    m = scalar(mode, "mode")
    target = scalar(target_ess, "target_ess")
    ref = _validate_reference_ess(reference_ess)
    tol = scalar(xtol, "xtol")

    if not 0.0 < p0 < m < 1.0:
        raise ValueError("require 0 < null_rate < mode < 1")
    if target <= 0.0:
        raise ValueError("target_ess must be positive")
    if rounding not in _ROUNDING_POLICIES:
        raise ValueError(f"rounding must be one of {_ROUNDING_POLICIES}")
    if not 0.0 < tol <= 1e-3:
        raise ValueError("xtol must lie in (0, 1e-3]")

    if not isinstance(shape_bounds, tuple) or len(shape_bounds) != 2:
        raise ValueError("shape_bounds must be a (min_shape, max_shape) tuple")
    lo = scalar(shape_bounds[0], "shape_bounds[0]")
    hi = scalar(shape_bounds[1], "shape_bounds[1]")
    if not _MIN_SHAPE <= lo < hi <= _MAX_SHAPE:
        raise ValueError(
            f"shape_bounds must satisfy {_MIN_SHAPE} <= min_shape < max_shape <= {_MAX_SHAPE}"
        )

    def eval_ess(k: float) -> float:
        return imom_morita_ess(IMOMBinaryPrior(p0, m, k), reference_ess=ref).ess

    # Locate the strictly increasing (concentrating) branch over [lo, hi].
    grid = np.geomspace(lo, hi, 48)
    grid_vals = _imom_ess_batch(p0, m, grid, ref)
    min_idx = int(np.argmin(grid_vals))

    if min_idx > 0:
        left_k = float(grid[min_idx - 1])
        right_k = float(grid[min(len(grid) - 1, min_idx + 1)])
        opt = minimize_scalar(eval_ess, bounds=(left_k, right_k), method="bounded")
        k_floor = float(opt.x)
        ess_floor = float(opt.fun)
    else:
        k_floor = lo
        ess_floor = float(grid_vals[0])

    # Build the increasing-branch node list starting at k_floor.
    branch_ks = [k_floor] + [float(k) for k in grid if k > k_floor]
    branch_vals = [ess_floor] + [
        float(v) for k, v in zip(grid, grid_vals, strict=True) if k > k_floor
    ]

    if np.any(np.diff(branch_vals) < -1e-9):
        raise ArithmeticError("Morita ESS failed monotonicity check on the concentrating branch")

    ess_max = branch_vals[-1]
    if target < ess_floor or target > ess_max:
        raise ValueError(
            f"target_ess={target:g} is outside the achievable Morita ESS range "
            f"[{ess_floor:.6g}, {ess_max:.6g}] on shape in [{k_floor:.6g}, {hi:g}]"
        )

    if target == ess_floor:
        exact_k = k_floor
    elif target == ess_max:
        exact_k = hi
    else:
        bracket_lo = branch_ks[0]
        bracket_hi = branch_ks[-1]
        for i in range(len(branch_ks) - 1):
            if branch_vals[i] <= target <= branch_vals[i + 1]:
                bracket_lo = branch_ks[i]
                bracket_hi = branch_ks[i + 1]
                break
        exact_k = float(
            brentq(
                lambda k: eval_ess(float(k)) - target,
                bracket_lo,
                bracket_hi,
                xtol=tol,
                rtol=1e-13,
                maxiter=200,
            )
        )

    exact_prior = IMOMBinaryPrior(p0, m, exact_k)
    exact_info = imom_morita_ess(exact_prior, reference_ess=ref)
    if abs(exact_info.ess - target) > max(1e-7, target * 1e-7):
        raise ArithmeticError("calibrated iMOM shape failed target ESS residual check")

    final_k = _apply_rounding(exact_k, rounding)
    if not _MIN_SHAPE <= final_k <= _MAX_SHAPE:
        raise ValueError(
            f"rounded shape {final_k:g} lies outside supported range [{_MIN_SHAPE}, {_MAX_SHAPE}]"
        )

    if rounding == "none":
        final_prior = exact_prior
        final_info = exact_info
    else:
        final_prior = IMOMBinaryPrior(p0, m, final_k)
        final_info = imom_morita_ess(final_prior, reference_ess=ref)

    return IMOMShapeCalibration(
        null_rate=p0,
        mode=m,
        target_ess=target,
        reference_ess=ref,
        rounding=rounding,
        exact_shape=exact_k,
        exact_ess=exact_info.ess,
        shape=final_k,
        nu=2.0 * final_k,
        tau=final_prior.tau,
        ess=final_info.ess,
        prior_mean=final_info.prior_mean,
        prior=final_prior,
    )
