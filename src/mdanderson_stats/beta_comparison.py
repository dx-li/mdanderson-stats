"""Deterministic comparison of two independent beta response probabilities."""

import heapq
from collections.abc import Callable
from dataclasses import dataclass
from math import exp, isfinite, log

import numpy as np
from scipy.special import betainc, betaincc, betainccinv, betaincinv, betaln, expit

from ._validation import FloatArray, scalar
from .beta_binomial import BetaBinomialPosterior, _owned

_EPS = float(np.finfo(float).eps)
_TINY = float(np.finfo(float).tiny)

# Standard QUADPACK 21-point Gauss-Kronrod nodes and weights on [-1, 1].
_GK21_X = np.array(
    [
        0.995657163025808080735527280689003,
        0.973906528517171720077964012084452,
        0.930157491355708226001207180059508,
        0.865063366688984510732096688423493,
        0.780817726586416897063717578345042,
        0.679409568299024406234327365114874,
        0.562757134668604683339000099272694,
        0.433395394129247190799265943165784,
        0.294392862701460198131126603103866,
        0.148874338981631210884826001129720,
        0.0,
        -0.148874338981631210884826001129720,
        -0.294392862701460198131126603103866,
        -0.433395394129247190799265943165784,
        -0.562757134668604683339000099272694,
        -0.679409568299024406234327365114874,
        -0.780817726586416897063717578345042,
        -0.865063366688984510732096688423493,
        -0.930157491355708226001207180059508,
        -0.973906528517171720077964012084452,
        -0.995657163025808080735527280689003,
    ],
    dtype=np.float64,
)
_GK21_W = np.array(
    [
        0.066671344308688137593568809893332,
        0.149451349150580593145776339657697,
        0.219086362515982043995534934228163,
        0.269266719309996355091226921569469,
        0.295524224714752870173892994651338,
        0.295524224714752870173892994651338,
        0.269266719309996355091226921569469,
        0.219086362515982043995534934228163,
        0.149451349150580593145776339657697,
        0.066671344308688137593568809893332,
    ],
    dtype=np.float64,
)
_GK21_V = np.array(
    [
        0.011694638867371874278064396062192,
        0.032558162307964727478818972459390,
        0.054755896574351996031381300244580,
        0.075039674810919952767043140916190,
        0.093125454583697605535065465083366,
        0.109387158802297641899210590325805,
        0.123491976262065851077958109831074,
        0.134709217311473325928054001771707,
        0.142775938577060080797094273138717,
        0.147739104901338491374841515972068,
        0.149445554002916905664936468389821,
        0.147739104901338491374841515972068,
        0.142775938577060080797094273138717,
        0.134709217311473325928054001771707,
        0.123491976262065851077958109831074,
        0.109387158802297641899210590325805,
        0.093125454583697605535065465083366,
        0.075039674810919952767043140916190,
        0.054755896574351996031381300244580,
        0.032558162307964727478818972459390,
        0.011694638867371874278064396062192,
    ],
    dtype=np.float64,
)
_BATCH_CHUNK = 1024
_PANEL_EDGES = np.linspace(0.0, 1.0, 5, dtype=np.float64)
_PANEL_LEFT = _PANEL_EDGES[:-1]
_PANEL_RIGHT = _PANEL_EDGES[1:]
_PANEL_MID = 0.5 * (_PANEL_LEFT + _PANEL_RIGHT)
_PANEL_HALF = 0.5 * (_PANEL_RIGHT - _PANEL_LEFT)
# Precomputed 4-panel GK21 unit coordinates on [0, 1], shape (4, 21).
_UNIT_4PANEL_T = _PANEL_MID[:, None] + _PANEL_HALF[:, None] * _GK21_X[None, :]


@dataclass(frozen=True)
class BetaComparison:
    """Posterior ordering probabilities and absolute quadrature error estimates.

    Error estimates include an explicit bound on discarded integration tails;
    the quadrature portion is an estimate, not a rigorous mathematical bound.
    """

    treatment_greater: FloatArray
    control_greater: FloatArray
    absolute_error: FloatArray


def _gk21_scalar_batch(
    fv: FloatArray,
    half_widths: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute GK21 integral, QUADPACK error estimate, and roundoff floor for shape (M, 21)."""
    s_k = fv @ _GK21_V
    s_k_abs = np.abs(fv) @ _GK21_V
    s_g = fv[:, 1::2] @ _GK21_W
    y0 = 0.5 * s_k
    s_k_dabs = np.abs(fv - y0[:, None]) @ _GK21_V
    integral = half_widths * s_k
    raw_err = np.abs((s_k - s_g) * half_widths)
    dabs = np.abs(s_k_dabs * half_widths)
    safe_dabs = np.where(dabs != 0.0, dabs, 1.0)
    scaled = dabs * np.minimum(1.0, (200.0 * raw_err / safe_dabs) ** 1.5)
    err = np.where((dabs != 0.0) & (raw_err != 0.0), scaled, raw_err)
    round_err = 50.0 * _EPS * np.abs(half_widths * s_k_abs)
    err = np.where(round_err > _TINY, np.maximum(err, round_err), err)
    return integral, err, round_err


def _logit_quantile(a: float, b: float, p: float) -> float:
    x, xc = float(betaincinv(a, b, p)), float(betainccinv(b, a, p))
    # Near zero, I_x(a,b) = x**a / (a*B(a,b)) * (1 + O(b*x)).
    # Recover logarithms when even the quantile itself underflows.
    lx = log(x) if x > _TINY else (log(p) + log(a) + float(betaln(a, b))) / a
    lc = log(xc) if xc > _TINY else (log(1 - p) + log(b) + float(betaln(a, b))) / b
    if (x <= _TINY and lx + log(b) > -25) or (xc <= _TINY and lc + log(a) > -25):
        raise ArithmeticError("beta comparison quantile cannot be resolved")
    return lx - lc


def _logit_quantile_vec(a: FloatArray, b: FloatArray, p: float) -> FloatArray:
    x = np.asarray(betaincinv(a, b, p), dtype=np.float64)
    xc = np.asarray(betainccinv(b, a, p), dtype=np.float64)
    tiny_x = x <= _TINY
    tiny_xc = xc <= _TINY
    lx = np.empty_like(x)
    lc = np.empty_like(xc)
    if np.any(~tiny_x):
        lx[~tiny_x] = np.log(x[~tiny_x])
    if np.any(~tiny_xc):
        lc[~tiny_xc] = np.log(xc[~tiny_xc])
    if np.any(tiny_x) or np.any(tiny_xc):
        lbeta = betaln(a, b)
        if np.any(tiny_x):
            lx[tiny_x] = (log(p) + np.log(a[tiny_x]) + lbeta[tiny_x]) / a[tiny_x]
            if np.any(lx[tiny_x] + np.log(b[tiny_x]) > -25.0):
                raise ArithmeticError("beta comparison quantile cannot be resolved")
        if np.any(tiny_xc):
            lc[tiny_xc] = (log(1.0 - p) + np.log(b[tiny_xc]) + lbeta[tiny_xc]) / b[tiny_xc]
            if np.any(lc[tiny_xc] + np.log(a[tiny_xc]) > -25.0):
                raise ArithmeticError("beta comparison quantile cannot be resolved")
    return lx - lc


def _cdf_from_logs(a: float, b: float, lx: float, lc: float) -> float:
    if lx < -700:
        if lx + log(b) > -25:
            raise ArithmeticError("beta comparison tail cannot be resolved")
        return exp(a * lx - log(a) - float(betaln(a, b)))
    if lc < -700:
        if lc + log(a) > -25:
            raise ArithmeticError("beta comparison tail cannot be resolved")
        return -float(np.expm1(b * lc - log(b) - float(betaln(a, b))))
    return float(betainc(a, b, exp(lx)) if lx < lc else betaincc(b, a, exp(lc)))


def _cdf_from_logs_vec(
    a: FloatArray | float,
    b: FloatArray | float,
    lx: FloatArray,
    lc: FloatArray,
    lbeta_ab: FloatArray | float,
) -> FloatArray:
    """Vectorized _cdf_from_logs for scalar or broadcastable (a, b) and array (lx, lc)."""
    out = np.empty_like(lx)
    tiny_x = lx < -700.0
    tiny_c = (~tiny_x) & (lc < -700.0)
    ord_mask = ~(tiny_x | tiny_c)
    if np.any(tiny_x):
        a_tx = a if isinstance(a, float) else np.broadcast_to(a, lx.shape)[tiny_x]
        b_tx = b if isinstance(b, float) else np.broadcast_to(b, lx.shape)[tiny_x]
        lb_tx = (
            lbeta_ab if isinstance(lbeta_ab, float) else np.broadcast_to(lbeta_ab, lx.shape)[tiny_x]
        )
        if np.any(lx[tiny_x] + np.log(b_tx) > -25.0):
            raise ArithmeticError("beta comparison tail cannot be resolved")
        out[tiny_x] = np.exp(a_tx * lx[tiny_x] - np.log(a_tx) - lb_tx)
    if np.any(tiny_c):
        a_tc = a if isinstance(a, float) else np.broadcast_to(a, lx.shape)[tiny_c]
        b_tc = b if isinstance(b, float) else np.broadcast_to(b, lx.shape)[tiny_c]
        lb_tc = (
            lbeta_ab if isinstance(lbeta_ab, float) else np.broadcast_to(lbeta_ab, lx.shape)[tiny_c]
        )
        if np.any(lc[tiny_c] + np.log(a_tc) > -25.0):
            raise ArithmeticError("beta comparison tail cannot be resolved")
        out[tiny_c] = -np.expm1(b_tc * lc[tiny_c] - np.log(b_tc) - lb_tc)
    if np.any(ord_mask):
        left = ord_mask & (lx < lc)
        right = ord_mask & (~left)
        if np.any(left):
            a_l = a if isinstance(a, float) else np.broadcast_to(a, lx.shape)[left]
            b_l = b if isinstance(b, float) else np.broadcast_to(b, lx.shape)[left]
            out[left] = betainc(a_l, b_l, np.exp(lx[left]))
        if np.any(right):
            a_r = a if isinstance(a, float) else np.broadcast_to(a, lx.shape)[right]
            b_r = b if isinstance(b, float) else np.broadcast_to(b, lx.shape)[right]
            out[right] = betaincc(b_r, a_r, np.exp(lc[right]))
    return out


def _refine_scalar_gk21(
    eval_fn: Callable[[FloatArray], FloatArray],
    z_lo: float,
    z_hi: float,
    init_val: float,
    init_err: float,
    init_rnd: float,
    epsabs: float,
    epsrel: float,
    limit: int = 300,
) -> tuple[float, float]:
    """Adaptive GK21 bisection for a single scalar 1D integral."""
    heap: list[tuple[float, int, float, float, float, float]] = [
        (-init_err, 0, z_lo, z_hi, init_val, init_rnd)
    ]
    counter = 1
    subintervals = 1
    total = init_val
    err = init_err
    rnd = init_rnd
    while err > max(epsabs, epsrel * abs(total)):
        if subintervals >= limit:
            raise ArithmeticError("beta ordering quadrature failed to converge")
        neg_e, _, a_z, b_z, old_v, old_r = heapq.heappop(heap)
        old_e = -neg_e
        m_z = 0.5 * (a_z + b_z)
        if m_z == a_z or m_z == b_z:
            break
        pair_halfs = np.array([0.5 * (m_z - a_z), 0.5 * (b_z - m_z)], dtype=np.float64)
        pair_mids = np.array([0.5 * (a_z + m_z), 0.5 * (m_z + b_z)], dtype=np.float64)
        z_pair = pair_mids[:, None] + pair_halfs[:, None] * _GK21_X[None, :]
        fv_pair = eval_fn(z_pair)
        p_vals, p_errs, p_rnds = _gk21_scalar_batch(fv_pair, pair_halfs)
        total = total - old_v + float(p_vals[0]) + float(p_vals[1])
        err = err - old_e + float(p_errs[0]) + float(p_errs[1])
        rnd = rnd - old_r + float(p_rnds[0]) + float(p_rnds[1])
        heapq.heappush(
            heap, (-float(p_errs[0]), counter, a_z, m_z, float(p_vals[0]), float(p_rnds[0]))
        )
        counter += 1
        heapq.heappush(
            heap, (-float(p_errs[1]), counter, m_z, b_z, float(p_vals[1]), float(p_rnds[1]))
        )
        counter += 1
        subintervals += 1
        if err <= rnd:
            break
    return total, err


def _ordering(a: float, b: float, c: float, d: float, tolerance: float) -> tuple[float, float]:
    # Integrate F_control(x) f_treatment(x) in logit coordinates. This removes
    # endpoint singularities and resolves concentrated distributions on their
    # own scale. Truncation drops at most two tail masses from a bounded CDF.
    tail = tolerance / 16
    lower, upper = _logit_quantile(c, d, tail), _logit_quantile(c, d, 1 - tail)
    center = log(c) - log(d)
    scale = (1 / c + 1 / d) ** 0.5
    if not all(map(isfinite, (lower, upper, center, scale))) or scale <= 0 or lower >= upper:
        raise ArithmeticError("beta comparison integration scale cannot be resolved")
    normalization = float(betaln(c, d))
    lbeta_ab = float(betaln(a, b))
    z_lo = (lower - center) / scale
    z_hi = (upper - center) / scale

    def eval_2d(z_arr: FloatArray) -> FloatArray:
        t = center + scale * z_arr
        lx = -np.logaddexp(0.0, -t)
        lc = -np.logaddexp(0.0, t)
        cdf = _cdf_from_logs_vec(a, b, lx, lc, lbeta_ab)
        return cdf * np.exp(c * lx + d * lc - normalization) * scale

    half = np.array([0.5 * (z_hi - z_lo)], dtype=np.float64)
    z0 = (0.5 * (z_lo + z_hi) + half[0] * _GK21_X)[None, :]
    v0, e0, r0 = _gk21_scalar_batch(eval_2d(z0), half)
    value, error = float(v0[0]), float(e0[0])
    eps = tolerance / 4
    if error > max(eps, eps * abs(value)):
        value, error = _refine_scalar_gk21(
            eval_2d, z_lo, z_hi, value, error, float(r0[0]), eps, eps
        )
    if not isfinite(value) or not isfinite(error) or error > tolerance / 2:
        raise ArithmeticError("beta ordering quadrature failed to converge")
    if not 0 <= value <= 1:
        raise ArithmeticError("beta ordering quadrature returned an invalid probability")
    return float(value), float(error + 2 * tail)


def _ordering_batch(
    a: FloatArray,
    b: FloatArray,
    c: FloatArray,
    d: FloatArray,
    tolerance: float,
) -> tuple[FloatArray, FloatArray]:
    """Vectorized batch evaluation of _ordering for 1D arrays of equal length."""
    m = a.size
    values = np.empty(m, dtype=np.float64)
    errors = np.empty(m, dtype=np.float64)
    tail = tolerance / 16.0
    eps = tolerance / 4.0

    for start in range(0, m, _BATCH_CHUNK):
        stop = min(start + _BATCH_CHUNK, m)
        aa = a[start:stop]
        bb = b[start:stop]
        cc = c[start:stop]
        dd = d[start:stop]
        lower = _logit_quantile_vec(cc, dd, tail)
        upper = _logit_quantile_vec(cc, dd, 1.0 - tail)
        center = np.log(cc) - np.log(dd)
        scale = np.sqrt(1.0 / cc + 1.0 / dd)
        if (
            np.any(~np.isfinite(lower))
            or np.any(~np.isfinite(upper))
            or np.any(~np.isfinite(center))
            or np.any(~np.isfinite(scale))
            or np.any(scale <= 0.0)
            or np.any(lower >= upper)
        ):
            raise ArithmeticError("beta comparison integration scale cannot be resolved")
        norm_cd = betaln(cc, dd)
        lbeta_ab = betaln(aa, bb)
        z_lo = (lower - center) / scale
        z_hi = (upper - center) / scale
        span = z_hi - z_lo
        chunk_n = stop - start
        # Evaluate 4 equal subpanels per integral in one vectorized C pass (shape (chunk_n, 4, 21)).
        z_nodes = z_lo[:, None, None] + span[:, None, None] * _UNIT_4PANEL_T[None, :, :]
        t = center[:, None, None] + scale[:, None, None] * z_nodes
        lx = -np.logaddexp(0.0, -t)
        lc = -np.logaddexp(0.0, t)
        cdf = _cdf_from_logs_vec(
            aa[:, None, None], bb[:, None, None], lx, lc, lbeta_ab[:, None, None]
        )
        fv = (
            cdf
            * np.exp(cc[:, None, None] * lx + dd[:, None, None] * lc - norm_cd[:, None, None])
            * scale[:, None, None]
        )
        panel_halfs = np.repeat(0.125 * span, 4)
        p_vals, p_errs, p_rnds = _gk21_scalar_batch(fv.reshape(chunk_n * 4, 21), panel_halfs)
        p_vals_2d = p_vals.reshape(chunk_n, 4)
        p_errs_2d = p_errs.reshape(chunk_n, 4)
        p_rnds_2d = p_rnds.reshape(chunk_n, 4)
        vals = np.sum(p_vals_2d, axis=1)
        errs = np.sum(p_errs_2d, axis=1)

        needs_refine = np.flatnonzero(errs > np.maximum(eps, eps * np.abs(vals)))
        for idx_val in needs_refine:
            idx = int(idx_val)
            ai, bi, ci, di = float(aa[idx]), float(bb[idx]), float(cc[idx]), float(dd[idx])
            cen_i, sc_i = float(center[idx]), float(scale[idx])
            ncd_i, lab_i = float(norm_cd[idx]), float(lbeta_ab[idx])
            zlo_i = float(z_lo[idx])
            sp_i = float(span[idx])

            def eval_one(
                z_arr: FloatArray,
                _a: float = ai,
                _b: float = bi,
                _c: float = ci,
                _d: float = di,
                _cen: float = cen_i,
                _sc: float = sc_i,
                _ncd: float = ncd_i,
                _lab: float = lab_i,
            ) -> FloatArray:
                tt = _cen + _sc * z_arr
                lxx = -np.logaddexp(0.0, -tt)
                lcc = -np.logaddexp(0.0, tt)
                ccdf = _cdf_from_logs_vec(_a, _b, lxx, lcc, _lab)
                return ccdf * np.exp(_c * lxx + _d * lcc - _ncd) * _sc

            # Seed the adaptive heap with the 4 already-computed panels.
            heap: list[tuple[float, int, float, float, float, float]] = []
            for p_idx in range(4):
                pa = zlo_i + sp_i * float(_PANEL_LEFT[p_idx])
                pb = zlo_i + sp_i * float(_PANEL_RIGHT[p_idx])
                heapq.heappush(
                    heap,
                    (
                        -float(p_errs_2d[idx, p_idx]),
                        p_idx,
                        pa,
                        pb,
                        float(p_vals_2d[idx, p_idx]),
                        float(p_rnds_2d[idx, p_idx]),
                    ),
                )
            counter = 4
            subintervals = 4
            total_i = float(vals[idx])
            err_i = float(errs[idx])
            rnd_i = float(np.sum(p_rnds_2d[idx]))
            while err_i > max(eps, eps * abs(total_i)):
                if subintervals >= 300:
                    raise ArithmeticError("beta ordering quadrature failed to converge")
                neg_e, _, a_z, b_z, old_v, old_r = heapq.heappop(heap)
                old_e = -neg_e
                m_z = 0.5 * (a_z + b_z)
                if m_z == a_z or m_z == b_z:
                    break
                pair_halfs = np.array([0.5 * (m_z - a_z), 0.5 * (b_z - m_z)], dtype=np.float64)
                pair_mids = np.array([0.5 * (a_z + m_z), 0.5 * (m_z + b_z)], dtype=np.float64)
                z_pair = pair_mids[:, None] + pair_halfs[:, None] * _GK21_X[None, :]
                sub_v, sub_e, sub_r = _gk21_scalar_batch(eval_one(z_pair), pair_halfs)
                total_i = total_i - old_v + float(sub_v[0]) + float(sub_v[1])
                err_i = err_i - old_e + float(sub_e[0]) + float(sub_e[1])
                rnd_i = rnd_i - old_r + float(sub_r[0]) + float(sub_r[1])
                heapq.heappush(
                    heap, (-float(sub_e[0]), counter, a_z, m_z, float(sub_v[0]), float(sub_r[0]))
                )
                counter += 1
                heapq.heappush(
                    heap, (-float(sub_e[1]), counter, m_z, b_z, float(sub_v[1]), float(sub_r[1]))
                )
                counter += 1
                subintervals += 1
                if err_i <= rnd_i:
                    break
            vals[idx] = total_i
            errs[idx] = err_i

        if np.any(~np.isfinite(vals)) or np.any(~np.isfinite(errs)) or np.any(errs > tolerance / 2):
            raise ArithmeticError("beta ordering quadrature failed to converge")
        if np.any((vals < 0.0) | (vals > 1.0)):
            raise ArithmeticError("beta ordering quadrature returned an invalid probability")
        values[start:stop] = vals
        errors[start:stop] = errs + 2.0 * tail
    return values, errors


def compare_beta_binomial(
    control: BetaBinomialPosterior,
    treatment: BetaBinomialPosterior,
    *,
    absolute_tolerance: float = 1e-9,
) -> BetaComparison:
    """Compute P(treatment > control) for independent beta distributions.

    Inputs may represent priors or posteriors and broadcast. Both directions
    are integrated directly, preserving small probabilities without subtraction.
    Tolerance is absolute, not relative accuracy for arbitrarily rare events.
    """
    if not isinstance(control, BetaBinomialPosterior) or not isinstance(
        treatment, BetaBinomialPosterior
    ):
        raise TypeError("control and treatment must be BetaBinomialPosterior objects")
    tol = scalar(absolute_tolerance, "absolute_tolerance")
    if not 1e-12 <= tol <= 1e-3:
        raise ValueError("absolute_tolerance must be in [1e-12, 1e-3]")
    a, b, c, d = np.broadcast_arrays(control.alpha, control.beta, treatment.alpha, treatment.beta)
    shape = a.shape
    a_flat = np.asarray(a, dtype=np.float64).ravel()
    b_flat = np.asarray(b, dtype=np.float64).ravel()
    c_flat = np.asarray(c, dtype=np.float64).ravel()
    d_flat = np.asarray(d, dtype=np.float64).ravel()
    greater = np.empty(a_flat.size, dtype=np.float64)
    less = np.empty(a_flat.size, dtype=np.float64)
    errors = np.empty(a_flat.size, dtype=np.float64)
    same = (a_flat == c_flat) & (b_flat == d_flat)
    greater[same] = 0.5
    less[same] = 0.5
    errors[same] = 0.0
    diff = ~same
    if np.any(diff):
        aa, bb, cc, dd = a_flat[diff], b_flat[diff], c_flat[diff], d_flat[diff]
        p, pe = _ordering_batch(aa, bb, cc, dd, tol)
        q, qe = _ordering_batch(cc, dd, aa, bb, tol)
        if np.any(np.abs(p + q - 1.0) > 2.0 * tol):
            raise ArithmeticError("beta ordering probabilities failed their complement check")
        greater[diff] = p
        less[diff] = q
        errors[diff] = np.maximum(pe, qe)
    return BetaComparison(
        _owned(greater.reshape(shape)),
        _owned(less.reshape(shape)),
        _owned(errors.reshape(shape)),
    )


@dataclass(frozen=True)
class BetaDifferenceComparison:
    """Probabilities that treatment minus control is above/below a fixed margin."""

    above_margin: FloatArray
    below_margin: FloatArray
    absolute_error: FloatArray


def _shifted_ordering(
    a: float, b: float, c: float, d: float, margin: float, tolerance: float
) -> tuple[float, float]:
    # Integrate F_control(t-margin) against the treatment density in logit space.
    # Splitting at the support boundary handles noninteger beta shape parameters.
    tail = tolerance / 16
    lo, hi = _logit_quantile(c, d, tail), _logit_quantile(c, d, 1 - tail)
    center, scale = log(c) - log(d), (1 / c + 1 / d) ** 0.5
    if not all(map(isfinite, (lo, hi, center, scale))) or scale <= 0 or lo >= hi:
        raise ArithmeticError("beta difference integration scale cannot be resolved")
    normalization = float(betaln(c, d))
    points = [lo, hi]
    for x in (margin, 1 + margin):
        if 0 < x < 1:
            boundary = log(x) - float(np.log1p(-x))
            if lo < boundary < hi:
                points.append(boundary)
    points.sort()

    def eval_2d(z_arr: FloatArray) -> FloatArray:
        t = center + scale * z_arr
        lx = -np.logaddexp(0.0, -t)
        lc = -np.logaddexp(0.0, t)
        x = expit(t) - margin
        prob = np.zeros_like(x)
        pos = x > 0.0
        if np.any(pos):
            xp = x[pos]
            ge1 = xp >= 1.0
            p_pos = np.ones_like(xp)
            mid = ~ge1
            if np.any(mid):
                p_pos[mid] = betainc(a, b, xp[mid])
            prob[pos] = p_pos
        return prob * np.exp(c * lx + d * lc - normalization) * scale

    z_pts = np.array([(pt - center) / scale for pt in points], dtype=np.float64)
    halfs = 0.5 * (z_pts[1:] - z_pts[:-1])
    mids = 0.5 * (z_pts[:-1] + z_pts[1:])
    z_nodes = mids[:, None] + halfs[:, None] * _GK21_X[None, :]
    seg_vals, seg_errs, seg_rnds = _gk21_scalar_batch(eval_2d(z_nodes), halfs)

    eps = tolerance / 8.0
    value, error = 0.0, 2.0 * tail
    for s in range(halfs.size):
        sv = float(seg_vals[s])
        se = float(seg_errs[s])
        if se > max(eps, eps * abs(sv)):
            try:
                sv, se = _refine_scalar_gk21(
                    eval_2d,
                    float(z_pts[s]),
                    float(z_pts[s + 1]),
                    sv,
                    se,
                    float(seg_rnds[s]),
                    eps,
                    eps,
                )
            except ArithmeticError as exc:
                raise ArithmeticError("beta difference quadrature failed to converge") from exc
        if not isfinite(sv) or se > tolerance / 2.0:
            raise ArithmeticError("beta difference quadrature failed to converge")
        value += sv
        error += se
    if not 0 <= value <= 1 or error > tolerance:
        raise ArithmeticError("beta difference quadrature exceeded its error tolerance")
    return value, error


def _shifted_ordering_batch(
    a: FloatArray,
    b: FloatArray,
    c: FloatArray,
    d: FloatArray,
    margin: float,
    tolerance: float,
) -> tuple[FloatArray, FloatArray]:
    """Vectorized batch evaluation of _shifted_ordering for fixed scalar margin in (-1, 1)."""
    m = a.size
    values = np.empty(m, dtype=np.float64)
    errors = np.empty(m, dtype=np.float64)
    tail = tolerance / 16.0
    eps = tolerance / 8.0
    boundaries = [log(x) - float(np.log1p(-x)) for x in (margin, 1.0 + margin) if 0.0 < x < 1.0]

    for start in range(0, m, _BATCH_CHUNK):
        stop = min(start + _BATCH_CHUNK, m)
        aa = a[start:stop]
        bb = b[start:stop]
        cc = c[start:stop]
        dd = d[start:stop]
        lo = _logit_quantile_vec(cc, dd, tail)
        hi = _logit_quantile_vec(cc, dd, 1.0 - tail)
        center = np.log(cc) - np.log(dd)
        scale = np.sqrt(1.0 / cc + 1.0 / dd)
        if (
            np.any(~np.isfinite(lo))
            or np.any(~np.isfinite(hi))
            or np.any(~np.isfinite(center))
            or np.any(~np.isfinite(scale))
            or np.any(scale <= 0.0)
            or np.any(lo >= hi)
        ):
            raise ArithmeticError("beta difference integration scale cannot be resolved")
        norm_cd = betaln(cc, dd)
        chunk_n = stop - start

        # Build all segments across the chunk so a single GK21 pass evaluates them together.
        seg_owner: list[int] = []
        seg_zlo: list[float] = []
        seg_zhi: list[float] = []
        for idx in range(chunk_n):
            li = float(lo[idx])
            hi_i = float(hi[idx])
            cen_i = float(center[idx])
            sc_i = float(scale[idx])
            pts = [li, hi_i]
            for bnd in boundaries:
                if li < bnd < hi_i:
                    pts.append(bnd)
            if len(pts) > 2:
                pts.sort()
            for k in range(len(pts) - 1):
                seg_owner.append(idx)
                seg_zlo.append((pts[k] - cen_i) / sc_i)
                seg_zhi.append((pts[k + 1] - cen_i) / sc_i)

        owner_arr = np.asarray(seg_owner, dtype=np.int64)
        z_lo_arr = np.asarray(seg_zlo, dtype=np.float64)
        z_hi_arr = np.asarray(seg_zhi, dtype=np.float64)
        halfs = 0.5 * (z_hi_arr - z_lo_arr)
        mids = 0.5 * (z_lo_arr + z_hi_arr)
        z_nodes = mids[:, None] + halfs[:, None] * _GK21_X[None, :]
        t = center[owner_arr, None] + scale[owner_arr, None] * z_nodes
        lx = -np.logaddexp(0.0, -t)
        lc = -np.logaddexp(0.0, t)
        x = expit(t) - margin
        prob = np.zeros_like(x)
        pos = x > 0.0
        if np.any(pos):
            a_seg = np.broadcast_to(aa[owner_arr, None], x.shape)
            b_seg = np.broadcast_to(bb[owner_arr, None], x.shape)
            xp = x[pos]
            ge1 = xp >= 1.0
            p_pos = np.ones_like(xp)
            mid = ~ge1
            if np.any(mid):
                p_pos[mid] = betainc(a_seg[pos][mid], b_seg[pos][mid], xp[mid])
            prob[pos] = p_pos
        fv = (
            prob
            * np.exp(cc[owner_arr, None] * lx + dd[owner_arr, None] * lc - norm_cd[owner_arr, None])
            * scale[owner_arr, None]
        )
        seg_vals, seg_errs, seg_rnds = _gk21_scalar_batch(fv, halfs)

        needs_refine = np.flatnonzero(seg_errs > np.maximum(eps, eps * np.abs(seg_vals)))
        for s_val in needs_refine:
            s = int(s_val)
            idx = int(owner_arr[s])
            ai, bi, ci, di = float(aa[idx]), float(bb[idx]), float(cc[idx]), float(dd[idx])
            cen_i, sc_i, ncd_i = float(center[idx]), float(scale[idx]), float(norm_cd[idx])

            def eval_one(
                z_arr: FloatArray,
                _a: float = ai,
                _b: float = bi,
                _c: float = ci,
                _d: float = di,
                _cen: float = cen_i,
                _sc: float = sc_i,
                _ncd: float = ncd_i,
            ) -> FloatArray:
                tt = _cen + _sc * z_arr
                lxx = -np.logaddexp(0.0, -tt)
                lcc = -np.logaddexp(0.0, tt)
                xx = expit(tt) - margin
                pr = np.zeros_like(xx)
                ps = xx > 0.0
                if np.any(ps):
                    xxp = xx[ps]
                    g1 = xxp >= 1.0
                    pp = np.ones_like(xxp)
                    md = ~g1
                    if np.any(md):
                        pp[md] = betainc(_a, _b, xxp[md])
                    pr[ps] = pp
                return pr * np.exp(_c * lxx + _d * lcc - _ncd) * _sc

            try:
                sv, se = _refine_scalar_gk21(
                    eval_one,
                    float(z_lo_arr[s]),
                    float(z_hi_arr[s]),
                    float(seg_vals[s]),
                    float(seg_errs[s]),
                    float(seg_rnds[s]),
                    eps,
                    eps,
                )
            except ArithmeticError as exc:
                raise ArithmeticError("beta difference quadrature failed to converge") from exc
            seg_vals[s] = sv
            seg_errs[s] = se

        if np.any(~np.isfinite(seg_vals)) or np.any(seg_errs > tolerance / 2.0):
            raise ArithmeticError("beta difference quadrature failed to converge")

        vals = np.bincount(owner_arr, weights=seg_vals, minlength=chunk_n)
        errs = np.bincount(owner_arr, weights=seg_errs, minlength=chunk_n) + 2.0 * tail
        if np.any((vals < 0.0) | (vals > 1.0)) or np.any(errs > tolerance):
            raise ArithmeticError("beta difference quadrature exceeded its error tolerance")
        values[start:stop] = vals
        errors[start:stop] = errs
    return values, errors


def compare_beta_difference(
    control: BetaBinomialPosterior,
    treatment: BetaBinomialPosterior,
    margin: float = 0.0,
    *,
    absolute_tolerance: float = 1e-9,
) -> BetaDifferenceComparison:
    """Independent beta risk-difference tails, evaluated directly in both directions.

    Broadcast shape parameters; scalar margin in [-1,1]. Absolute error combines
    a tail truncation bound and a quadrature estimate, not a relative guarantee.
    """
    delta, tol = scalar(margin, "margin"), scalar(absolute_tolerance, "absolute_tolerance")
    if not -1 <= delta <= 1 or not 1e-12 <= tol <= 1e-3:
        raise ValueError("require margin in [-1,1] and absolute_tolerance in [1e-12,1e-3]")
    if not isinstance(control, BetaBinomialPosterior) or not isinstance(
        treatment, BetaBinomialPosterior
    ):
        raise TypeError("control and treatment must be BetaBinomialPosterior objects")
    if delta == 0:
        result = compare_beta_binomial(control, treatment, absolute_tolerance=tol)
        return BetaDifferenceComparison(
            result.treatment_greater, result.control_greater, result.absolute_error
        )
    a, b, c, d = np.broadcast_arrays(control.alpha, control.beta, treatment.alpha, treatment.beta)
    shape = a.shape
    if abs(delta) == 1:
        above = np.full(shape, float(delta == -1), dtype=np.float64)
        below = np.full(shape, float(delta == 1), dtype=np.float64)
        errors = np.zeros(shape, dtype=np.float64)
        return BetaDifferenceComparison(_owned(above), _owned(below), _owned(errors))
    a_flat = np.asarray(a, dtype=np.float64).ravel()
    b_flat = np.asarray(b, dtype=np.float64).ravel()
    c_flat = np.asarray(c, dtype=np.float64).ravel()
    d_flat = np.asarray(d, dtype=np.float64).ravel()
    p, pe = _shifted_ordering_batch(a_flat, b_flat, c_flat, d_flat, delta, tol)
    q, qe = _shifted_ordering_batch(c_flat, d_flat, a_flat, b_flat, -delta, tol)
    if np.any(np.abs(p + q - 1.0) > 2.0 * tol):
        raise ArithmeticError("beta difference probabilities failed their complement check")
    return BetaDifferenceComparison(
        _owned(p.reshape(shape)),
        _owned(q.reshape(shape)),
        _owned(np.maximum(pe, qe).reshape(shape)),
    )
